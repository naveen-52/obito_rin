"""Procedural dot-matrix Obito & Rin animation renderer and MP4 exporter."""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np
import pygame

# Logical grid (16:9 upright) and 4x4 dot-matrix upscale -> 960x544 (clean, balanced dot-matrix clarity)
GRID_W, GRID_H = 240, 136
CELL_SIZE = 4
WIN_W, WIN_H = GRID_W * CELL_SIZE, GRID_H * CELL_SIZE
FPS = 30
SOURCE_VIDEO = "source_obito_rin.mp4"
LYRICS_FILE = "lyrics_timestamps.json"

# Coordinate grids (shape: GRID_H x GRID_W)
YY, XX = np.mgrid[0:GRID_H, 0:GRID_W].astype(np.float32)

# 4x4 Bayer ordered dithering matrix normalized to [0, 1)
BAYER_4X4 = (
    np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.float32,
    )
    / 16.0
)

# Curated 72-color palette tailored for Obito & Rin across cliff, forest, meadow, and sakura afterlife
PALETTE_HEX = [
    # 0..7 Deep blacks, charcoals, hair & cloak darks
    "#070608", "#141116", "#231e26", "#38313c", "#524956", "#726976", "#9a909c", "#c8c0c8",
    # 8..11 Akatsuki crimson & Tobi swirl mask orange
    "#7c1620", "#b8222c", "#e63c42", "#e46a34",
    # 12..18 Stone ledge slate & cool rock greys
    "#272d34", "#3f4852", "#5b6772", "#7a8892", "#9aa8ae", "#bac6c8", "#dce4e2",
    # 19..25 Rocky cliff tan, ochre & warm sandstone
    "#4c3c24", "#6d5634", "#927446", "#b8945c", "#d6b47c", "#ecd09e", "#fae6c0",
    # 26..33 Sunlit forest deep greens, emeralds & woodland rays
    "#0c1c14", "#163022", "#224a32", "#346844", "#4e8a58", "#72b076", "#9cd498", "#ccf2c4",
    # 34..39 Forest teal-cyan highlights & sunlit mist
    "#285450", "#427a72", "#68a498", "#98d0c2", "#c8eee2", "#e8fbf4",
    # 40..47 Golden meadow & fresh sunlit grass olives/ambers
    "#343214", "#54501c", "#7a7226", "#a49636", "#ccb64c", "#ebd26e", "#faea9e", "#92b64a",
    # 48..52 Navy Konoha outfits & headband blues
    "#1a2038", "#2a345a", "#3e4e80", "#5a6ea4", "#869ac6",
    # 53..59 Skin tones, brown hair & warm shadows
    "#462c28", "#6e463e", "#986256", "#c68874", "#e6ae96", "#f8d0ba", "#ffeadd",
    # 60..62 Violet cheek marks, soft lavender-pink & goggle amber
    "#8858b4", "#d096cc", "#f69848",
    # 63..71 Glowing pink/magenta sakura afterlife & pure white
    "#381834", "#622856", "#8e3876", "#b84e98", "#de6cb8", "#f490d2", "#ffb8e8", "#ffd8f4", "#ffffff",
]


def hex_to_rgb(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


PALETTE = np.array([hex_to_rgb(c) for c in PALETTE_HEX], dtype=np.float32)


def build_palette_lut(palette: np.ndarray, levels: int = 32) -> np.ndarray:
    """Precompute 3D RGB -> nearest palette index perceptual lookup table."""
    axis = np.linspace(0.0, 1.0, levels, dtype=np.float32)
    r, g, b = np.meshgrid(axis, axis, axis, indexing="ij")
    grid = np.stack([r, g, b], axis=-1).reshape(-1, 3)
    weights = np.array([0.30, 0.59, 0.11], dtype=np.float32)
    diff = grid[:, None, :] - palette[None, :, :]
    dist = np.sum(diff * diff * weights[None, None, :], axis=2)
    return np.argmin(dist, axis=1).astype(np.int32).reshape(levels, levels, levels)


def smoothstep(x: np.ndarray | float) -> np.ndarray | float:
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def make_noise_grid(seed: int, h: int = 64, w: int = 64) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random((h, w), dtype=np.float32)


def box_blur_rgb(img: np.ndarray, radius: int) -> np.ndarray:
    """Fast separable 2D box blur on an (H, W, 3) float32 image."""
    if radius <= 0:
        return img
    k = 2 * radius + 1
    pad_x = np.pad(img, ((0, 0), (radius, radius), (0, 0)), mode="edge")
    csx = np.cumsum(pad_x, axis=1, dtype=np.float32)
    csx = np.pad(csx, ((0, 0), (1, 0), (0, 0)), mode="constant")
    hx = (csx[:, k:, :] - csx[:, :-k, :]) / float(k)
    pad_y = np.pad(hx, ((radius, radius), (0, 0), (0, 0)), mode="edge")
    csy = np.cumsum(pad_y, axis=0, dtype=np.float32)
    csy = np.pad(csy, ((1, 0), (0, 0), (0, 0)), mode="constant")
    return (csy[k:, :, :] - csy[:-k, :, :]) / float(k)


def get_ffmpeg_exe() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def probe_audio_duration(audio_path: Path | None, fallback_sec: float) -> float:
    """Measure exact decoded audio stream duration in seconds via ffmpeg."""
    if audio_path is None or not audio_path.exists():
        return fallback_sec
    try:
        ffmpeg_exe = get_ffmpeg_exe()
        proc = subprocess.run(
            [
                ffmpeg_exe,
                "-i",
                str(audio_path),
                "-map",
                "0:a:0",
                "-f",
                "f32le",
                "-ac",
                "2",
                "-ar",
                "48000",
                "pipe:1",
            ],
            capture_output=True,
            check=False,
        )
        n_samples = len(proc.stdout) // 8
        if n_samples > 0:
            return n_samples / 48000.0
    except Exception:
        pass
    return fallback_sec


def load_upright_video_frames(video_path: Path, rotate_ccw: bool = True) -> np.ndarray:
    """Decode source MP4 into upright (N, GRID_H, GRID_W, 3) float32 RGB frames at 30 fps."""
    if not video_path.exists():
        raise FileNotFoundError(f"Source video not found: {video_path}")
    ffmpeg_exe = get_ffmpeg_exe()
    vf_parts = []
    if rotate_ccw:
        vf_parts.append("transpose=2")
    vf_parts.append(f"fps={FPS}")
    vf_parts.append(f"scale={GRID_W}:{GRID_H}:flags=lanczos")
    vf = ",".join(vf_parts)

    proc = subprocess.run(
        [
            ffmpeg_exe,
            "-v",
            "error",
            "-i",
            str(video_path),
            "-vf",
            vf,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    frame_bytes = GRID_W * GRID_H * 3
    n_frames = len(proc.stdout) // frame_bytes
    if n_frames <= 0:
        raise RuntimeError(f"Decoded 0 frames from {video_path}")
    arr = np.frombuffer(proc.stdout[: n_frames * frame_bytes], dtype=np.uint8)
    return arr.reshape(n_frames, GRID_H, GRID_W, 3).astype(np.float32) / 255.0


class DotMatrixRenderer:
    """Quantizes low-res frames to the 72-color palette and renders a 5x5 dot grid."""

    def __init__(self) -> None:
        self.lut_levels = 32
        self.lut = build_palette_lut(PALETTE, self.lut_levels)
        self.bayer_tile = np.tile(
            BAYER_4X4, (GRID_H // 4 + 1, GRID_W // 4 + 1)
        )[:GRID_H, :GRID_W]

        cy, cx = np.mgrid[0:CELL_SIZE, 0:CELL_SIZE].astype(np.float32)
        center = (CELL_SIZE - 1) * 0.5
        r = np.hypot(cx - center, cy - center)

        self.dot_levels = 32
        lums = np.linspace(0.0, 1.0, self.dot_levels, dtype=np.float32)[:, None, None]
        rad = 1.32 + 0.44 * lums
        disc = 1.0 - smoothstep((r[None, :, :] - (rad - 0.55)) / 0.95)
        core = np.exp(-0.75 * (r[None, :, :] ** 2))
        kernels = 0.04 + 0.96 * (0.90 * disc + 0.10 * core)
        self.dot_lut_q = np.clip(np.round(kernels * 256.0), 0, 256).astype(np.uint16)
        self.palette_u8 = np.clip(np.round(PALETTE * 255.0), 0, 255).astype(np.uint16)

    def quantize_indices(self, rgb: np.ndarray) -> np.ndarray:
        """Ordered-dithered palette quantization returning (GRID_H, GRID_W) palette indices."""
        dithered = np.clip(rgb + (self.bayer_tile - 0.5)[..., None] * 0.042, 0.0, 1.0)
        q = np.clip(
            np.round(dithered * (self.lut_levels - 1)).astype(np.int32),
            0,
            self.lut_levels - 1,
        )
        return self.lut[q[..., 0], q[..., 1], q[..., 2]]

    def render_to_surface(self, rgb: np.ndarray, target: pygame.Surface) -> None:
        """Quantize low-res RGB, draw brightness-modulated round dots + soft haze & bloom."""
        idx = self.quantize_indices(rgb)
        pix = PALETTE[idx]
        pix_u16 = self.palette_u8[idx]

        lum = 0.30 * pix[..., 0] + 0.59 * pix[..., 1] + 0.11 * pix[..., 2]
        lum_idx = np.clip(
            np.round(lum * (self.dot_levels - 1)).astype(np.int32), 0, self.dot_levels - 1
        )
        dot_weights = self.dot_lut_q[lum_idx].transpose(0, 2, 1, 3)
        dotted_u8 = ((pix_u16[:, None, :, None, :] * dot_weights[..., None]) >> 8).astype(np.uint8)
        dotted_u8 = dotted_u8.reshape(WIN_H, WIN_W, 3).transpose(1, 0, 2)

        pix_half = 0.25 * (
            pix[0::2, 0::2] + pix[0::2, 1::2] + pix[1::2, 0::2] + pix[1::2, 1::2]
        )
        haze_lo = box_blur_rgb(pix_half, 1)
        haze_surf = pygame.surfarray.make_surface(
            (np.clip(haze_lo, 0.0, 1.0) * 255).astype(np.uint8).transpose(1, 0, 2)
        )
        haze_full = pygame.transform.smoothscale(haze_surf, (WIN_W, WIN_H))
        haze_full.set_alpha(30)

        shine = np.clip(pix_half - 0.76, 0.0, 1.0) * 1.55
        bloom_lo = box_blur_rgb(shine, 1) * 0.50 + box_blur_rgb(shine, 2) * 0.42
        bloom_surf = pygame.surfarray.make_surface(
            (np.clip(bloom_lo, 0.0, 1.0) * 255).astype(np.uint8).transpose(1, 0, 2)
        )
        bloom_full = pygame.transform.smoothscale(bloom_surf, (WIN_W, WIN_H))

        pygame.surfarray.blit_array(target, dotted_u8)
        target.blit(haze_full, (0, 0))
        target.blit(bloom_full, (0, 0), special_flags=pygame.BLEND_ADD)


class ObitoRinScene:
    """Combines upright dot-matrix video frames with scene-matched drifting particles & subtle glow."""

    def __init__(self, frames: np.ndarray) -> None:
        self.frames = frames
        self.n_frames = len(frames)
        self.duration_sec = self.n_frames / float(FPS)

        # Ambient particles shared conceptually with extended_scene.js
        rng = np.random.default_rng(7701)
        self.n_motes = 46
        self.mote_x0 = rng.uniform(0.0, float(GRID_W), self.n_motes)
        self.mote_y0 = rng.uniform(0.0, float(GRID_H), self.n_motes)
        self.mote_speed_x = rng.uniform(-3.8, 3.8, self.n_motes)
        self.mote_speed_y = rng.uniform(2.2, 6.2, self.n_motes)
        self.mote_amp = rng.uniform(1.5, 4.5, self.n_motes)
        self.mote_freq = rng.uniform(0.9, 2.2, self.n_motes)
        self.mote_phase = rng.uniform(0.0, 2.0 * math.pi, self.n_motes)
        self.mote_slot = rng.uniform(0.0, 1.0, self.n_motes)

    def mood_weights(self, t_sec: float) -> tuple[float, float, float]:
        """Return (cliff_w, forest_meadow_w, pink_afterlife_w) smoothly across the 31.07s arc."""
        cliff = 1.0 - float(smoothstep((t_sec - 2.35) / 0.55))
        pink = float(smoothstep((t_sec - 16.05) / 0.55))
        forest = max(0.0, 1.0 - cliff - pink)
        return cliff, forest, pink

    def render_frame(self, t_sec: float) -> tuple[np.ndarray, tuple[float, float, float]]:
        """Sample frame at t_sec, apply subtle clarity + ambient sakura/sunlit motes."""
        idx = int(np.clip(round(t_sec * FPS), 0, self.n_frames - 1))
        img = self.frames[idx].copy()

        # Gentle clarity & color richness so 5x5 dot-matrix pops cleanly
        luma = (0.30 * img[..., 0] + 0.59 * img[..., 1] + 0.11 * img[..., 2])[..., None]
        img = np.clip(luma + (img - luma) * 1.06, 0.0, 1.0)

        cliff_w, forest_w, pink_w = self.mood_weights(t_sec)

        # Keep central face zone uncluttered during close-ups
        face_x0, face_x1 = int(GRID_W * 0.29), int(GRID_W * 0.71)
        face_y0, face_y1 = int(GRID_H * 0.21), int(GRID_H * 0.77)

        # Subtle drifting particles: sunlit dust/pollen in forest/meadow, sakura petals in pink act
        if pink_w > 0.15:
            petal_col = np.array([1.00, 0.80, 0.94], dtype=np.float32)
            spark_col = np.array([1.00, 0.95, 0.99], dtype=np.float32)
            for k in range(self.n_motes):
                if self.mote_slot[k] > 0.78 * pink_w:
                    continue
                wy = int((self.mote_y0[k] + t_sec * self.mote_speed_y[k]) % GRID_H)
                wx = int(
                    (
                        self.mote_x0[k]
                        + t_sec * (self.mote_speed_x[k] - 1.6)
                        + self.mote_amp[k] * math.sin(t_sec * self.mote_freq[k] + self.mote_phase[k])
                    )
                    % GRID_W
                )
                if face_x0 <= wx <= face_x1 and face_y0 <= wy <= face_y1 and (k % 3 != 0):
                    continue
                col = spark_col if (k % 4 == 0) else petal_col
                a = 0.46 * pink_w
                img[wy, wx] = np.clip(img[wy, wx] * (1.0 - a) + col * a, 0.0, 1.0)
        elif forest_w > 0.25:
            mote_col = np.array([0.96, 0.98, 0.78], dtype=np.float32)
            for k in range(self.n_motes):
                if self.mote_slot[k] > 0.48 * forest_w:
                    continue
                wy = int((self.mote_y0[k] - t_sec * (self.mote_speed_y[k] * 0.45)) % GRID_H)
                wx = int(
                    (
                        self.mote_x0[k]
                        + t_sec * (self.mote_speed_x[k] * 0.6)
                        + self.mote_amp[k] * math.sin(t_sec * self.mote_freq[k] + self.mote_phase[k])
                    )
                    % GRID_W
                )
                if face_x0 <= wx <= face_x1 and face_y0 <= wy <= face_y1 and (k % 3 != 0):
                    continue
                a = 0.34 * forest_w
                img[wy, wx] = np.clip(img[wy, wx] * (1.0 - a) + mote_col * a, 0.0, 1.0)
        elif cliff_w > 0.25:
            dust_col = np.array([0.90, 0.84, 0.72], dtype=np.float32)
            for k in range(self.n_motes):
                if self.mote_slot[k] > 0.32 * cliff_w:
                    continue
                wy = int((self.mote_y0[k] + t_sec * 1.1) % GRID_H)
                wx = int((self.mote_x0[k] + t_sec * 3.0) % GRID_W)
                if face_x0 <= wx <= face_x1 and face_y0 <= wy <= face_y1:
                    continue
                a = 0.28 * cliff_w
                img[wy, wx] = np.clip(img[wy, wx] * (1.0 - a) + dust_col * a, 0.0, 1.0)

        return np.clip(img, 0.0, 1.0), (cliff_w, forest_w, pink_w)


# 6-pixel-tall proportional bold pixel font for 170x96 dot-matrix lyric rendering
PIXEL_FONT_6: dict[str, tuple[str, ...]] = {
    "A": (".##.", "#..#", "####", "#..#", "#..#", "#..#"),
    "B": ("###.", "#..#", "###.", "#..#", "#..#", "###."),
    "C": (".###", "#...", "#...", "#...", "#...", ".###"),
    "D": ("###.", "#..#", "#..#", "#..#", "#..#", "###."),
    "E": ("####", "#...", "###.", "#...", "#...", "####"),
    "F": ("####", "#...", "###.", "#...", "#...", "#..."),
    "G": (".###", "#...", "#.##", "#..#", "#..#", ".###"),
    "H": ("#..#", "#..#", "####", "#..#", "#..#", "#..#"),
    "I": ("###", ".#.", ".#.", ".#.", ".#.", "###"),
    "J": ("..##", "...#", "...#", "#..#", "#..#", ".##."),
    "K": ("#..#", "#.#.", "##..", "#.#.", "#..#", "#..#"),
    "L": ("#...", "#...", "#...", "#...", "#...", "####"),
    "M": ("#...#", "##.##", "#.#.#", "#...#", "#...#", "#...#"),
    "N": ("#..#", "##.#", "#.##", "#..#", "#..#", "#..#"),
    "O": (".##.", "#..#", "#..#", "#..#", "#..#", ".##."),
    "P": ("###.", "#..#", "###.", "#...", "#...", "#..."),
    "Q": (".##.", "#..#", "#..#", "#.##", ".###", "...#"),
    "R": ("###.", "#..#", "###.", "#.#.", "#..#", "#..#"),
    "S": (".###", "#...", ".##.", "...#", "...#", "###."),
    "T": ("###", ".#.", ".#.", ".#.", ".#.", ".#."),
    "U": ("#..#", "#..#", "#..#", "#..#", "#..#", ".##."),
    "V": ("#..#", "#..#", "#..#", "#..#", ".##.", ".##."),
    "W": ("#...#", "#...#", "#.#.#", "#.#.#", "##.##", "#...#"),
    "X": ("#..#", "#..#", ".##.", ".##.", "#..#", "#..#"),
    "Y": ("#..#", "#..#", ".##.", ".#..", ".#..", ".#.."),
    "Z": ("####", "..#.", ".#..", "#...", "#...", "####"),
    "a": ("....", ".###", "...#", ".###", "#..#", ".###"),
    "b": ("#...", "#...", "###.", "#..#", "#..#", "###."),
    "c": ("....", ".###", "#...", "#...", "#...", ".###"),
    "d": ("...#", "...#", ".###", "#..#", "#..#", ".###"),
    "e": ("....", ".##.", "#..#", "####", "#...", ".###"),
    "f": (".##", "#..", "###", "#..", "#..", "#.."),
    "g": ("....", ".###", "#..#", ".###", "...#", "###."),
    "h": ("#...", "#...", "###.", "#..#", "#..#", "#..#"),
    "i": ("#", ".", "#", "#", "#", "#"),
    "j": (".#", "..", ".#", ".#", "#.", ".#"),
    "k": ("#..", "#.#", "##.", "#.#", "#.#", "#.#"),
    "l": ("#.", "#.", "#.", "#.", "#.", ".#"),
    "m": (".....", ".#.#.", "#.#.#", "#.#.#", "#...#", "#...#"),
    "n": ("....", "###.", "#..#", "#..#", "#..#", "#..#"),
    "o": ("....", ".##.", "#..#", "#..#", "#..#", ".##."),
    "p": ("....", "###.", "#..#", "###.", "#...", "#..."),
    "q": ("....", ".###", "#..#", ".###", "...#", "...#"),
    "r": ("...", ".##", "#..", "#..", "#..", "#.."),
    "s": ("....", ".###", "#...", ".##.", "...#", "###."),
    "t": (".#.", "###", ".#.", ".#.", ".#.", "..#"),
    "u": ("....", "#..#", "#..#", "#..#", "#..#", ".###"),
    "v": ("....", "#..#", "#..#", "#..#", ".##.", ".##."),
    "w": (".....", "#...#", "#.#.#", "#.#.#", ".#.#.", ".#.#."),
    "x": ("....", "#..#", ".##.", ".##.", "#..#", "#..#"),
    "y": ("....", "#..#", "#..#", ".###", "...#", "###."),
    "z": ("....", "####", "..#.", ".#..", "#...", "####"),
    "'": ("#", "#", ".", ".", ".", "."),
    ",": ("..", "..", "..", "..", ".#", "#."),
    ".": (".", ".", ".", ".", ".", "#"),
    "!": ("#", "#", "#", "#", ".", "#"),
    "?": (".##.", "#..#", "..#.", ".#..", "....", ".#.."),
    "-": ("...", "...", "###", "...", "...", "..."),
    " ": ("..", "..", "..", "..", "..", ".."),
}


def render_pixel_text_mask(lines: list[str], y_bottom: int = 128) -> np.ndarray:
    """Render 1 or 2 centered lines of 6px pixel text into a (GRID_H, GRID_W) float32 mask."""
    mask = np.zeros((GRID_H, GRID_W), dtype=np.float32)
    line_h = 6
    line_gap = 2
    n_lines = min(2, len(lines))
    total_h = n_lines * line_h + max(0, n_lines - 1) * line_gap
    y0 = y_bottom - total_h

    for li, text in enumerate(lines[:2]):
        glyphs = [PIXEL_FONT_6.get(ch, PIXEL_FONT_6[" "]) for ch in text]
        widths = [len(g[0]) for g in glyphs]
        total_w = sum(widths) + max(0, len(widths) - 1)
        x_cur = (GRID_W - total_w) // 2
        y_cur = y0 + li * (line_h + line_gap)
        for g, gw in zip(glyphs, widths):
            for ry, row in enumerate(g):
                yy = y_cur + ry
                if 0 <= yy < GRID_H:
                    for rx, ch in enumerate(row):
                        if ch == "#":
                            xx = x_cur + rx
                            if 0 <= xx < GRID_W:
                                mask[yy, xx] = 1.0
            x_cur += gw + 1
    return mask


class LyricOverlay:
    """Pre-renders dot-matrix lyric masks and adapts contrast against any scene background."""

    def __init__(self, config_path: Path) -> None:
        self.entries: list[dict] = []
        if config_path.exists():
            data = json.loads(config_path.read_text(encoding="utf-8"))
            raw_entries = data.get("lyrics", [])
        else:
            raw_entries = []

        for item in raw_entries:
            lines = item.get("display_lines") or [item["text"]]
            mask = render_pixel_text_mask(lines, y_bottom=128)
            sh_down = np.roll(mask, 1, axis=0)
            sh_diag = np.roll(np.roll(mask, 1, axis=0), 1, axis=1)
            sh_right = np.roll(mask, 1, axis=1)
            shadow = np.clip(
                np.maximum(sh_diag, np.maximum(sh_down * 0.88, sh_right * 0.58)) - mask,
                0.0,
                1.0,
            )
            aura = box_blur_rgb(mask[..., None], 1)[..., 0]
            aura = np.clip(aura - mask * 0.65 - shadow * 0.5, 0.0, 1.0)
            soft_cloud = np.clip(box_blur_rgb(mask[..., None], 2)[..., 0] * 1.6, 0.0, 1.0)
            region_mask = (mask > 0.1) | (shadow > 0.1)
            self.entries.append(
                {
                    "start": float(item["start"]),
                    "end": float(item["end"]),
                    "mask": mask,
                    "shadow": shadow,
                    "aura": aura,
                    "soft_cloud": soft_cloud,
                    "region_mask": region_mask,
                }
            )

    def apply(
        self,
        img: np.ndarray,
        audio_t: float | None,
        mood_w: tuple[float, float, float],
    ) -> None:
        if audio_t is None or not self.entries:
            return
        fade_in = 0.22
        fade_out = 0.25
        cliff_w, forest_w, pink_w = mood_w
        core_col = (
            cliff_w * np.array([1.00, 0.96, 0.88], dtype=np.float32)
            + forest_w * np.array([0.99, 0.98, 0.90], dtype=np.float32)
            + pink_w * np.array([1.00, 0.95, 0.98], dtype=np.float32)
        )
        glow_col = (
            cliff_w * np.array([0.96, 0.84, 0.62], dtype=np.float32)
            + forest_w * np.array([0.82, 0.96, 0.72], dtype=np.float32)
            + pink_w * np.array([0.98, 0.72, 0.90], dtype=np.float32)
        )

        for entry in self.entries:
            s, e = entry["start"], entry["end"]
            if s <= audio_t <= e:
                a_in = float(smoothstep((audio_t - s) / fade_in))
                a_out = float(smoothstep((e - audio_t) / fade_out))
                alpha = min(a_in, a_out)
                if alpha <= 0.01:
                    return

                bg_lum_map = 0.30 * img[..., 0] + 0.59 * img[..., 1] + 0.11 * img[..., 2]
                bg_lum_p85 = float(np.percentile(bg_lum_map[entry["region_mask"]], 85))
                contrast_need = float(smoothstep((bg_lum_p85 - 0.38) / 0.42))

                local_dark = np.clip((bg_lum_map - 0.15) / 0.65, 0.38, 1.0)
                sh_strength = (0.62 + 0.34 * contrast_need) * local_dark
                bright_bg = float(smoothstep((bg_lum_p85 - 0.65) / 0.22))
                if bright_bg > 0.01:
                    cloud_k = (entry["soft_cloud"] * (0.50 * bright_bg * alpha))[..., None]
                    img *= 1.0 - cloud_k

                img *= 1.0 - (entry["shadow"] * sh_strength * alpha)[..., None]
                aura = (entry["aura"] * ((0.24 - 0.10 * bright_bg) * alpha))[..., None]
                img += aura * glow_col

                m = (entry["mask"] * (0.98 * alpha))[..., None]
                img[:] = img * (1.0 - m) + core_col * m
                np.clip(img, 0.0, 1.0, out=img)
                return


def build_border_profile_payload(frames: np.ndarray, step: int = 2) -> dict:
    """Extract compact 15fps perimeter RGB profiles & noise grids for seamless extended_scene.js."""
    sampled = frames[::step].copy()
    luma = (0.30 * sampled[..., 0] + 0.59 * sampled[..., 1] + 0.11 * sampled[..., 2])[..., None]
    sampled = np.clip(luma + (sampled - luma) * 1.06, 0.0, 1.0)
    n_kf = len(sampled)

    # Bin perimeter: 17 along X (top & bot), 10 along Y (left & right)
    x_bins = np.linspace(0, GRID_W - 1, 17).astype(np.int32)
    y_bins = np.linspace(0, GRID_H - 1, 10).astype(np.int32)

    top_strip = sampled[:, 0:2, :, :].mean(axis=1)[:, x_bins, :]     # (n_kf, 17, 3)
    bot_strip = sampled[:, -2:, :, :].mean(axis=1)[:, x_bins, :]     # (n_kf, 17, 3)
    left_strip = sampled[:, :, 0:2, :].mean(axis=2)[:, y_bins, :]    # (n_kf, 10, 3)
    right_strip = sampled[:, :, -2:, :].mean(axis=2)[:, y_bins, :]   # (n_kf, 10, 3)

    packed = np.concatenate(
        [
            top_strip.reshape(n_kf, -1),
            bot_strip.reshape(n_kf, -1),
            left_strip.reshape(n_kf, -1),
            right_strip.reshape(n_kf, -1),
        ],
        axis=1,
    )
    packed_u8 = np.clip(np.round(packed * 255.0), 0, 255).astype(np.uint8)

    noise_a = np.clip(np.round(make_noise_grid(501, 64, 64) * 255.0), 0, 255).astype(np.uint8)
    noise_b = np.clip(np.round(make_noise_grid(602, 64, 64) * 255.0), 0, 255).astype(np.uint8)

    return {
        "fps": FPS / float(step),
        "n_keyframes": n_kf,
        "duration_sec": len(frames) / float(FPS),
        "nx": 17,
        "ny": 10,
        "stride_bytes": int(packed_u8.shape[1]),
        "borders_b64": base64.b64encode(packed_u8.tobytes()).decode("ascii"),
        "noise_a_b64": base64.b64encode(noise_a.tobytes()).decode("ascii"),
        "noise_b_b64": base64.b64encode(noise_b.tobytes()).decode("ascii"),
    }


def export_mp4(
    scene: ObitoRinScene,
    renderer: DotMatrixRenderer,
    lyrics: LyricOverlay,
    audio_path: Path | None,
    output_mp4: Path,
    duration_sec: float,
) -> None:
    """Render exact 30 fps frames and mux with audio (or clean silent stereo AAC if pending)."""
    ffmpeg_exe = get_ffmpeg_exe()
    n_frames = int(math.ceil(duration_sec * FPS))
    surf = pygame.Surface((WIN_W, WIN_H))

    cmd = [
        ffmpeg_exe,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{WIN_W}x{WIN_H}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(FPS),
        "-i",
        "-",
    ]
    if audio_path is not None and audio_path.exists():
        cmd += ["-i", str(audio_path)]
    else:
        cmd += ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"]

    cmd += [
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-c:a",
        "aac",
        "-ar",
        "48000",
        "-ac",
        "2",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        "-shortest",
        str(output_mp4),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None
    try:
        for i in range(n_frames):
            t_sec = i / float(FPS)
            frame_rgb, mood_w = scene.render_frame(t_sec)
            lyrics.apply(frame_rgb, t_sec, mood_w)
            renderer.render_to_surface(frame_rgb, surf)
            raw = pygame.image.tobytes(surf, "RGB")
            proc.stdin.write(raw)
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed ({ret})")
    finally:
        if proc.poll() is None:
            proc.kill()


def main() -> None:
    parser = argparse.ArgumentParser(description="Obito & Rin dot-matrix renderer")
    parser.add_argument("--source", type=str, default=SOURCE_VIDEO, help="Source MP4 path")
    parser.add_argument("--audio", type=str, default="", help="Optional master audio path")
    parser.add_argument("--screenshot", type=str, default="", help="Save a single frame PNG and exit")
    parser.add_argument("--time", type=float, default=0.0, help="Start/screenshot time in seconds")
    parser.add_argument("--export-mp4", type=str, default="", help="Export synchronized MP4 and exit")
    parser.add_argument("--export-borders", type=str, default="", help="Export border profile JSON and exit")
    parser.add_argument("--no-rotate", action="store_true", help="Skip 90-deg CCW rotation on source")
    parser.add_argument("--no-audio", action="store_true", help="Run without audio playback")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    source_path = Path(args.source)
    if not source_path.is_absolute():
        source_path = base_dir / source_path
    lyrics_path = base_dir / LYRICS_FILE

    frames = load_upright_video_frames(source_path, rotate_ccw=not args.no_rotate)

    if args.export_borders:
        payload = build_border_profile_payload(frames)
        Path(args.export_borders).write_text(json.dumps(payload), encoding="utf-8")
        return

    audio_path: Path | None = None
    if args.audio:
        p = Path(args.audio)
        audio_path = p if p.is_absolute() else base_dir / p
    elif lyrics_path.exists():
        cfg_audio = json.loads(lyrics_path.read_text(encoding="utf-8")).get("audio_file")
        if cfg_audio:
            p = base_dir / str(cfg_audio)
            if p.exists():
                audio_path = p

    if args.screenshot or args.export_mp4:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("obito_rin.py")
    clock = pygame.time.Clock()

    scene = ObitoRinScene(frames)
    renderer = DotMatrixRenderer()
    lyrics = LyricOverlay(lyrics_path)
    total_duration = probe_audio_duration(audio_path, scene.duration_sec)

    if args.screenshot:
        frame_rgb, mood_w = scene.render_frame(args.time)
        lyrics.apply(frame_rgb, args.time, mood_w)
        renderer.render_to_surface(frame_rgb, screen)
        pygame.image.save(screen, args.screenshot)
        pygame.quit()
        return

    if args.export_mp4:
        out_p = Path(args.export_mp4)
        if not out_p.is_absolute():
            out_p = base_dir / out_p
        export_mp4(scene, renderer, lyrics, audio_path, out_p, total_duration)
        pygame.quit()
        return

    audio_end_event = pygame.USEREVENT + 1
    audio_active = False
    if not args.no_audio and audio_path is not None and audio_path.exists():
        pygame.mixer.init(frequency=48000, channels=2)
        pygame.mixer.music.load(str(audio_path))
        pygame.mixer.music.set_endevent(audio_end_event)
        pygame.mixer.music.play(start=args.time if args.time > 0.0 else 0.0)
        audio_active = True

    running = True
    t_sec = args.time
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                running = False
            elif audio_active and event.type == audio_end_event:
                running = False

        if not running:
            break

        if audio_active:
            pos_ms = pygame.mixer.music.get_pos()
            if pos_ms < 0 or not pygame.mixer.music.get_busy():
                break
            t_sec = args.time + pos_ms / 1000.0
            if t_sec >= total_duration:
                break
        elif t_sec >= total_duration:
            break

        frame_rgb, mood_w = scene.render_frame(t_sec)
        lyrics.apply(frame_rgb, t_sec, mood_w)
        renderer.render_to_surface(frame_rgb, screen)
        pygame.display.flip()

        if not audio_active:
            t_sec += 1.0 / FPS
        clock.tick(FPS)

    if pygame.mixer.get_init():
        pygame.mixer.music.stop()
        pygame.mixer.music.unload()
        pygame.mixer.quit()
    pygame.quit()


if __name__ == "__main__":
    main()
