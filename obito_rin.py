"""Procedural white-on-black dot-matrix Obito & Rin renderer and MP4 exporter."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np
import pygame
from scipy.ndimage import gaussian_filter, sobel

# Logical grid (16:9 upright) and 5x5 dot-matrix upscale -> 850x480
GRID_W, GRID_H = 170, 96
CELL_SIZE = 5
WIN_W, WIN_H = GRID_W * CELL_SIZE, GRID_H * CELL_SIZE
FPS = 30
SOURCE_VIDEO = "source_obito_rin.mp4"
MASKS_FILE = "person_masks.npz"
LYRICS_FILE = "lyrics_timestamps.json"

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

# 32-level pure monochrome palette: #000000 pure black background -> crisp silver/white character dots
PALETTE_HEX = ["#000000"] + [
    f"#{v:02x}{v:02x}{v:02x}"
    for v in np.round(np.linspace(24, 255, 31)).astype(int).tolist()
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
    vf_parts.append(f"scale={GRID_W}:{GRID_H}:flags=area")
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
    """Quantizes low-res frames to monochrome white-on-black and stamps 5x5 circular dots."""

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
        rad = 1.55 + 0.65 * lums
        disc = 1.0 - smoothstep((r[None, :, :] - (rad - 0.65)) / 1.15)
        core = np.exp(-0.55 * (r[None, :, :] ** 2))
        kernels = 0.04 + 0.96 * (0.90 * disc + 0.10 * core)
        self.dot_lut_q = np.clip(np.round(kernels * 256.0), 0, 256).astype(np.uint16)
        self.palette_u8 = np.clip(np.round(PALETTE * 255.0), 0, 255).astype(np.uint16)

    def quantize_indices(self, rgb: np.ndarray) -> np.ndarray:
        """Ordered-dithered monochrome quantization keeping true #000000 background pure black."""
        dither = (self.bayer_tile - 0.5)[..., None] * 0.032
        is_bg = np.max(rgb, axis=-1, keepdims=True) < 0.02
        dithered = np.where(is_bg, 0.0, np.clip(rgb + dither, 0.03, 1.0))
        q = np.clip(
            np.round(dithered * (self.lut_levels - 1)).astype(np.int32),
            0,
            self.lut_levels - 1,
        )
        return self.lut[q[..., 0], q[..., 1], q[..., 2]]

    def render_to_surface(self, rgb: np.ndarray, target: pygame.Surface) -> None:
        """Quantize low-res RGB, draw white circular dots on pure #000000 black + subtle bloom."""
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
        haze_full.set_alpha(26)

        shine = np.clip(pix_half - 0.72, 0.0, 1.0) * 1.45
        bloom_lo = box_blur_rgb(shine, 1) * 0.48 + box_blur_rgb(shine, 2) * 0.38
        bloom_surf = pygame.surfarray.make_surface(
            (np.clip(bloom_lo, 0.0, 1.0) * 255).astype(np.uint8).transpose(1, 0, 2)
        )
        bloom_full = pygame.transform.smoothscale(bloom_surf, (WIN_W, WIN_H))

        pygame.surfarray.blit_array(target, dotted_u8)
        target.blit(haze_full, (0, 0))
        target.blit(bloom_full, (0, 0), special_flags=pygame.BLEND_ADD)


class ObitoRinScene:
    """Isolates Obito & Rin onto a pure #000000 black background with sculpted white dot-matrix shading."""

    def __init__(self, frames: np.ndarray, masks: np.ndarray) -> None:
        self.frames = frames
        self.masks = masks
        self.n_frames = len(frames)
        self.duration_sec = self.n_frames / float(FPS)

    def render_frame(self, t_sec: float) -> np.ndarray:
        idx = int(np.clip(round(t_sec * FPS), 0, self.n_frames - 1))
        rgb = self.frames[idx]
        m = self.masks[idx].astype(np.float32) / 255.0

        lum = 0.30 * rgb[..., 0] + 0.59 * rgb[..., 1] + 0.11 * rgb[..., 2]
        blur_l = gaussian_filter(lum, sigma=1.6)
        ink = np.clip((blur_l - lum) * 2.6, 0.0, 0.55)

        # Lift dark outfits/hair so every detail reads cleanly in bright white dots on #000000
        tone = 0.38 + 0.62 * (np.clip(lum, 0.0, 1.0) ** 0.65)
        tone = np.clip(tone - ink, 0.10, 1.0)

        gx = sobel(m, axis=1)
        gy = sobel(m, axis=0)
        rim = np.clip(np.hypot(gx, gy) * 0.48, 0.0, 0.38) * (m > 0.16)

        fg = np.clip((m - 0.18) / 0.34, 0.0, 1.0)
        val = np.clip(tone + rim, 0.0, 1.0) * fg
        return np.stack([val, val, val], axis=-1)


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


def render_pixel_text_mask(lines: list[str], y_bottom: int = 90) -> np.ndarray:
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
    """Pre-renders crisp white dot-matrix lyric masks with strong contrast shadow over white dots."""

    def __init__(self, config_path: Path) -> None:
        self.entries: list[dict] = []
        if config_path.exists():
            data = json.loads(config_path.read_text(encoding="utf-8"))
            raw_entries = data.get("lyrics", [])
        else:
            raw_entries = []

        for item in raw_entries:
            lines = item.get("display_lines") or [item["text"]]
            mask = render_pixel_text_mask(lines, y_bottom=90)
            sh_down = np.roll(mask, 1, axis=0)
            sh_diag = np.roll(np.roll(mask, 1, axis=0), 1, axis=1)
            sh_right = np.roll(mask, 1, axis=1)
            shadow = np.clip(
                np.maximum(sh_diag, np.maximum(sh_down * 0.92, sh_right * 0.65)) - mask,
                0.0,
                1.0,
            )
            soft_cloud = np.clip(box_blur_rgb(mask[..., None], 2)[..., 0] * 1.8, 0.0, 1.0)
            self.entries.append(
                {
                    "start": float(item["start"]),
                    "end": float(item["end"]),
                    "mask": mask,
                    "shadow": shadow,
                    "soft_cloud": soft_cloud,
                }
            )

    def apply(self, img: np.ndarray, audio_t: float | None) -> None:
        if audio_t is None or not self.entries:
            return
        fade_in = 0.22
        fade_out = 0.25
        core_col = np.array([1.00, 1.00, 1.00], dtype=np.float32)

        for entry in self.entries:
            s, e = entry["start"], entry["end"]
            if s <= audio_t <= e:
                a_in = float(smoothstep((audio_t - s) / fade_in))
                a_out = float(smoothstep((e - audio_t) / fade_out))
                alpha = min(a_in, a_out)
                if alpha <= 0.01:
                    return

                img *= 1.0 - (entry["soft_cloud"] * (0.65 * alpha))[..., None]
                img *= 1.0 - (entry["shadow"] * (0.95 * alpha))[..., None]
                m = (entry["mask"] * alpha)[..., None]
                img[:] = img * (1.0 - m) + core_col * m
                np.clip(img, 0.0, 1.0, out=img)
                return


def export_mp4(
    scene: ObitoRinScene,
    renderer: DotMatrixRenderer,
    lyrics: LyricOverlay,
    audio_path: Path | None,
    output_mp4: Path,
    duration_sec: float,
) -> None:
    """Render exact 30 fps frames and mux with audio (or silent stereo AAC if pending)."""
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
            frame_rgb = scene.render_frame(t_sec)
            lyrics.apply(frame_rgb, t_sec)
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
    parser = argparse.ArgumentParser(description="Obito & Rin white-on-black dot-matrix renderer")
    parser.add_argument("--source", type=str, default=SOURCE_VIDEO, help="Source MP4 path")
    parser.add_argument("--masks", type=str, default=MASKS_FILE, help="Precomputed person masks NPZ")
    parser.add_argument("--audio", type=str, default="", help="Optional master audio path")
    parser.add_argument("--screenshot", type=str, default="", help="Save a single frame PNG and exit")
    parser.add_argument("--time", type=float, default=0.0, help="Start/screenshot time in seconds")
    parser.add_argument("--export-mp4", type=str, default="", help="Export synchronized MP4 and exit")
    parser.add_argument("--no-rotate", action="store_true", help="Skip 90-deg CCW rotation on source")
    parser.add_argument("--no-audio", action="store_true", help="Run without audio playback")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    source_path = Path(args.source)
    if not source_path.is_absolute():
        source_path = base_dir / source_path
    masks_path = Path(args.masks)
    if not masks_path.is_absolute():
        masks_path = base_dir / masks_path
    lyrics_path = base_dir / LYRICS_FILE

    frames = load_upright_video_frames(source_path, rotate_ccw=not args.no_rotate)
    if not masks_path.exists():
        raise FileNotFoundError(f"Person masks file not found: {masks_path}")
    masks = np.load(masks_path)["masks"]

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

    scene = ObitoRinScene(frames, masks)
    renderer = DotMatrixRenderer()
    lyrics = LyricOverlay(lyrics_path)
    total_duration = probe_audio_duration(audio_path, scene.duration_sec)

    if args.screenshot:
        frame_rgb = scene.render_frame(args.time)
        lyrics.apply(frame_rgb, args.time)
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

        frame_rgb = scene.render_frame(t_sec)
        lyrics.apply(frame_rgb, t_sec)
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
