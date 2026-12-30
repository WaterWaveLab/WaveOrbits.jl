# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
"""Reusable house-style GIF encoder helper for WaterWaveLab tutorial animations."""
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image


def fig_to_rgb(fig):
    """Rasterize a matplotlib Figure to a contiguous uint8 RGB array (fixed size)."""
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return np.ascontiguousarray(buf[:, :, :3])


def save_gif(frames, path, fps=16, end_hold_ms=0, max_colors=64, dither=False):
    """Save equal-shape uint8 RGB frames as an optimized looping house-style GIF."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise ValueError("save_gif requires at least one frame")
    base_ms = max(20, int(round(1000.0 / fps)))
    durations = [base_ms] * len(frames)
    if end_hold_ms > 0:
        durations[-1] = base_ms + int(end_hold_ms)

    step = max(1, len(frames) // 12)
    samples = frames[::step]
    if samples[-1] is not frames[-1]:
        samples.append(frames[-1])
    strip = Image.fromarray(np.vstack(samples), mode="RGB")
    palette_img = strip.quantize(
        colors=max_colors,
        method=Image.Quantize.MEDIANCUT,
        dither=Image.Dither.NONE,
    )
    dither_mode = Image.Dither.FLOYDSTEINBERG if dither else Image.Dither.NONE
    paletted = [
        Image.fromarray(fr, mode="RGB").quantize(palette=palette_img, dither=dither_mode)
        for fr in frames
    ]

    with tempfile.TemporaryDirectory() as tmp:
        raw_gif = Path(tmp) / "raw.gif"
        paletted[0].save(
            raw_gif,
            save_all=True,
            append_images=paletted[1:],
            duration=durations,
            loop=0,
            optimize=False,
            disposal=2,
        )
        gifsicle = shutil.which("gifsicle")
        if gifsicle:
            opt_gif = Path(tmp) / "opt.gif"
            res = subprocess.run(
                [gifsicle, "-O3", "--no-warnings", str(raw_gif), "-o", str(opt_gif)],
                capture_output=True,
            )
            if res.returncode == 0 and opt_gif.exists():
                if opt_gif.stat().st_size > 500_000:
                    lossy_gif = Path(tmp) / "lossy.gif"
                    res2 = subprocess.run(
                        [gifsicle, "-O3", "--lossy=25", "--no-warnings", str(raw_gif), "-o", str(lossy_gif)],
                        capture_output=True,
                    )
                    if res2.returncode == 0 and lossy_gif.exists() and lossy_gif.stat().st_size < opt_gif.stat().st_size:
                        opt_gif = lossy_gif
                shutil.copy2(opt_gif, path)
                return path
        shutil.copy2(raw_gif, path)
        return path
