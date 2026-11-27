#!/usr/bin/env python3
"""
Optimize export copies of the images under .build/opt_images/.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC_IMAGES = ROOT / "读书笔记" / "images"
DST_IMAGES = ROOT / ".build" / "opt_images" / "images"


def main():
    DST_IMAGES.mkdir(parents=True, exist_ok=True)
    orig_bytes = 0
    opt_bytes = 0
    count = 0

    for src in sorted(SRC_IMAGES.rglob("*")):
        if not src.is_file() or src.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        rel = src.relative_to(SRC_IMAGES)
        dst = DST_IMAGES / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        s_size = src.stat().st_size
        orig_bytes += s_size
        count += 1

        if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
            opt_bytes += dst.stat().st_size
            continue

        with Image.open(src) as im:
            w, h = im.size
            max_dim = 1850  # >260 DPI across full 180mm A4 column!
            if max(w, h) > max_dim:
                scale = max_dim / float(max(w, h))
                im = im.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)

            if src.suffix.lower() == ".png":
                # Convert RGBA with all-opaque alpha to RGB, and quantize giant >350KB plots cleanly to 256-color adaptive PNG if smaller
                if im.mode == "RGBA":
                    extrema = im.getchannel("A").getextrema()
                    if extrema == (255, 255):
                        im = im.convert("RGB")
                if s_size > 250_000 and im.mode in ("RGB", "RGBA"):
                    q_im = im.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
                    q_im.save(dst, format="PNG", optimize=True, compress_level=9)
                else:
                    im.save(dst, format="PNG", optimize=True, compress_level=9)
                # Never keep if larger than original
                if dst.stat().st_size >= s_size:
                    shutil.copy2(src, dst)
            else:
                im.convert("RGB").save(dst, format="JPEG", quality=88, optimize=True)
                if dst.stat().st_size >= s_size:
                    shutil.copy2(src, dst)

        opt_bytes += dst.stat().st_size

    print(
        f"[IMAGE OPT] Processed {count} images: {orig_bytes / (1024*1024):.2f} MB -> "
        f"{opt_bytes / (1024*1024):.2f} MB (saved {(1 - opt_bytes / max(1, orig_bytes)) * 100:.1f}%)"
    )


if __name__ == "__main__":
    main()
