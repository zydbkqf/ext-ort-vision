#!/usr/bin/env python3
"""Regenerate the OpenCV reference bytes for the resize regression test.

The PHPT compares the extension's resampler against these committed reference
bins.  This script requires `opencv-python` (cv2) and Python 3.8+; it is for
maintainers only and is not part of the test runtime.

    python3 tests/fixtures/gen_resize_refs.py

The source PNGs are produced by `generate.py`; the reference bins below are
the cv2 `INTER_LINEAR` 8-bit output, stored as packed HWC RGB bytes.
"""

from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent

# (source PNG, reference bin, target width, target height)
CASES = [
    ("resize-ramp.png", "resize-ramp.ref.3x4.bin", 3, 4),
    ("resize-blocks.png", "resize-blocks.ref.5x5.bin", 5, 5),
    ("resize-ramp2.png", "resize-ramp2.ref.4x6.bin", 4, 6),
    ("resize-noise.png", "resize-noise.ref.5x5.bin", 5, 5),
    ("resize-checker.png", "resize-checker.ref.5x5.bin", 5, 5),
    ("resize-row.png", "resize-row.ref.5x5.bin", 5, 5),
    ("resize-col.png", "resize-col.ref.5x5.bin", 5, 5),
    ("resize-up.png", "resize-up.ref.9x11.bin", 9, 11),
    ("resize-half.png", "resize-half.ref.7x9.bin", 7, 9),
]


def main() -> None:
    for src_name, ref_name, dw, dh in CASES:
        bgr = cv2.imread(str(BASE / src_name), cv2.IMREAD_COLOR)
        if bgr is None:
            raise SystemExit(f"cannot read {src_name}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        ref = cv2.resize(rgb, (dw, dh), interpolation=cv2.INTER_LINEAR)
        ref.astype(np.uint8).tofile(str(BASE / ref_name))
        print(f"{ref_name}: {dw}x{dh}")


if __name__ == "__main__":
    main()
