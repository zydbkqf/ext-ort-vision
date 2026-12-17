#!/usr/bin/env python3
"""Regenerate the deterministic decode fixtures.

PHPT reads the committed binary fixtures and never downloads images.  This
script is for maintainers only; it requires the ImageMagick `magick` binary
for JPEG encoding, and Python 3.8+ for the PNG/byte fixtures.

    python3 tests/fixtures/generate.py
"""

from pathlib import Path
import struct
import subprocess
import zlib

BASE = Path(__file__).resolve().parent


def _chunk(tag: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + tag
        + data
        + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    )


def _png(
    width: int,
    height: int,
    color_type: int,
    bit_depth: int,
    raw_rows: list[bytes],
    palette: list[list[int]] | None = None,
) -> bytes:
    ihdr = struct.pack(
        ">IIBBBBB", width, height, bit_depth, color_type, 0, 0, 0
    )
    out = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr)
    if palette is not None:
        out += _chunk(b"PLTE", b"".join(bytes(p) for p in palette))
    raw = b"".join(b"\x00" + row for row in raw_rows)
    out += _chunk(b"IDAT", zlib.compress(raw, 9))
    out += _chunk(b"IEND", b"")
    return out


def _magick(args: list[str], out: Path) -> None:
    subprocess.run(["magick", *args, str(out)], check=True)


def write_jpegs() -> None:
    # RGB 2x2 sRGB.
    _magick(["-size", "2x2", "xc:rgb(200,100,50)"], BASE / "rgb.jpg")

    # Grayscale 2x2.
    _magick(
        ["-size", "2x2", "xc:gray(50%)", "-colorspace", "Gray"],
        BASE / "gray.jpg",
    )

    # CMYK JPEG, rejected by v1.
    _magick(
        ["-size", "2x2", "xc:red", "-colorspace", "CMYK"],
        BASE / "cmyk.jpg",
    )


def write_interlace_png() -> None:
    # Adam7 interlaced 4x4 gray; v1 rejects it before the row reader, so the
    # committed fixture does not depend on GD being available at test time.
    _magick(
        ["-size", "4x4", "xc:gray50", "-colorspace", "Gray",
         "-interlace", "Plane"],
        BASE / "interlaced.png",
    )


def write_exif_jpeg() -> None:
    # 4x2 gray base, then inject APP1 EXIF Orientation = 6 (90 CW).
    base = BASE / "exif-base.jpg"
    _magick(
        ["-size", "4x2", "xc:gray(50%)", "-colorspace", "Gray"], base
    )
    jpeg = base.read_bytes()

    tiff = b"II" + struct.pack("<H", 42) + struct.pack("<I", 8)
    tiff += struct.pack("<H", 1)  # one IFD0 entry
    tiff += struct.pack("<HHII", 0x0112, 3, 1, 6)  # Orientation, SHORT, 1
    exif = b"Exif\x00\x00" + tiff
    app1 = b"\xff\xe1" + struct.pack(">H", len(exif) + 2) + exif

    assert jpeg[:2] == b"\xff\xd8"
    (BASE / "exif-orientation.jpg").write_bytes(jpeg[:2] + app1 + jpeg[2:])
    base.unlink()


def _tiff_orientation(orientation: int) -> bytes:
    # Little-endian TIFF holding one IFD0 entry: Orientation (0x0112, SHORT).
    tiff = b"II" + struct.pack("<H", 42) + struct.pack("<I", 8)
    tiff += struct.pack("<H", 1)
    tiff += struct.pack("<HHII", 0x0112, 3, 1, orientation)
    return tiff


def write_pngs() -> None:
    # 16-bit grayscale, sample 4779 (0x12AB); v1 keeps the high byte (18).
    v = 4779
    gray_row = (v.to_bytes(2, "big") * 2)
    (BASE / "gray.png").write_bytes(
        _png(2, 2, 0, 16, [gray_row, gray_row])
    )

    # Palette -> RGB, single entry (200,100,50).
    palette_row = bytes([0, 0])
    (BASE / "palette.png").write_bytes(
        _png(2, 2, 3, 8, [palette_row, palette_row], [[200, 100, 50]])
    )

    # 16-bit gray ramp spanning 0..65535, with >>8 bucket-boundary probes.
    # v1 keeps the high byte (v >> 8); expected 8-bit values are locked in
    # tests/008-png-16bit.phpt.
    ramp_values = [
        0, 128, 255, 256, 257, 511, 512,
        16384, 32768, 49151, 65279, 65280, 65534, 65535,
    ]
    ramp_row = b"".join(v.to_bytes(2, "big") for v in ramp_values)
    (BASE / "gray16-ramp.png").write_bytes(
        _png(len(ramp_values), 1, 0, 16, [ramp_row])
    )

    # RGBA: (0,0) red half-transparent, (1,1) opaque blue, rest black alpha 0.
    rows = [
        bytes([255, 0, 0, 128, 0, 0, 0, 0]),
        bytes([0, 0, 0, 0, 0, 0, 255, 255]),
    ]
    (BASE / "rgba.png").write_bytes(_png(2, 2, 6, 8, rows))

    # Oversized: palette 20000x2; the dimension check rejects before rows are
    # decoded, so the IDAT content is a stub.
    ihdr = struct.pack(">IIBBBBB", 20000, 2, 1, 3, 0, 0, 0)
    oversized = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"PLTE", bytes([200, 100, 50]))
        + _chunk(b"IDAT", zlib.compress(b"\x00", 9))
        + _chunk(b"IEND", b"")
    )
    (BASE / "oversized.png").write_bytes(oversized)

    # Truncated PNG: a valid palette header cut off mid-stream.
    stub = _png(2, 2, 3, 8, [bytes([0, 0]), bytes([0, 0])], [[200, 100, 50]])
    (BASE / "truncated.png").write_bytes(stub[:40])

    # Unsupported format: bytes that do not match any recognized magic.
    (BASE / "unsupported.bin").write_bytes(b"NOTANIMG" + b"\x00" * 20)

    # Odd-size RGB (37x29): non-integer letterbox scale regression probe.
    gray_row = bytes([128, 100, 60]) * 37
    (BASE / "odd-size.png").write_bytes(
        _png(37, 29, 2, 8, [gray_row] * 29)
    )

    # RGB 4x2 with an eXIf chunk carrying Orientation = 6 (90 CW); the decoded
    # buffer must be swapped to 2x4, mirroring the JPEG APP1 path.
    rgb_row = bytes([200, 100, 50]) * 4
    ihdr = struct.pack(">IIBBBBB", 4, 2, 8, 2, 0, 0, 0)
    exif_chunk = _chunk(b"eXIf", _tiff_orientation(6))
    exif_png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + exif_chunk
        + _chunk(b"IDAT", zlib.compress(b"\x00" + rgb_row + b"\x00" + rgb_row, 9))
        + _chunk(b"IEND", b"")
    )
    (BASE / "exif-orientation.png").write_bytes(exif_png)

    # Over the pixel budget (70MP > 64MP) but both dimensions stay under 16384,
    # so the pixel-count ceiling rejects before rows are decoded; IDAT is a stub.
    ihdr = struct.pack(">IIBBBBB", 10000, 7000, 1, 3, 0, 0, 0)
    big_pixels = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"PLTE", bytes([200, 100, 50]))
        + _chunk(b"IDAT", zlib.compress(b"\x00", 9))
        + _chunk(b"IEND", b"")
    )
    (BASE / "oversized-pixels.png").write_bytes(big_pixels)


def _ramp(w, h):
    a = [[[0, 0, 0] for _ in range(w)] for _ in range(h)]
    for y in range(h):
        for x in range(w):
            a[y][x] = [
                (x * 255) // max(1, w - 1),
                (y * 255) // max(1, h - 1),
                ((x + y) * 255) // max(1, w + h - 2),
            ]
    return a


def _blocks(w, h):
    a = [[[0, 0, 0] for _ in range(w)] for _ in range(h)]
    for y in range(h):
        for x in range(w):
            if y < h // 2 and x < w // 2:
                a[y][x] = [200, 30, 30]
            elif y < h // 2:
                a[y][x] = [30, 200, 30]
            elif x < w // 2:
                a[y][x] = [30, 30, 200]
            else:
                a[y][x] = [220, 220, 220]
    return a


def _checker(w, h):
    a = [[[0, 0, 0] for _ in range(w)] for _ in range(h)]
    for y in range(h):
        for x in range(w):
            v = 255 if ((x // 2 + y // 2) % 2) else 0
            a[y][x] = [v, v, v]
    return a


def _noise(w, h, seed):
    state = seed & 0x7FFFFFFF
    a = [[[0, 0, 0] for _ in range(w)] for _ in range(h)]
    for y in range(h):
        for x in range(w):
            px = []
            for _ in range(3):
                state = (state * 1103515245 + 12345) & 0x7FFFFFFF
                px.append((state >> 16) & 0xFF)
            a[y][x] = px
    return a


def _rgb_rows(arr):
    return [bytes(v for px in row for v in px) for row in arr]


def write_resize_sources():
    # Bit-exact resize regression sources; the matching OpenCV reference
    # bytes are regenerated by gen_resize_refs.py (needs opencv-python).
    cases = [
        ("resize-ramp.png", _ramp(5, 5)),
        ("resize-blocks.png", _blocks(6, 4)),
        ("resize-ramp2.png", _ramp(7, 5)),
        ("resize-noise.png", _noise(6, 6, 1)),
        ("resize-checker.png", _checker(8, 8)),
        ("resize-row.png", _noise(16, 1, 7)),
        ("resize-col.png", _noise(1, 16, 11)),
        ("resize-up.png", _noise(4, 4, 13)),
        ("resize-half.png", _noise(4, 4, 17)),
    ]
    for name, arr in cases:
        h, w = len(arr), len(arr[0])
        (BASE / name).write_bytes(
            _png(w, h, 2, 8, _rgb_rows(arr))
        )


def write_webps() -> None:
    # Lossless WebP round-trips exact RGB/RGBA, so the decode pixels match the
    # source PNG values.  cwebp is a maintainer-only tool; the committed .webp
    # binaries are what the PHPT reads in CI.
    palette = _png(2, 2, 3, 8, [bytes([0, 0]), bytes([0, 0])], [[200, 100, 50]])
    rgba_rows = [
        bytes([255, 0, 0, 128, 0, 0, 0, 0]),
        bytes([0, 0, 0, 0, 0, 0, 255, 255]),
    ]
    rgba = _png(2, 2, 6, 8, rgba_rows)
    for name, png in [("palette.webp", palette), ("rgba.webp", rgba)]:
        tmp = BASE / (name + ".png.tmp")
        tmp.write_bytes(png)
        subprocess.run(
            ["cwebp", "-lossless", "-quiet", str(tmp), "-o", str(BASE / name)],
            check=True,
        )
        tmp.unlink()


def write_gifs() -> None:
    # GIF carries binary transparency (one transparent colormap index), not a
    # per-pixel alpha.  Encode through a temp PNG so the source pixels are exact.
    palette = _png(2, 2, 3, 8, [bytes([0, 0]), bytes([0, 0])], [[200, 100, 50]])
    rgba_rows = [
        bytes([255, 0, 0, 0, 255, 0, 0, 255]),
        bytes([255, 0, 0, 255, 0, 0, 255, 255]),
    ]
    rgba = _png(2, 2, 6, 8, rgba_rows)
    for name, png in [("palette.gif", palette), ("rgba.gif", rgba)]:
        tmp = BASE / (name + ".png.tmp")
        tmp.write_bytes(png)
        subprocess.run(["magick", str(tmp), str(BASE / name)], check=True)
        tmp.unlink()


def write_avifs() -> None:
    # Lossless AVIF round-trips exact RGB/RGBA; avifenc is a maintainer-only
    # tool, the committed .avif binaries are what the PHPT reads in CI.
    palette_rows = [bytes([200, 100, 50]) * 2] * 2
    palette = _png(2, 2, 2, 8, palette_rows)
    rgba_rows = [
        bytes([0, 0, 0, 0, 255, 0, 0, 255]),
        bytes([0, 0, 0, 0, 0, 0, 255, 255]),
    ]
    rgba = _png(2, 2, 6, 8, rgba_rows)
    for name, png in [("palette.avif", palette), ("rgba.avif", rgba)]:
        tmp = BASE / (name + ".png.tmp")
        tmp.write_bytes(png)
        subprocess.run(
            ["avifenc", "-l", str(tmp), str(BASE / name)], check=True
        )
        tmp.unlink()


def write_animated() -> None:
    # Two-frame solid-color animation: frame 0 red, frame 1 green.  magick
    # builds the GIF; img2webp builds the animated WebP.  Both are
    # maintainer-only tools; the committed binaries are what the PHPT reads.
    f1 = BASE / "anim-f1.png.tmp"
    f2 = BASE / "anim-f2.png.tmp"
    f1.write_bytes(_png(4, 4, 2, 8, [bytes([200, 30, 30]) * 4] * 4))
    f2.write_bytes(_png(4, 4, 2, 8, [bytes([30, 200, 30]) * 4] * 4))
    subprocess.run(
        ["magick", "-delay", "100", "-loop", "0", str(f1), str(f2),
         str(BASE / "anim.gif")],
        check=True,
    )
    subprocess.run(
        ["img2webp", "-lossless", "-d", "100", str(f1), str(f2),
         "-o", str(BASE / "anim.webp")],
        check=True,
    )
    f1.unlink()
    f2.unlink()


def main() -> None:
    write_jpegs()
    write_exif_jpeg()
    write_interlace_png()
    write_pngs()
    write_resize_sources()
    write_webps()
    write_gifs()
    write_avifs()
    write_animated()


if __name__ == "__main__":
    main()
