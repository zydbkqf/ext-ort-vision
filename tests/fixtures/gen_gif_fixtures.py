#!/usr/bin/env python3
"""Generate the deterministic GIF decode fixtures that ImageMagick cannot emit
correctly: a 4-pass interlaced band image, and a graphics-control-extension
frame whose transparent index is a non-black palette entry.

PHPT reads the committed binary fixtures and never invokes this script.
"""

from pathlib import Path
import math
import struct

BASE = Path(__file__).resolve().parent

PALETTE = [
    (0, 0, 0),        # 0 black
    (255, 0, 0),      # 1 red
    (0, 255, 0),      # 2 green
    (0, 0, 255),      # 3 blue
    (255, 255, 0),    # 4 yellow
    (0, 255, 255),    # 5 cyan
    (255, 0, 255),    # 6 magenta
    (255, 255, 255),  # 7 white
]

INTERLACED_OFFSET = (0, 4, 2, 1)
INTERLACED_JUMP = (8, 8, 4, 2)


def lzw_encode(pixels, min_code_size):
    clear = 1 << min_code_size
    eoi = clear + 1
    code_size = min_code_size + 1
    next_code = eoi + 1
    table = {bytes([i]): i for i in range(clear)}

    bit_buf = 0
    bit_cnt = 0
    out = bytearray()

    def emit(code):
        nonlocal bit_buf, bit_cnt
        bit_buf |= code << bit_cnt
        bit_cnt += code_size
        while bit_cnt >= 8:
            out.append(bit_buf & 0xFF)
            bit_buf >>= 8
            bit_cnt -= 8

    emit(clear)
    cur = bytes()
    for p in pixels:
        nxt = cur + bytes([p])
        if nxt in table:
            cur = nxt
        else:
            emit(table[cur])
            table[nxt] = next_code
            next_code += 1
            if next_code > (1 << code_size) and code_size < 12:
                code_size += 1
            cur = bytes([p])
    if cur:
        emit(table[cur])
    emit(eoi)
    if bit_cnt > 0:
        out.append(bit_buf & 0xFF)
    return bytes(out)


def gct_size(n_colors):
    bits = max(0, (n_colors - 1).bit_length() - 1)
    entries = 1 << (bits + 1)
    return entries, bits


def lzw_sub_blocks(data):
    blocks = bytearray()
    for i in range(0, len(data), 255):
        chunk = data[i:i + 255]
        blocks.append(len(chunk))
        blocks += chunk
    blocks.append(0)
    return bytes(blocks)


def encode_gif(width, height, pixels, palette, interlace=False,
               transparent_index=None, left=0, top=0, comment=None,
               frame_width=None, frame_height=None):
    n_colors = len(palette)
    gct_entries, gct_bits = gct_size(n_colors)
    min_code_size = max(2, math.ceil(math.log2(n_colors)))
    frame_width = frame_width if frame_width is not None else width
    frame_height = frame_height if frame_height is not None else height

    packed_lsd = 0x80 | gct_bits
    bg = 0

    out = bytearray(b"GIF89a")
    out += struct.pack("<HH", width, height)
    out += bytes([packed_lsd, bg, 0])
    for rgb in palette:
        out += bytes(rgb)
    for _ in range(gct_entries - n_colors):
        out += bytes([0, 0, 0])

    if transparent_index is not None:
        packed_gce = 0x01  # transparency flag set
        out += bytes([0x21, 0xF9, 0x04, packed_gce, 0x00, 0x00,
                      transparent_index, 0x00])

    if comment is not None:
        data = comment.encode('ascii')
        out += bytes([0x21, 0xFE, len(data)]) + data + bytes([0x00])

    packed_img = (0x40 if interlace else 0x00)
    out += bytes([0x2C])
    out += struct.pack("<HH", left, top)
    out += struct.pack("<HH", frame_width, frame_height)
    out += bytes([packed_img, min_code_size])
    out += lzw_sub_blocks(lzw_encode(pixels, min_code_size))
    out += bytes([0x3B])
    return bytes(out)


def interlaced_real_rows(height):
    rows = []
    for pass_i in range(4):
        r = INTERLACED_OFFSET[pass_i]
        while r < height:
            rows.append(r)
            r += INTERLACED_JUMP[pass_i]
    return rows


def write_interlace_band():
    width, height = 2, 8
    pixels = []
    for encoded in range(height):
        real = interlaced_real_rows(height)[encoded]
        pixels += [real, real]  # palette index == real row
    gif = encode_gif(width, height, pixels, PALETTE, interlace=True)
    (BASE / "interlace-band.gif").write_bytes(gif)


def write_transparent():
    # index 2 (green) is the transparent color; that pixel must flatten black.
    palette = [PALETTE[0], PALETTE[1], PALETTE[2]]
    pixels = [0, 1, 2, 1]
    gif = encode_gif(2, 2, pixels, palette, transparent_index=2)
    (BASE / "transparent.gif").write_bytes(gif)

    # A comment extension sits between the GCE and the image; it must not clear
    # the GCE transparency state.
    kept = encode_gif(2, 2, pixels, palette, transparent_index=2,
                      comment="probe")
    (BASE / "transparent-kept.gif").write_bytes(kept)


def write_oversize_frame():
    # Small logical canvas, but the first frame descriptor claims a width
    # beyond the dimension budget; the per-frame gate must reject it before
    # any row buffer is allocated.
    palette = [PALETTE[0], PALETTE[1]]
    pixels = [0, 0, 0, 0]
    gif = encode_gif(4, 4, pixels, palette, frame_width=20000, frame_height=1)
    (BASE / "oversized-frame.gif").write_bytes(gif)


if __name__ == "__main__":
    write_interlace_band()
    write_transparent()
    write_oversize_frame()
    print("wrote interlace-band.gif, transparent.gif, transparent-kept.gif, oversized-frame.gif")
