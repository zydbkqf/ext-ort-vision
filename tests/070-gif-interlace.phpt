--TEST--
GIF decode: an interlaced first frame is mapped back to its true row order
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
use OnnxRuntime\Vision\Image;
if (!Image::gifAvailable()) die('skip GIF decoder not built');
?>
--FILE--
<?php
use OnnxRuntime\Vision\Image;

function pixel(Image $img, int $x, int $y): array {
    $rgb = $img->toRgb();
    $o = ($y * $img->width() + $x) * 3;
    return [ord($rgb[$o]), ord($rgb[$o + 1]), ord($rgb[$o + 2])];
}

// 2x8 interlaced band: each real row carries its own palette index, stored in
// the four-pass Adam7 order.  A row-order mismatch would scramble the bands.
$gif = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/interlace-band.gif'));
echo 'gif=', $gif->width(), 'x', $gif->height(), "\n";
foreach (range(0, 7) as $y) {
    echo "row{$y}=", json_encode(pixel($gif, 0, $y)), "\n";
}
?>
--EXPECT--
gif=2x8
row0=[0,0,0]
row1=[255,0,0]
row2=[0,255,0]
row3=[0,0,255]
row4=[255,255,0]
row5=[0,255,255]
row6=[255,0,255]
row7=[255,255,255]
