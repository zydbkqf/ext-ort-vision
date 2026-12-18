--TEST--
GIF decode: a sub-rectangle first frame is composited onto the logical canvas at its Left/Top offset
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

// 60x40 logical canvas; the single 30x20 frame sits at (15,10).  Pixels outside
// the frame keep the background color; the frame is not cropped to its own size.
$gif = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/palette-offset.gif'));
echo 'gif=', $gif->width(), 'x', $gif->height(), "\n";
echo 'outside-tl=', json_encode(pixel($gif, 0, 0)), "\n";
echo 'outside-br=', json_encode(pixel($gif, 55, 35)), "\n";
echo 'inside=', json_encode(pixel($gif, 30, 20)), "\n";
?>
--EXPECT--
gif=60x40
outside-tl=[0,0,0]
outside-br=[0,0,0]
inside=[255,0,0]
