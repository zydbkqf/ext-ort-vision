--TEST--
GIF decode: a non-black GCE transparent index is read from the transparent-color field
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

// The GCE transparent index is palette entry 2 (green), not black.  Reading the
// delay-time high byte instead would leave that pixel green.
$gif = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/transparent.gif'));
echo 'gif=', $gif->width(), 'x', $gif->height(), "\n";
echo 'bg-black=', json_encode(pixel($gif, 0, 0)), "\n";
echo 'red=', json_encode(pixel($gif, 1, 0)), "\n";
echo 'transparent=', json_encode(pixel($gif, 0, 1)), "\n";
echo 'red2=', json_encode(pixel($gif, 1, 1)), "\n";

// A comment extension between the GCE and the image must not clear the GCE
// transparency state.
$kept = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/transparent-kept.gif'));
echo 'kept-transparent=', json_encode(pixel($kept, 0, 1)), "\n";
echo 'kept-red=', json_encode(pixel($kept, 1, 1)), "\n";
?>
--EXPECT--
gif=2x2
bg-black=[0,0,0]
red=[255,0,0]
transparent=[0,0,0]
red2=[255,0,0]
kept-transparent=[0,0,0]
kept-red=[255,0,0]
