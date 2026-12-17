--TEST--
AVIF decode: lossless AVIF expands to RGB
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
use OnnxRuntime\Vision\Image;
if (!Image::avifAvailable()) die('skip AVIF decoder not built');
?>
--FILE--
<?php
use OnnxRuntime\Vision\Image;

function pixel(Image $img, int $x, int $y): array {
    $rgb = $img->toRgb();
    $o = ($y * $img->width() + $x) * 3;
    return [ord($rgb[$o]), ord($rgb[$o + 1]), ord($rgb[$o + 2])];
}

$avif = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/palette.avif'));
echo 'avif=', $avif->width(), 'x', $avif->height(),
     ' px=', json_encode(pixel($avif, 0, 0)), "\n";
?>
--EXPECT--
avif=2x2 px=[200,100,50]
