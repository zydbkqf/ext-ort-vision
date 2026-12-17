--TEST--
WebP decode: lossless palette WebP expands to RGB
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
use OnnxRuntime\Vision\Image;
if (!Image::webpAvailable()) die('skip WebP decoder not built');
?>
--FILE--
<?php
use OnnxRuntime\Vision\Image;

function pixel(Image $img, int $x, int $y): array {
    $rgb = $img->toRgb();
    $o = ($y * $img->width() + $x) * 3;
    return [ord($rgb[$o]), ord($rgb[$o + 1]), ord($rgb[$o + 2])];
}

$webp = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/palette.webp'));
echo 'webp=', $webp->width(), 'x', $webp->height(),
     ' px=', json_encode(pixel($webp, 0, 0)), "\n";
?>
--EXPECT--
webp=2x2 px=[200,100,50]
