--TEST--
WebP alpha is flattened onto black with the shared compositing rule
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

$img = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/rgba.webp'));
echo 'semi=', json_encode(pixel($img, 0, 0)), "\n";
echo 'opaque=', json_encode(pixel($img, 1, 1)), "\n";
echo 'transparent=', json_encode(pixel($img, 1, 0)), "\n";
?>
--EXPECT--
semi=[128,0,0]
opaque=[0,0,255]
transparent=[0,0,0]
