--TEST--
PNG decode: palette and grayscale images expand to RGB
--SKIPIF--
<?php if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded'); ?>
--FILE--
<?php
use OnnxRuntime\Vision\Image;

function pixel(Image $img, int $x, int $y): array {
    $rgb = $img->toRgb();
    $o = ($y * $img->width() + $x) * 3;
    return [ord($rgb[$o]), ord($rgb[$o + 1]), ord($rgb[$o + 2])];
}

$palette = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/palette.png'));
echo 'palette=', $palette->width(), 'x', $palette->height(),
     ' px=', json_encode(pixel($palette, 0, 0)), "\n";

$gray = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/gray.png'));
$g = pixel($gray, 0, 0);
echo 'gray=', $gray->width(), 'x', $gray->height(),
     ' equal=', ($g[0] === $g[1] && $g[1] === $g[2]),
     ' value=', $g[0], "\n";
?>
--EXPECT--
palette=2x2 px=[200,100,50]
gray=2x2 equal=1 value=18
