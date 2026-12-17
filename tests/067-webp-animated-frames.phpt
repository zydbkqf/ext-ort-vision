--TEST--
WebP animation: fromBytesFrames returns every composited frame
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

$anim = Image::fromBytesFrames(file_get_contents(__DIR__ . '/fixtures/anim.webp'));
echo 'anim frames=', count($anim), "\n";
foreach ($anim as $i => $im) {
    echo "  f$i ", json_encode(pixel($im, 0, 0)), "\n";
}

$static = Image::fromBytesFrames(file_get_contents(__DIR__ . '/fixtures/palette.webp'));
echo 'static frames=', count($static),
     ' px=', json_encode(pixel($static[0], 0, 0)), "\n";
?>
--EXPECT--
anim frames=2
  f0 [200,30,30]
  f1 [30,200,30]
static frames=1 px=[200,100,50]
