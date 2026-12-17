--TEST--
GIF animation: fromBytesFrames returns every composited frame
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

$anim = Image::fromBytesFrames(file_get_contents(__DIR__ . '/fixtures/anim.gif'));
echo 'anim frames=', count($anim), "\n";
foreach ($anim as $i => $im) {
    echo "  f$i ", json_encode(pixel($im, 0, 0)), "\n";
}

$static = Image::fromBytesFrames(file_get_contents(__DIR__ . '/fixtures/palette.gif'));
echo 'static frames=', count($static),
     ' px=', json_encode(pixel($static[0], 0, 0)), "\n";
?>
--EXPECT--
anim frames=2
  f0 [200,30,30]
  f1 [30,200,30]
static frames=1 px=[200,100,50]
