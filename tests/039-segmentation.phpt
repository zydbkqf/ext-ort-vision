--TEST--
YOLOv8-seg: one instance kept through class-aware NMS with a cropped uint8 prototype mask
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
?>
--FILE--
<?php
use OnnxRuntime\Vision\Segmenter;

$classes = 1;
$coeffs = 32;
$channels = 4 + $classes + $coeffs;
$anchors = 2;
$pred = array_fill(0, $channels * $anchors, 0.0);
$set = function ($channel, $anchor, $value) use (&$pred, $anchors) {
    $pred[$channel * $anchors + $anchor] = $value;
};

// Anchor 0: 100x100 box centered 320,320, class 0 score 0.9, unit coefficients.
$set(0, 0, 320.0); $set(1, 0, 320.0); $set(2, 0, 100.0); $set(3, 0, 100.0);
$set(4, 0, 0.9);
for ($c = 0; $c < $coeffs; ++$c) $set(5 + $c, 0, 1.0);
// Anchor 1: below score threshold.
$set(0, 1, 320.0); $set(1, 1, 320.0); $set(2, 1, 80.0); $set(3, 1, 80.0);
$set(4, 1, 0.05);

$proto = array_fill(0, $coeffs * 4 * 4, 0.0);

$segs = Segmenter::segment(
    pack('f*', ...$pred), [1, $channels, $anchors],
    pack('f*', ...$proto), [1, $coeffs, 4, 4],
    ['imageW' => 640, 'imageH' => 640, 'scale' => 1.0]
);
echo 'count=', count($segs), "\n";
$s = $segs[0];
echo 'class=', $s['classId'], ' score=', number_format($s['score'], 6), "\n";
echo 'box=', round($s['x1']), ',', round($s['y1']), ',', round($s['x2']), ',', round($s['y2']), "\n";
echo 'mask=', $s['width'], 'x', $s['height'], ' bytes=', strlen($s['mask']), "\n";
echo 'inside=', ord($s['mask'][0]), "\n";
?>
--EXPECT--
count=1
class=0 score=0.900000
box=270,270,370,370
mask=100x100 bytes=10000
inside=255
