--TEST--
decodeHead accepts a candidate-first transposed raw head [1, anchors, 4+classes]
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
?>
--FILE--
<?php
use OnnxRuntime\Vision\Detector;

$anchors = 3;
$classes = 80;
$channels = 4 + $classes;
$head = array_fill(0, $anchors * $channels, 0.0);
// candidate-first: head[anchor * channels + channel]
$set = function ($channel, $anchor, $value) use (&$head, $channels) {
    $head[$anchor * $channels + $channel] = $value;
};

// anchor 0: kept, class 5, probability 0.99, box cx100 cy120 w40 h60
$set(0, 0, 100); $set(1, 0, 120); $set(2, 0, 40); $set(3, 0, 60); $set(9, 0, 0.99);
// anchor 1: same class, fully overlapping, lower score -> NMS suppressed
$set(0, 1, 100); $set(1, 1, 120); $set(2, 1, 40); $set(3, 1, 60); $set(9, 1, 0.70);
// anchor 2: below confidence threshold -> dropped
$set(0, 2, 300); $set(1, 2, 300); $set(2, 2, 20); $set(3, 2, 20); $set(9, 2, 0.10);

$bytes = pack('f*', ...$head);
$res = Detector::decodeHead($bytes, [1, $anchors, $channels], [
    'conf' => 0.25, 'iou' => 0.45, 'classes' => $classes,
    'imageW' => 640, 'imageH' => 640, 'scale' => 1.0, 'padX' => 0, 'padY' => 0,
]);

$detections = $res->detections();
echo 'count=', count($detections), "\n";
$first = $detections[0];
echo 'class=', $first->classId(), "\n";
echo 'score=', number_format($first->score(), 6), "\n";
echo 'box=', json_encode([
    round($first->x1()), round($first->y1()), round($first->x2()), round($first->y2()),
]), "\n";
?>
--EXPECT--
count=1
class=5
score=0.990000
box=[80,90,120,150]
