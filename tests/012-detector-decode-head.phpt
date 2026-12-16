--TEST--
Detector decodeHead drops low confidence, runs class-aware NMS and inverse letterbox map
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
$head = array_fill(0, $channels * $anchors, 0.0);
$set = function ($row, $anchor, $value) use (&$head, $anchors) {
    $head[$row * $anchors + $anchor] = $value;
};

// anchor 0: kept, class 5, probability 0.99, box cx100 cy120 w40 h60
$set(0, 0, 100); $set(1, 0, 120); $set(2, 0, 40); $set(3, 0, 60); $set(9, 0, 0.99);
// anchor 1: same class, fully overlapping, lower score -> NMS suppressed
$set(0, 1, 100); $set(1, 1, 120); $set(2, 1, 40); $set(3, 1, 60); $set(9, 1, 0.70);
// anchor 2: below confidence threshold -> dropped
$set(0, 2, 300); $set(1, 2, 300); $set(2, 2, 20); $set(3, 2, 20); $set(9, 2, 0.10);

$bytes = pack('f*', ...$head);

$identity = Detector::decodeHead($bytes, [1, $channels, $anchors], [
    'conf' => 0.25, 'iou' => 0.45, 'classes' => $classes,
    'imageW' => 640, 'imageH' => 640, 'scale' => 1.0, 'padX' => 0, 'padY' => 0,
]);
$identityDetections = $identity->detections();
echo 'identity-count=', count($identityDetections), "\n";
$first = $identityDetections[0];
echo 'identity-class=', $first->classId(), "\n";
echo 'identity-score=', number_format($first->score(), 6), "\n";
echo 'identity-box=', json_encode([
    round($first->x1()), round($first->y1()), round($first->x2()), round($first->y2()),
]), "\n";

$mapped = Detector::decodeHead($bytes, [1, $channels, $anchors], [
    'conf' => 0.25, 'iou' => 0.45, 'classes' => $classes,
    'imageW' => 400, 'imageH' => 400, 'scale' => 0.5, 'padX' => 20, 'padY' => 10,
]);
$mappedFirst = $mapped->detections()[0];
echo 'map-box=', json_encode([
    round($mappedFirst->x1()), round($mappedFirst->y1()),
    round($mappedFirst->x2()), round($mappedFirst->y2()),
]), "\n";
?>
--EXPECT--
identity-count=1
identity-class=5
identity-score=0.990000
identity-box=[80,90,120,150]
map-box=[120,160,200,280]
