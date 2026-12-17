--TEST--
decodeHead end-to-end NMS-free head [1, N, 6] keeps rows as final detections
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
?>
--FILE--
<?php
use OnnxRuntime\Vision\Detector;

// rows: x0, y0, x1, y1, score, classId
$rows = [
    [80, 90, 120, 150, 0.99, 5],   // kept
    [82, 92, 118, 148, 0.70, 5],   // high IoU overlap: not suppressed again
    [20, 20, 60, 60, 0.10, 2],     // below confidence: dropped
    [10, 10, 50, 50, 0.80, -1],    // negative class: dropped
    [12, 12, 52, 52, 0.85, 2.5],   // non-integer class: dropped
];
$flat = [];
foreach ($rows as $row) {
    foreach ($row as $v) {
        $flat[] = $v;
    }
}
$bytes = pack('f*', ...$flat);

$res = Detector::decodeHead($bytes, [1, count($rows), 6], [
    'endToEnd' => true,
    'conf' => 0.25, 'classes' => 80,
    'imageW' => 640, 'imageH' => 640, 'scale' => 1.0, 'padX' => 0, 'padY' => 0,
]);

$detections = $res->detections();
echo 'count=', count($detections), "\n";
foreach ($detections as $d) {
    echo 'class=', $d->classId(), ' score=', number_format($d->score(), 6), ' box=',
        json_encode([round($d->x1()), round($d->y1()), round($d->x2()), round($d->y2())]), "\n";
}
?>
--EXPECT--
count=2
class=5 score=0.990000 box=[80,90,120,150]
class=5 score=0.700000 box=[82,92,118,148]
