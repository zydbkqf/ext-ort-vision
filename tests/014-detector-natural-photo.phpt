--TEST--
Detector runs on a local natural photo and returns in-bounds detections
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!file_exists(__DIR__ . '/fixtures/sample-photo.jpg')) die('skip local natural-photo sample not present');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\Detector;

$session = new Session(__DIR__ . '/fixtures/yolo11n.onnx');
$image = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/sample-photo.jpg'));
$result = Detector::detect($session, $image, ['conf' => 0.25, 'iou' => 0.45]);

$detections = $result->detections();
$sourceMatch = $result->imageWidth() === $image->width() &&
               $result->imageHeight() === $image->height();

$inBounds = true;
$scoresOk = true;
foreach ($detections as $d) {
    if ($d->x1() < 0 || $d->y1() < 0 ||
        $d->x2() > $image->width() || $d->y2() > $image->height()) {
        $inBounds = false;
    }
    if ($d->score() < 0.25 || $d->score() > 1.0) {
        $scoresOk = false;
    }
}

echo 'source-match=', $sourceMatch ? 'yes' : 'no', "\n";
echo 'model=', $result->modelWidth(), 'x', $result->modelHeight(), "\n";
echo 'in-bounds=', $inBounds ? 'yes' : 'no', "\n";
echo 'scores-ok=', $scoresOk ? 'yes' : 'no', "\n";
echo 'has-detection=', count($detections) > 0 ? 'yes' : 'no', "\n";

// Stability: running the same fixed image again must keep the same detection
// count, classes and near-identical geometry; guards against a silent parse
// offset between runs.
$signature = function (array $ds) {
    $rows = [];
    foreach ($ds as $d) {
        $rows[] = [
            $d->classId(),
            round($d->x1(), 3), round($d->y1(), 3),
            round($d->x2(), 3), round($d->y2(), 3),
            round($d->score(), 4),
        ];
    }
    usort($rows, fn($p, $q) => $p[0] <=> $q[0] ?: $p[1] <=> $q[1]);
    return $rows;
};

$repeat = Detector::detect($session, $image, ['conf' => 0.25, 'iou' => 0.45]);
$first = $signature($detections);
$second = $signature($repeat->detections());
$stable = count($first) === count($second);
if ($stable) {
    foreach ($first as $i => $row) {
        $other = $second[$i];
        if ($row[0] !== $other[0] ||
            abs($row[1] - $other[1]) > 1.0 || abs($row[2] - $other[2]) > 1.0 ||
            abs($row[3] - $other[3]) > 1.0 || abs($row[4] - $other[4]) > 1.0 ||
            abs($row[5] - $other[5]) > 0.001) {
            $stable = false;
        }
    }
}
echo 'stable=', $stable ? 'yes' : 'no', "\n";
?>
--EXPECT--
source-match=yes
model=640x640
in-bounds=yes
scores-ok=yes
has-detection=yes
stable=yes
