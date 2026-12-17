--TEST--
Segmenter: real YOLOv8n-seg weights decode predictions + prototypes through the core ABI (local fixture, SKIP if absent)
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!file_exists(__DIR__ . '/fixtures/real-backlog/seg_yolov8n-seg.onnx')) die('skip seg fixture missing');
if (!file_exists(__DIR__ . '/fixtures/sample-photo.jpg')) die('skip photo sample fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\Segmenter;

$session = new Session(__DIR__ . '/fixtures/real-backlog/seg_yolov8n-seg.onnx');
$image = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/sample-photo.jpg'));
$w = $image->width();
$h = $image->height();

$run = function () use ($session, $image) {
    return Segmenter::segmentSession($session, $image, [
        'scoreThreshold' => 0.25, 'iouThreshold' => 0.7,
    ]);
};
$segs = $run();

$inBounds = true;
$scoresOk = true;
$maskOk = true;
foreach ($segs as $s) {
    if ($s['x1'] < 0 || $s['y1'] < 0 || $s['x2'] > $w || $s['y2'] > $h) {
        $inBounds = false;
    }
    if (!is_finite($s['score']) || $s['score'] < 0.0 || $s['score'] > 1.0) {
        $scoresOk = false;
    }
    if (strlen($s['mask']) !== $s['width'] * $s['height']) {
        $maskOk = false;
    }
    for ($i = 0; $i < strlen($s['mask']); ++$i) {
        $v = ord($s['mask'][$i]);
        if ($v !== 0 && $v !== 255) { $maskOk = false; }
    }
}

$repeat = $run();
$repeatOk = count($repeat) === count($segs);

$top = $segs[0];
echo 'image=', $w, 'x', $h, "\n";
echo 'count=', count($segs), "\n";
echo 'top cls=', $top['classId'], ' score=', number_format($top['score'], 3, '.', ''), "\n";
echo 'inBounds=', $inBounds ? 'yes' : 'no', "\n";
echo 'scoresOk=', $scoresOk ? 'yes' : 'no', "\n";
echo 'maskOk=', $maskOk ? 'yes' : 'no', "\n";
echo 'repeatOk=', $repeatOk ? 'yes' : 'no', "\n";
?>
--EXPECT--
image=810x1080
count=6
top cls=5 score=0.861
inBounds=yes
scoresOk=yes
maskOk=yes
repeatOk=yes
