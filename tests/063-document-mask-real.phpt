--TEST--
Document: real DB MobileNetV3-Large mask decodes the largest region through the core ABI with DocTR letterbox + mean/std (local fixture, SKIP if absent)
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!file_exists(__DIR__ . '/fixtures/real-backlog/doc_mask_db_mobilenetv3.onnx')) die('skip mask fixture missing');
if (!file_exists(__DIR__ . '/fixtures/ocr-sample.jpg')) die('skip OCR sample fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\Document;

$session = new Session(__DIR__ . '/fixtures/real-backlog/doc_mask_db_mobilenetv3.onnx');

/* DocTR / OnnxTR DB preprocessing: preserve-aspect letterbox to 1024x1024,
 * zero pad, /255 then (x - mean) / std. */
$mean = [0.798, 0.785, 0.772];
$std = [0.2640, 0.2749, 0.2870];

$run = function () use ($session, $mean, $std) {
    $image = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/ocr-sample.jpg'));
    $rows = Document::detectMaskSession($session, $image, [
        'modelW' => 1024, 'modelH' => 1024, 'pad' => 0,
        'mean' => $mean, 'std' => $std, 'scale' => 1 / 255,
        'threshold' => 0.5, 'minSize' => 4, 'region' => 'largest',
    ]);
    return [$image, $rows];
};

list($image, $rows) = $run();
$w = $image->width();
$h = $image->height();

$inBounds = true;
$scoresOk = true;
$finite = true;
foreach ($rows as $r) {
    if ($r['x1'] < 0 || $r['y1'] < 0 || $r['x2'] > $w || $r['y2'] > $h) {
        $inBounds = false;
    }
    if (!is_finite($r['score']) || $r['score'] < 0.0 || $r['score'] > 1.0) {
        $scoresOk = false;
    }
    foreach ([$r['x1'], $r['y1'], $r['x2'], $r['y2']] as $v) {
        if (!is_finite($v)) $finite = false;
    }
}

list(, $repeat) = $run();
$repeatOk = count($repeat) === count($rows);

$top = $rows[0];
echo 'image=', $w, 'x', $h, "\n";
echo 'count=', count($rows), "\n";
echo 'box=', round($top['x1'], 1), ',', round($top['y1'], 1), ',',
     round($top['x2'], 1), ',', round($top['y2'], 1), "\n";
echo 'score=', number_format($top['score'], 3, '.', ''), "\n";
echo 'inBounds=', $inBounds ? 'yes' : 'no', "\n";
echo 'scoresOk=', $scoresOk ? 'yes' : 'no', "\n";
echo 'finite=', $finite ? 'yes' : 'no', "\n";
echo 'repeatOk=', $repeatOk ? 'yes' : 'no', "\n";
?>
--EXPECT--
image=323x430
count=1
box=99.3,28.8,261.8,72
score=1.000
inBounds=yes
scoresOk=yes
finite=yes
repeatOk=yes
