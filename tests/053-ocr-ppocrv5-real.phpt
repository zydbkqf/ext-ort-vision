--TEST--
OCR: real PP-OCRv5 det -> warp -> CTC recognize through the core ABI (local fixtures, SKIP if absent)
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
$dir = __DIR__ . '/fixtures/ocr-v5/';
if (!file_exists($dir . 'det.onnx')) die('skip v5 det fixture missing');
if (!file_exists($dir . 'rec.onnx')) die('skip v5 rec fixture missing');
if (!file_exists($dir . 'cls.onnx')) die('skip v5 cls fixture missing');
if (!file_exists($dir . 'dict.txt')) die('skip v5 dict fixture missing');
if (!file_exists(__DIR__ . '/fixtures/ocr-sample.jpg')) die('skip OCR sample fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\Ocr;

/* PP-OCRv5: DB det at 960x960, CTC rec fixed 48 height with Paddle /255 and
 * 0.5 mean/std; the angle cls head is fixed 80x160.  Charset layout is
 * [blank, ...dict, " "]: classes = dict + 2. */
$dir = __DIR__ . '/fixtures/ocr-v5/';
$charset = file($dir . 'dict.txt', FILE_IGNORE_NEW_LINES | FILE_SKIP_EMPTY_LINES);

$det = new Session($dir . 'det.onnx');
$rec = new Session($dir . 'rec.onnx');
$cls = new Session($dir . 'cls.onnx');
$image = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/ocr-sample.jpg'));

$regions = Ocr::detectLines($det, $image, [
    'modelW' => 960, 'modelH' => 960, 'conf' => 0.3, 'unclipRatio' => 1.5,
]);

$options = [
    'height' => 48, 'blankIndex' => 0, 'softmax' => false, 'minScore' => 0.0,
    'classifierSession' => $cls,
    'classifierLabels' => ['0', '180'],
    'classifierWidth' => 160, 'classifierHeight' => 80,
    'classifierSoftmax' => true,
];

$run = function () use ($rec, $image, $charset, $regions, $options) {
    return Ocr::recognize($rec, $image, $charset, $regions, $options);
};
$lines = $run();

$inBounds = true;
$scoresOk = true;
$rotationsOk = true;
$texts = [];
foreach ($lines as $line) {
    $box = $line->box();
    if ($box->x1() < 0 || $box->y1() < 0 ||
        $box->x2() > $image->width() || $box->y2() > $image->height()) {
        $inBounds = false;
    }
    if (!is_finite($line->score()) || $line->score() < 0.0 || $line->score() > 1.0) {
        $scoresOk = false;
    }
    if ($line->rotation() !== 0 && $line->rotation() !== 180) {
        $rotationsOk = false;
    }
    $texts[] = $line->text();
}

$anchor = str_contains(implode('|', $texts), '强力去污符合国标');

$repeat = $run();
$repeatOk = count($repeat) === count($lines);
foreach ($repeat as $i => $line) {
    if ($line->text() !== $texts[$i]) {
        $repeatOk = false;
    }
}

echo 'charset=', count($charset), "\n";
echo 'image=', $image->width(), 'x', $image->height(), "\n";
echo 'regions=', count($regions), "\n";
echo 'lines=', count($lines), "\n";
echo 'in-bounds=', $inBounds ? 'yes' : 'no', "\n";
echo 'scores-ok=', $scoresOk ? 'yes' : 'no', "\n";
echo 'rotations-ok=', $rotationsOk ? 'yes' : 'no', "\n";
echo 'anchor=', $anchor ? 'yes' : 'no', "\n";
echo 'repeat=', $repeatOk ? 'yes' : 'no', "\n";
?>
--EXPECT--
charset=18383
image=323x430
regions=20
lines=16
in-bounds=yes
scores-ok=yes
rotations-ok=yes
anchor=yes
repeat=yes
