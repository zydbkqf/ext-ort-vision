--TEST--
Face recognize: real SFace recognizer through the core ABI (local fixture, SKIP if absent)
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!file_exists(__DIR__ . '/fixtures/face_rec.onnx')) die('skip face model fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\Face;

$session = new Session(__DIR__ . '/fixtures/face_rec.onnx');
$image = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/rgb.jpg'));
$region = [['box' => ['x' => 0, 'y' => 0, 'width' => 2, 'height' => 2]]];

$first = Face::recognize($session, $image, $region)[0];
$second = Face::recognize($session, $image, $region)[0];

echo 'dim=', $first['dimensions'], "\n";
echo 'count=', count($first['data']), "\n";
$finite = true;
foreach ($first['data'] as $v) {
    if (!is_finite($v)) { $finite = false; }
}
echo 'finite=', $finite ? 'yes' : 'no', "\n";
$norm = sqrt(array_sum(array_map(fn($v) => $v * $v, $first['data'])));
echo 'norm=', round($norm, 6), "\n";

$dot = 0.0;
$na = 0.0;
$nb = 0.0;
foreach ($first['data'] as $i => $v) {
    $w = $second['data'][$i];
    $dot += $v * $w;
    $na += $v * $v;
    $nb += $w * $w;
}
$cosine = $na > 0.0 && $nb > 0.0 ? $dot / sqrt($na * $nb) : 0.0;
echo 'repeat-cosine=', round($cosine, 6), "\n";
?>
--EXPECT--
dim=128
count=128
finite=yes
norm=1
repeat-cosine=1
