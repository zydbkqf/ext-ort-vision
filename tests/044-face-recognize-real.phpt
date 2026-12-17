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

/* OpenCV FaceRecognizerSF.alignCrop/feature feed the aligned RGB crop as raw
 * 0..255 floats (blobFromImage scalefactor=1, mean=0); do not apply the [-1,1]
 * face normalization here.  Cosine match threshold from the SFace demo is
 * 0.363; this PHPT only repeats the same frame, so the identity cosine must be
 * near one and comfortably above that threshold. */
const SFACE_COSINE_THRESHOLD = 0.363;

$session = new Session(__DIR__ . '/fixtures/face_rec.onnx');
$image = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/rgb.jpg'));
$region = [['box' => ['x' => 0, 'y' => 0, 'width' => 2, 'height' => 2]]];
$options = ['scale' => 1.0];

$first = Face::recognize($session, $image, $region, $options)[0];
$second = Face::recognize($session, $image, $region, $options)[0];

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
echo 'above-threshold=', $cosine >= SFACE_COSINE_THRESHOLD ? 'yes' : 'no', "\n";
?>
--EXPECT--
dim=128
count=128
finite=yes
norm=1
repeat-cosine=1
above-threshold=yes
