--TEST--
Face recognize: same-person vs different-person cosine against the SFace threshold (local samples, SKIP if absent)
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!file_exists(__DIR__ . '/fixtures/face_rec.onnx')) die('skip face model fixture missing');
if (!file_exists(__DIR__ . '/fixtures/face_amy1.png')) die('skip face sample fixture missing');
if (!file_exists(__DIR__ . '/fixtures/face_amy2.png')) die('skip face sample fixture missing');
if (!file_exists(__DIR__ . '/fixtures/face_bern1.png')) die('skip face sample fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\Face;

/* SFace demo cosine threshold (OpenCV Zoo).  amy1/amy2 are two views of one
 * identity; bern1 is a different person.  Raw 0..255 input per the OpenCV
 * FaceRecognizerSF preprocess. */
const SFACE_COSINE_THRESHOLD = 0.363;

function thresholdCosine(array $a, array $b): float
{
    $dot = 0.0;
    $na = 0.0;
    $nb = 0.0;
    foreach ($a as $i => $v) {
        $w = $b[$i];
        $dot += $v * $w;
        $na += $v * $v;
        $nb += $w * $w;
    }
    return $na > 0.0 && $nb > 0.0 ? $dot / sqrt($na * $nb) : 0.0;
}

function recognizeFace(Session $session, string $path): array
{
    $image = Image::fromBytes(file_get_contents($path));
    $region = [['box' => ['x' => 0, 'y' => 0, 'width' => 150, 'height' => 150]]];
    return Face::recognize($session, $image, $region, ['scale' => 1.0])[0]['data'];
}

$session = new Session(__DIR__ . '/fixtures/face_rec.onnx');
$dir = __DIR__ . '/fixtures/';
$amy1 = recognizeFace($session, $dir . 'face_amy1.png');
$amy2 = recognizeFace($session, $dir . 'face_amy2.png');
$bern1 = recognizeFace($session, $dir . 'face_bern1.png');

$same = thresholdCosine($amy1, $amy2);
$diff = thresholdCosine($amy1, $bern1);

/* Exact cosine shifts slightly across CPU/backend, so assert the threshold
 * decision rather than a pinned 3-decimal score. */
echo 'same-match=', $same >= SFACE_COSINE_THRESHOLD ? 'yes' : 'no', "\n";
echo 'diff-match=', $diff < SFACE_COSINE_THRESHOLD ? 'yes' : 'no', "\n";
?>
--EXPECT--
same-match=yes
diff-match=yes
