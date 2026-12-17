--TEST--
Face: real BlazeFace detect -> recognize with detector 5-point alignment separates same/different person (local fixtures, SKIP if absent)
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!file_exists(__DIR__ . '/fixtures/face_detect.onnx')) die('skip face detector fixture missing');
if (!file_exists(__DIR__ . '/fixtures/face_rec.onnx')) die('skip face recognizer fixture missing');
if (!file_exists(__DIR__ . '/fixtures/face_amy1.png')) die('skip face sample fixture missing');
if (!file_exists(__DIR__ . '/fixtures/face_amy2.png')) die('skip face sample fixture missing');
if (!file_exists(__DIR__ . '/fixtures/face_bern1.png')) die('skip face sample fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\Face;

/* SFace demo cosine threshold (OpenCV Zoo).  The BlazeFace detector supplies
 * the six keypoints; four carry the geometry and the mouth centre is split
 * along the eye axis to derive the ArcFace five-point alignment. */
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

$detector = new Session(__DIR__ . '/fixtures/face_detect.onnx');
$recognizer = new Session(__DIR__ . '/fixtures/face_rec.onnx');
$dir = __DIR__ . '/fixtures/';

function detectRecognize(Session $detector, Session $recognizer, string $path): array
{
    $image = Image::fromBytes(file_get_contents($path));
    $faces = Face::detectFaces($detector, $image, []);
    if (!$faces) {
        throw new Exception('no face detected');
    }
    return Face::recognize($recognizer, $image, [$faces[0]], ['scale' => 1.0])[0]['data'];
}

$amy1 = detectRecognize($detector, $recognizer, $dir . 'face_amy1.png');
$amy2 = detectRecognize($detector, $recognizer, $dir . 'face_amy2.png');
$bern1 = detectRecognize($detector, $recognizer, $dir . 'face_bern1.png');

$same = thresholdCosine($amy1, $amy2);
$diff = thresholdCosine($amy1, $bern1);
$diff2 = thresholdCosine($amy2, $bern1);

echo 'same-cosine=', round($same, 3), "\n";
echo 'same-match=', $same >= SFACE_COSINE_THRESHOLD ? 'yes' : 'no', "\n";
echo 'diff-cosine=', round($diff, 3), "\n";
echo 'diff-match=', $diff < SFACE_COSINE_THRESHOLD ? 'yes' : 'no', "\n";
echo 'diff2-cosine=', round($diff2, 3), "\n";
echo 'diff2-match=', $diff2 < SFACE_COSINE_THRESHOLD ? 'yes' : 'no', "\n";
?>
--EXPECT--
same-cosine=0.614
same-match=yes
diff-cosine=0.287
diff-match=yes
diff2-cosine=0.236
diff2-match=yes
