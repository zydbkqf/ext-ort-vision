--TEST--
Face: detectFaces real BlazeFace weights return boxes and six keypoints (local fixture, SKIP if absent)
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!file_exists(__DIR__ . '/fixtures/face_detect.onnx')) die('skip face detector fixture missing');
if (!file_exists(__DIR__ . '/fixtures/face_amy1.png')) die('skip face sample fixture missing');
if (!file_exists(__DIR__ . '/fixtures/face_amy2.png')) die('skip face sample fixture missing');
if (!file_exists(__DIR__ . '/fixtures/face_bern1.png')) die('skip face sample fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\Face;

const EXPECTED_KEYPOINTS = [
    'left_eye', 'right_eye', 'nose', 'mouth', 'left_ear', 'right_ear',
];

$session = new Session(__DIR__ . '/fixtures/face_detect.onnx');
$dir = __DIR__ . '/fixtures/';

foreach (['face_amy1.png', 'face_amy2.png', 'face_bern1.png'] as $file) {
    $image = Image::fromBytes(file_get_contents($dir . $file));
    $faces = Face::detectFaces($session, $image, []);
    if (!$faces) {
        throw new Exception("$file: expected at least one face");
    }

    $top = $faces[0];
    $w = $image->width();
    $h = $image->height();
    $box = [$top['x1'], $top['y1'], $top['x2'], $top['y2']];
    foreach ($box as $v) {
        if (!is_finite($v)) throw new Exception("$file: non-finite box");
    }
    if ($top['x1'] < 0 || $top['y1'] < 0 || $top['x2'] > $w || $top['y2'] > $h) {
        throw new Exception("$file: box out of bounds");
    }

    $names = array_column($top['keypoints'], 'name');
    if ($names !== EXPECTED_KEYPOINTS) {
        throw new Exception("$file: keypoint slot order mismatch");
    }
    foreach ($top['keypoints'] as $kp) {
        if (!is_finite($kp['x']) || !is_finite($kp['y'])) {
            throw new Exception("$file: non-finite keypoint");
        }
        if ($kp['x'] < 0 || $kp['x'] > $w || $kp['y'] < 0 || $kp['y'] > $h) {
            throw new Exception("$file: keypoint out of bounds");
        }
    }

    echo $file, ' faces=', count($faces), ' score=', number_format($top['score'], 3, '.', ''),
        ' keypoints=', count($top['keypoints']), "\n";
}
?>
--EXPECT--
face_amy1.png faces=1 score=0.747 keypoints=6
face_amy2.png faces=1 score=0.808 keypoints=6
face_bern1.png faces=1 score=0.883 keypoints=6
