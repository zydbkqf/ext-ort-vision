--TEST--
Face: detectFaces session runner decodes the two-head BlazeFace contract graph
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!file_exists(__DIR__ . '/fixtures/face_detect_contract.onnx')) die('skip contract model missing');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\Face;

$session = new Session(__DIR__ . '/fixtures/face_detect_contract.onnx');
$image = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/rgb.jpg'));

$faces = Face::detectFaces($session, $image, []);
echo 'count=', count($faces), "\n";
$f = $faces[0];
echo 'box=', round($f['x1'], 3), ',', round($f['y1'], 3), ',',
     round($f['x2'], 3), ',', round($f['y2'], 3), "\n";
echo 'score=', number_format($f['score'], 6), "\n";
echo 'keypoints=', count($f['keypoints']), "\n";
?>
--EXPECT--
count=1
box=0,0,0.375,0.375
score=0.900000
keypoints=6
