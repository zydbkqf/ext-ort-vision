--TEST--
Pose: detectSession runner decodes the MoveNet joint head through the real core ABI session
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!file_exists(__DIR__ . '/fixtures/pose_contract.onnx')) die('skip contract model missing');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\Pose;

$session = new Session(__DIR__ . '/fixtures/pose_contract.onnx');
$image = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/rgb.jpg'));

$people = Pose::detectSession($session, $image, []);
echo 'count=', count($people), "\n";
$p = $people[0];
echo 'score=', number_format($p['score'], 6), "\n";
echo 'keypoints=', count($p['keypoints']), ' first=', $p['keypoints'][0]['name'], "\n";
$finite = true;
foreach ($p['keypoints'] as $k) {
    if (!is_finite($k['x']) || !is_finite($k['y']) || !is_finite($k['score'])) { $finite = false; }
}
echo 'finite=', $finite ? 'yes' : 'no', "\n";
?>
--EXPECT--
count=1
score=0.900000
keypoints=17 first=nose
finite=yes
