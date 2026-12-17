--TEST--
Embed/recognize: run the ReduceMean contract graph through the real core ABI session
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!file_exists(__DIR__ . '/fixtures/embed_mean.onnx')) die('skip contract model missing');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\Embedder;
use OnnxRuntime\Vision\Face;

$session = new Session(__DIR__ . '/fixtures/embed_mean.onnx');
$image = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/rgb.jpg'));

$vec = Embedder::embed($session, $image, [
    'width' => 112,
    'height' => 112,
    'pooling' => 'mean',
    'layout' => 'nchw',
]);
echo 'embed-dim=', $vec['dimensions'], "\n";
echo 'embed-count=', count($vec['data']), "\n";
$finite = true;
foreach ($vec['data'] as $v) {
    if (!is_finite($v)) { $finite = false; }
}
echo 'embed-finite=', $finite ? 'yes' : 'no', "\n";
$norm = sqrt(array_sum(array_map(fn($v) => $v * $v, $vec['data'])));
echo 'embed-norm=', round($norm, 6), "\n";

$rows = Face::recognize($session, $image, [[
    'box' => ['x' => 0, 'y' => 0, 'width' => 2, 'height' => 2],
]], ['width' => 112, 'height' => 112]);
echo 'face-count=', count($rows), "\n";
$row = $rows[0];
echo 'face-dim=', $row['dimensions'], "\n";
echo 'face-count-data=', count($row['data']), "\n";
echo 'face-has-box=', isset($row['box']) ? 'yes' : 'no', "\n";
?>
--EXPECT--
embed-dim=3
embed-count=3
embed-finite=yes
embed-norm=1
face-count=1
face-dim=3
face-count-data=3
face-has-box=yes
