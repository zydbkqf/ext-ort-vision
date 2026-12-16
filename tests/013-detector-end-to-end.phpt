--TEST--
Detector end to end: letterbox -> core ABI run -> decode against the real yolo11n.onnx
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!file_exists(__DIR__ . '/fixtures/yolo11n.onnx')) die('skip model fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\Detector;

$session = new Session(__DIR__ . '/fixtures/yolo11n.onnx');
$image = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/rgb.jpg'));
$result = Detector::detect($session, $image, ['conf' => 0.25, 'iou' => 0.45]);

echo 'image=', json_encode(['w' => $result->imageWidth(), 'h' => $result->imageHeight()]), "\n";
echo 'model=', json_encode(['w' => $result->modelWidth(), 'h' => $result->modelHeight()]), "\n";
echo 'detections-array=', is_array($result->detections()) ? 'yes' : 'no', "\n";
echo 'detections-count=', count($result->detections()), "\n";
?>
--EXPECT--
image={"w":2,"h":2}
model={"w":640,"h":640}
detections-array=yes
detections-count=0
