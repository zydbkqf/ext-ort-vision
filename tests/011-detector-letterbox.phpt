--TEST--
Detector letterbox geometry preserves aspect ratio and centers padding
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
?>
--FILE--
<?php
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\Detector;

$img = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/rgb.jpg'));

$square = Detector::letterboxInfo($img, ['modelW' => 640, 'modelH' => 640]);
echo json_encode($square), "\n";

$wide = Detector::letterboxInfo($img, ['modelW' => 320, 'modelH' => 240]);
echo json_encode($wide), "\n";
?>
--EXPECT--
{"srcW":2,"srcH":2,"modelW":640,"modelH":640,"scale":320,"padX":0,"padY":0,"resizedW":640,"resizedH":640,"scaleX":320,"scaleY":320}
{"srcW":2,"srcH":2,"modelW":320,"modelH":240,"scale":120,"padX":40,"padY":0,"resizedW":240,"resizedH":240,"scaleX":120,"scaleY":120}
