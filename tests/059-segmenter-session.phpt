--TEST--
Segmenter: segmentSession runner decodes predictions and prototypes through the real core ABI session
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!file_exists(__DIR__ . '/fixtures/segmenter_contract.onnx')) die('skip contract model missing');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\Segmenter;

$session = new Session(__DIR__ . '/fixtures/segmenter_contract.onnx');
$image = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/rgb.jpg'));

$segs = Segmenter::segmentSession($session, $image, []);
echo 'count=', count($segs), "\n";
$s = $segs[0];
echo 'class=', $s['classId'], ' score=', number_format($s['score'], 6), "\n";
$w = $image->width();
$h = $image->height();
$inBounds = $s['x1'] >= 0 && $s['y1'] >= 0 && $s['x2'] <= $w && $s['y2'] <= $h;
echo 'inBounds=', $inBounds ? 'yes' : 'no', "\n";
echo 'maskBytes=', strlen($s['mask']), ' expected=', $s['width'] * $s['height'], "\n";
?>
--EXPECT--
count=1
class=0 score=0.900000
inBounds=yes
maskBytes=1 expected=1
