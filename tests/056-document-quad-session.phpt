--TEST--
Document: detectQuadSession runner decodes the corner regressor through the real core ABI session
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!file_exists(__DIR__ . '/fixtures/document_quad_contract.onnx')) die('skip contract model missing');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\Document;

$session = new Session(__DIR__ . '/fixtures/document_quad_contract.onnx');
$image = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/rgb.jpg'));

$rows = Document::detectQuadSession($session, $image, []);
echo 'count=', count($rows), "\n";
$r = $rows[0];
echo 'bounds=', round($r['x1'], 1), ',', round($r['y1'], 1), ',',
     round($r['x2'], 1), ',', round($r['y2'], 1), "\n";
$w = $image->width();
$h = $image->height();
$inBounds = $r['x1'] >= 0 && $r['y1'] >= 0 && $r['x2'] <= $w && $r['y2'] <= $h;
echo 'inBounds=', $inBounds ? 'yes' : 'no', "\n";
?>
--EXPECT--
count=1
bounds=0.2,0.2,1.8,1.8
inBounds=yes
