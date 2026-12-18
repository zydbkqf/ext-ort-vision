--TEST--
Document: detectMaskSession honours a scale-only normalize option (no mean/std)
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!file_exists(__DIR__ . '/fixtures/document_mask_contract.onnx')) die('skip contract model missing');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\Document;

$session = new Session(__DIR__ . '/fixtures/document_mask_contract.onnx');
$image = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/rgb.jpg'));

// Only scale is supplied; mean/std stay empty. The normalize branch must still
// apply the caller's scale instead of falling back to the fixed /255 letterbox.
$rows = Document::detectMaskSession($session, $image, ['scale' => 1.0, 'minSize' => 4, 'threshold' => 0.5]);
echo 'count=', count($rows), "\n";
$r = $rows[0];
echo 'bounds=', round($r['x1'], 3), ',', round($r['y1'], 3), ',',
     round($r['x2'], 3), ',', round($r['y2'], 3), "\n";
$w = $image->width();
$h = $image->height();
$inBounds = $r['x1'] >= 0 && $r['y1'] >= 0 && $r['x2'] <= $w && $r['y2'] <= $h;
echo 'inBounds=', $inBounds ? 'yes' : 'no', "\n";
?>
--EXPECT--
count=1
bounds=0.039,0.039,0.117,0.117
inBounds=yes
