--TEST--
Classifier: predict session runner decodes the contract logits through the real core ABI session
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!file_exists(__DIR__ . '/fixtures/classifier_contract.onnx')) die('skip contract model missing');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\Classifier;

$session = new Session(__DIR__ . '/fixtures/classifier_contract.onnx');
$image = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/rgb.jpg'));

$rows = Classifier::predict($session, $image, ['apple', 'banana', 'cherry'],
    ['softmax' => false, 'topK' => 3]);

echo 'count=', count($rows), "\n";
$top = $rows[0];
echo 'top=', $top['index'], ',', number_format($top['score'], 6), ',', $top['label'], "\n";
$finite = true;
foreach ($rows as $r) {
    if (!is_finite($r['score'])) { $finite = false; }
}
echo 'finite=', $finite ? 'yes' : 'no', "\n";
?>
--EXPECT--
count=3
top=1,0.900000,banana
finite=yes
