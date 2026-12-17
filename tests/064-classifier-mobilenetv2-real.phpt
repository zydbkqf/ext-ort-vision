--TEST--
Classifier: real MobileNetV2 1.0 224 ImageNet weights decode top-K logits through the core ABI (local fixture, SKIP if absent)
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!file_exists(__DIR__ . '/fixtures/real-backlog/mobilenetv2.onnx')) die('skip classifier fixture missing');
if (!file_exists(__DIR__ . '/fixtures/real-backlog/mobilenetv2_config.json')) die('skip classifier label config missing');
if (!file_exists(__DIR__ . '/fixtures/sample-photo.jpg')) die('skip photo sample fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\Classifier;

$session = new Session(__DIR__ . '/fixtures/real-backlog/mobilenetv2.onnx');
$cfg = json_decode(file_get_contents(__DIR__ . '/fixtures/real-backlog/mobilenetv2_config.json'), true);
$labels = $cfg['id2label'];
ksort($labels, SORT_NUMERIC);
$labels = array_values($labels);

$run = function () use ($session, $labels) {
    $image = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/sample-photo.jpg'));
    return Classifier::predict($session, $image, $labels, [
        'width' => 224, 'height' => 224, 'softmax' => true, 'topK' => 3,
        'mean' => [0.5, 0.5, 0.5], 'std' => [0.5, 0.5, 0.5], 'scale' => 1 / 255,
    ]);
};

$rows = $run();
$repeat = $run();

$finite = true;
$scoresOk = true;
foreach ($rows as $r) {
    if (!is_finite($r['score']) || !is_finite($r['index'])) $finite = false;
    if ($r['score'] < 0.0 || $r['score'] > 1.0) $scoresOk = false;
}

$top = $rows[0];
echo 'labels=', count($labels), "\n";
echo 'count=', count($rows), "\n";
echo 'top=', $top['index'], ',', number_format($top['score'], 4, '.', ''), ',', $top['label'], "\n";
echo 'finite=', $finite ? 'yes' : 'no', "\n";
echo 'scoresOk=', $scoresOk ? 'yes' : 'no', "\n";
echo 'repeatOk=', count($repeat) === count($rows) && $repeat[0]['index'] === $top['index'] ? 'yes' : 'no', "\n";
?>
--EXPECT--
labels=1001
count=3
top=735,0.4399,police van, police wagon, paddy wagon, patrol wagon, wagon, black Maria
finite=yes
scoresOk=yes
repeatOk=yes
