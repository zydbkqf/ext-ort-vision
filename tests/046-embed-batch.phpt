--TEST--
Embedder::embedImages: dynamic-batch ordering, chunking and determinism against the ReID fixture
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!file_exists(__DIR__ . '/fixtures/embed_model.onnx')) die('skip embed model fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\Embedder;

function batchCosine(array $a, array $b): float
{
    $dot = 0.0;
    $na = 0.0;
    $nb = 0.0;
    foreach ($a as $i => $v) {
        $w = $b[$i];
        $dot += $v * $w;
        $na += $v * $v;
        $nb += $w * $w;
    }
    return $na > 0.0 && $nb > 0.0 ? $dot / sqrt($na * $nb) : 0.0;
}

$session = new Session(__DIR__ . '/fixtures/embed_model.onnx');
$image = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/rgb.jpg'));
$options = [
    'width' => 128,
    'height' => 256,
    'scale' => 1.0 / 255.0,
    'mean' => [0.485, 0.456, 0.406],
    'std' => [0.229, 0.224, 0.225],
    'pooling' => 'none',
    'normalize' => true,
    'layout' => 'nchw',
];

$empty = Embedder::embedImages($session, [], $options);
echo 'empty-count=', count($empty), "\n";

$two = Embedder::embedImages($session, [$image, $image], $options);
echo 'batch-count=', count($two), "\n";
echo 'dim0=', $two[0]['dimensions'], "\n";
echo 'dim1=', $two[1]['dimensions'], "\n";

$finite = true;
foreach ($two as $row) {
    foreach ($row['data'] as $v) {
        if (!is_finite($v)) { $finite = false; }
    }
}
echo 'finite=', $finite ? 'yes' : 'no', "\n";
echo 'pair-cosine=', round(batchCosine($two[0]['data'], $two[1]['data']), 6), "\n";

$single = Embedder::embed($session, $image, $options);
echo 'batch-vs-single=', round(batchCosine($two[0]['data'], $single['data']), 6), "\n";

$chunks = Embedder::embedImages($session, [$image, $image, $image, $image, $image],
                                $options + ['maxBatchSize' => 2]);
echo 'chunked-count=', count($chunks), "\n";
?>
--EXPECT--
empty-count=0
batch-count=2
dim0=768
dim1=768
finite=yes
pair-cosine=1
batch-vs-single=1
chunked-count=5
