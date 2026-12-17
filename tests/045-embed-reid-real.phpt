--TEST--
Embedder: real person ReID vector model through the core ABI (local fixture, SKIP if absent)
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

/* YoutuReID: 128x256 RGB, /255 with ImageNet mean/std, flat 768-d embedding,
 * L2-normalized.  Preprocess mirrors the zoo youtureid.py pipeline. */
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

$first = Embedder::embed($session, $image, $options);
$second = Embedder::embed($session, $image, $options);

echo 'dim=', $first['dimensions'], "\n";
echo 'count=', count($first['data']), "\n";
$finite = true;
foreach ($first['data'] as $v) {
    if (!is_finite($v)) { $finite = false; }
}
echo 'finite=', $finite ? 'yes' : 'no', "\n";
$norm = sqrt(array_sum(array_map(fn($v) => $v * $v, $first['data'])));
echo 'norm=', round($norm, 6), "\n";

$dot = 0.0;
$na = 0.0;
$nb = 0.0;
foreach ($first['data'] as $i => $v) {
    $w = $second['data'][$i];
    $dot += $v * $w;
    $na += $v * $v;
    $nb += $w * $w;
}
$cosine = $na > 0.0 && $nb > 0.0 ? $dot / sqrt($na * $nb) : 0.0;
echo 'repeat-cosine=', round($cosine, 6), "\n";
?>
--EXPECT--
dim=768
count=768
finite=yes
norm=1
repeat-cosine=1
