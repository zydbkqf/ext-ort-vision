--TEST--
Embedder embed: validates normalize and embedding options before the session run
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
if (!file_exists(__DIR__ . '/fixtures/rgb.jpg')) die('skip fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\Embedder;

$image = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/rgb.jpg'));

// An unsupported pooling mode is rejected before any inference.
try {
    Embedder::embed(0, $image, ['pooling' => 'spatial']);
    echo 'pooling=ok';
} catch (Throwable $e) {
    echo 'pooling=err', "\n";
}

// A negative declared dimension is rejected.
try {
    Embedder::embed(0, $image, ['dimensions' => -1]);
    echo 'dimensions=ok';
} catch (Throwable $e) {
    echo 'dimensions=err', "\n";
}

// An unsupported layout is rejected.
try {
    Embedder::embed(0, $image, ['layout' => 'chw']);
    echo 'layout=ok';
} catch (Throwable $e) {
    echo 'layout=err', "\n";
}

// A non-positive model extent is rejected.
try {
    Embedder::embed(0, $image, ['width' => 0, 'height' => 224]);
    echo 'size=ok';
} catch (Throwable $e) {
    echo 'size=err', "\n";
}

// A zero standard deviation is rejected by the normalize validation.
try {
    Embedder::embed(0, $image, ['std' => [0, 0, 0]]);
    echo 'std=ok';
} catch (Throwable $e) {
    echo 'std=err';
}
?>
--EXPECT--
pooling=err
dimensions=err
layout=err
size=err
std=err
