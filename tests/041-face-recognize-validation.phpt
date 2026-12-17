--TEST--
Face recognize: validates face regions, landmarks and embedding options before the session run
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
if (!file_exists(__DIR__ . '/fixtures/rgb.jpg')) die('skip fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\Face;

$image = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/rgb.jpg'));

// A face needs five landmarks or a box.
try {
    Face::recognize(0, $image, [[]], []);
    echo 'region=ok';
} catch (Throwable $e) {
    echo 'region=err', "\n";
}

// A box must carry either x0/y0/x1/y1 or x/y/width/height.
try {
    Face::recognize(0, $image, [['box' => ['x' => 0, 'y' => 0]]], []);
    echo 'box=ok';
} catch (Throwable $e) {
    echo 'box=err', "\n";
}

// Landmarks must carry exactly five points.
try {
    Face::recognize(0, $image, [[
        'landmarks' => [['x' => 0, 'y' => 0], ['x' => 1, 'y' => 1]],
    ]], []);
    echo 'landmarks=ok';
} catch (Throwable $e) {
    echo 'landmarks=err', "\n";
}

// An unsupported pooling mode is rejected before any inference.
try {
    Face::recognize(0, $image, [], ['pooling' => 'spatial']);
    echo 'pooling=ok';
} catch (Throwable $e) {
    echo 'pooling=err', "\n";
}

// A negative declared dimension is rejected.
try {
    Face::recognize(0, $image, [], ['dimensions' => -1]);
    echo 'dimensions=ok';
} catch (Throwable $e) {
    echo 'dimensions=err';
}
?>
--EXPECT--
region=err
box=err
landmarks=err
pooling=err
dimensions=err
