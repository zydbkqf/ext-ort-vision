--TEST--
OCR recognize: validates charset, options and region geometry before the session run
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
if (!file_exists(__DIR__ . '/fixtures/rgb.jpg')) die('skip fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\Ocr;

$image = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/rgb.jpg'));

// Charset entries must be strings.
try {
    Ocr::recognize(0, $image, ['a', 2], [], []);
    echo 'charset=ok';
} catch (Throwable $e) {
    echo 'charset=err', "\n";
}

// Dynamic-width cap must be at least 320.
try {
    Ocr::recognize(0, $image, ['a'], [], ['maxWidth' => 100]);
    echo 'maxw=ok';
} catch (Throwable $e) {
    echo 'maxw=err', "\n";
}

// A region needs a quad or axis-aligned bounds.
try {
    Ocr::recognize(0, $image, ['a'], [['x1' => 0]], []);
    echo 'region=ok';
} catch (Throwable $e) {
    echo 'region=err', "\n";
}

// A quad must carry four points.
try {
    Ocr::recognize(0, $image, ['a'], [[
        'quad' => [['x' => 0, 'y' => 0], ['x' => 1, 'y' => 0],
                   ['x' => 1, 'y' => 1]],
    ]], []);
    echo 'quad=ok';
} catch (Throwable $e) {
    echo 'quad=err';
}
?>
--EXPECT--
charset=err
maxw=err
region=err
quad=err
