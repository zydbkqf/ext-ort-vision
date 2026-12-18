--TEST--
Detector::resizeRgb rejects out-of-range target dimensions before int32 truncation
--SKIPIF--
<?php if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded'); ?>
--FILE--
<?php
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\Detector;
use OnnxRuntime\Vision\DecodeException;

$dir = __DIR__ . '/fixtures';
$img = Image::fromBytes(file_get_contents($dir . '/resize-ramp.png'));

function attempt($img, $w, $h): void {
    try {
        Detector::resizeRgb($img, $w, $h);
        echo "ok\n";
    } catch (DecodeException $e) {
        echo "err:{$e->getMessage()}\n";
    }
}

attempt($img, 0, 4);
attempt($img, 4, 0);
attempt($img, -1, 4);
attempt($img, 4294967297, 4);
attempt($img, 3, 4);
?>
--EXPECT--
err:resize: target dimension must be in [1, 4096]
err:resize: target dimension must be in [1, 4096]
err:resize: target dimension must be in [1, 4096]
err:resize: target dimension must be in [1, 4096]
ok
