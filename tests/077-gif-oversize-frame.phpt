--TEST--
GIF decode: a small canvas with an oversized first frame descriptor is rejected by the per-frame gate
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
use OnnxRuntime\Vision\Image;
if (!Image::gifAvailable()) die('skip GIF decoder not built');
?>
--FILE--
<?php
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\DecodeException;

try {
    Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/oversized-frame.gif'));
    echo 'frame=ok', "\n";
} catch (DecodeException $e) {
    echo 'frame=err:', $e->getMessage(), "\n";
}
?>
--EXPECT--
frame=err:GIF frame: image dimension exceeds 16384 pixels
