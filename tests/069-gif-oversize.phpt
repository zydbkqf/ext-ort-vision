--TEST--
GIF decode: an oversized logical canvas is rejected by the budget gate before pixel decoding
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
    Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/oversized.gif'));
    echo 'oversized=ok', "\n";
} catch (DecodeException $e) {
    echo 'oversized=err:', $e->getMessage(), "\n";
}
?>
--EXPECT--
oversized=err:GIF: image dimension exceeds 16384 pixels
