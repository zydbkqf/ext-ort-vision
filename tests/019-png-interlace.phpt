--TEST--
Interlaced (Adam7) PNG is rejected explicitly instead of decoded wrong
--SKIPIF--
<?php if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded'); ?>
--FILE--
<?php
use OnnxRuntime\Vision\Image;

$bin = file_get_contents(__DIR__ . '/fixtures/interlaced.png');

try {
    Image::fromBytes($bin);
    echo 'accepted=yes';
} catch (Throwable $e) {
    echo 'rejected=' . $e->getMessage();
}
?>
--EXPECT--
rejected=interlaced PNG is not supported by v1
