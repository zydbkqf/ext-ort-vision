--TEST--
JPEG EXIF orientation 6 (90 CW) is applied at decode time
--SKIPIF--
<?php if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded'); ?>
--FILE--
<?php
use OnnxRuntime\Vision\Image;

$img = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/exif-orientation.jpg'));
echo 'size=', $img->width(), 'x', $img->height(),
     ' ch=', $img->channels(), "\n";
?>
--EXPECT--
size=2x4 ch=3
