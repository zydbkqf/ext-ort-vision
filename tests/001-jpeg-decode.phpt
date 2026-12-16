--TEST--
JPEG decode: RGB and grayscale JPEGs expand to owned RGB buffers
--SKIPIF--
<?php if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded'); ?>
--FILE--
<?php
use OnnxRuntime\Vision\Image;

foreach (['rgb.jpg' => [2, 2], 'gray.jpg' => [2, 2]] as $file => [$w, $h]) {
    $img = Image::fromBytes(file_get_contents(__DIR__ . "/fixtures/$file"));
    echo $file, '=', $img->width(), 'x', $img->height(),
         ' ch=', $img->channels(), ' bytes=', strlen($img->toRgb()), "\n";
}
?>
--EXPECT--
rgb.jpg=2x2 ch=3 bytes=12
gray.jpg=2x2 ch=3 bytes=12
