--TEST--
Interlaced (Adam7) PNG is rejected explicitly instead of decoded wrong
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
if (!function_exists('imagecreatetruecolor') || !function_exists('imagepng')) {
    die('skip GD imagepng unavailable');
}
?>
--FILE--
<?php
use OnnxRuntime\Vision\Image;

$im = imagecreatetruecolor(4, 4);
imageinterlace($im, true);
ob_start();
imagepng($im);
$bin = ob_get_clean();

try {
    Image::fromBytes($bin);
    echo 'accepted=yes';
} catch (Throwable $e) {
    echo 'rejected=' . $e->getMessage();
}
?>
--EXPECT--
rejected=interlaced PNG is not supported by v1
