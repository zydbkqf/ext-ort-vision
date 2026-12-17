--TEST--
Imagick adapter decodes an Imagick object through its encoded blob
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
use OnnxRuntime\Vision\Image;
if (!Image::imagickAvailable()) die('skip imagick extension not loaded');
if (!class_exists('Imagick')) die('skip Imagick class unavailable');
if (!file_exists(__DIR__ . '/fixtures/sample-photo.jpg')) die('skip fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Vision\Image;

$im = new Imagick(__DIR__ . '/fixtures/sample-photo.jpg');
$image = Image::fromImagick($im);
$match = ($image->width() === $im->getImageWidth() &&
          $image->height() === $im->getImageHeight());
echo 'dims=', $image->width(), 'x', $image->height(), ' match=',
    $match ? 'yes' : 'no', "\n";

try {
    Image::fromImagick(new stdClass());
    echo 'bad=ok';
} catch (Throwable $e) {
    echo 'bad=err';
}
?>
--EXPECT--
dims=810x1080 match=yes
bad=err
