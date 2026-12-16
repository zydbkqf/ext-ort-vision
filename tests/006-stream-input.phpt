--TEST--
Image::fromStream decodes file and in-memory streams through the staging buffer
--SKIPIF--
<?php if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded'); ?>
--FILE--
<?php
use OnnxRuntime\Vision\Image;

$dir = __DIR__ . '/fixtures';

$f = fopen($dir . '/rgb.jpg', 'rb');
$rgb = Image::fromStream($f);
fclose($f);
echo 'file=', $rgb->width(), 'x', $rgb->height(),
     ' ch=', $rgb->channels(), ' bytes=', strlen($rgb->toRgb()), "\n";

$mem = fopen('php://memory', 'r+b');
fwrite($mem, file_get_contents($dir . '/rgba.png'));
rewind($mem);
$rgba = Image::fromStream($mem);
fclose($mem);
$o = 0;
$px = [ord($rgba->toRgb()[$o]), ord($rgba->toRgb()[$o + 1]), ord($rgba->toRgb()[$o + 2])];
echo 'mem=', $rgba->width(), 'x', $rgba->height(), ' semi=', json_encode($px), "\n";

try {
    Image::fromStream(42);
    echo 'bad=ok';
} catch (Throwable $e) {
    echo 'bad=err';
}
?>
--EXPECT--
file=2x2 ch=3 bytes=12
mem=2x2 semi=[128,0,0]
bad=err
