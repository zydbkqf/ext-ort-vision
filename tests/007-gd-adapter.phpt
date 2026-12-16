--TEST--
GD adapter reads truecolor, semi-transparent and palette pixels into owned RGB
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
use OnnxRuntime\Vision\Image;
if (!Image::gdAvailable()) die('skip GD adapter was not built');
if (!function_exists('imagecreatetruecolor')) die('skip GD functions unavailable');
?>
--FILE--
<?php
use OnnxRuntime\Vision\Image;

$tc = imagecreatetruecolor(2, 2);
imagesetpixel($tc, 0, 0, imagecolorallocate($tc, 255, 0, 0));
$a = Image::fromGd($tc);
$p = [ord($a->toRgb()[0]), ord($a->toRgb()[1]), ord($a->toRgb()[2])];
echo 'tc=', json_encode($p), ' dims=', $a->width(), 'x', $a->height(), "\n";

$tc2 = imagecreatetruecolor(2, 2);
imagesetpixel($tc2, 0, 0, imagecolorallocatealpha($tc2, 255, 0, 0, 63));
$b = Image::fromGd($tc2);
$p2 = [ord($b->toRgb()[0]), ord($b->toRgb()[1]), ord($b->toRgb()[2])];
echo 'semi=', json_encode($p2), "\n";

$pal = imagecreate(2, 2);
imagesetpixel($pal, 0, 0, imagecolorallocate($pal, 0, 128, 255));
$c = Image::fromGd($pal);
$p3 = [ord($c->toRgb()[0]), ord($c->toRgb()[1]), ord($c->toRgb()[2])];
echo 'palette=', json_encode($p3), "\n";

foreach ([42, new stdClass()] as $bad) {
    try {
        Image::fromGd($bad);
        echo 'bad=ok';
    } catch (Throwable $e) {
        echo 'bad=err';
    }
}
?>
--EXPECT--
tc=[255,0,0] dims=2x2
semi=[128,0,0]
palette=[0,128,255]
bad=errbad=err
