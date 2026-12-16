--TEST--
16-bit gray PNG reduces to 8-bit via high-byte truncation (v1 >>8)
--SKIPIF--
<?php if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded'); ?>
--FILE--
<?php
use OnnxRuntime\Vision\Image;

$img = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/gray16-ramp.png'));
$rgb = $img->toRgb();
$values = [];
$gray = true;
for ($i = 0; $i < $img->width(); $i++) {
    $o = $i * 3;
    $r = ord($rgb[$o]);
    $g = ord($rgb[$o + 1]);
    $b = ord($rgb[$o + 2]);
    $gray = $gray && $r === $g && $g === $b;
    $values[] = $r;
}
echo $img->width(), 'x', $img->height(), "\n";
echo 'gray=', (int) $gray, "\n";
echo 'values=', implode(',', $values), "\n";
?>
--EXPECT--
14x1
gray=1
values=0,0,0,1,1,1,2,64,128,191,254,255,255,255
