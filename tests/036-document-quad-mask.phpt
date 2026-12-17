--TEST--
Document: direct corner regressor and mask boundary quad, mapped through identity letterbox
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
?>
--FILE--
<?php
use OnnxRuntime\Vision\Document;

// Direct corner regressor: TL, TR, BR, BL normalized over a 128 model.
$quad = pack('f*', 0.1, 0.1, 0.9, 0.1, 0.9, 0.9, 0.1, 0.9);
$row = Document::detectQuad($quad, [8], [
    'modelW' => 128, 'modelH' => 128,
    'imageW' => 128, 'imageH' => 128, 'scale' => 1.0,
]);
echo 'quadCount=', count($row), "\n";
$first = $row[0];
echo 'tl=', round($first['quad'][0]['x'], 1), ',', round($first['quad'][0]['y'], 1), "\n";
echo 'br=', round($first['quad'][2]['x'], 1), ',', round($first['quad'][2]['y'], 1), "\n";
echo 'bounds=', round($first['x1'], 1), ',', round($first['y1'], 1), ',',
     round($first['x2'], 1), ',', round($first['y2'], 1), "\n";

// Mask: a 10x10 foreground block rows/cols 2..7.
$map = array_fill(0, 10 * 10, 0.0);
for ($y = 2; $y <= 7; ++$y) {
    for ($x = 2; $x <= 7; ++$x) {
        $map[$y * 10 + $x] = 1.0;
    }
}
$mask = Document::detectMask(pack('f*', ...$map), [1, 1, 10, 10], [
    'threshold' => 0.5, 'minSize' => 4, 'region' => 'all',
    'imageW' => 10, 'imageH' => 10, 'scale' => 1.0,
]);
echo 'maskCount=', count($mask), "\n";
$m = $mask[0];
echo 'maskBounds=', round($m['x1'], 1), ',', round($m['y1'], 1), ',',
     round($m['x2'], 1), ',', round($m['y2'], 1), "\n";

// A non-8 regressor head is rejected.
try {
    Document::detectQuad(pack('f*', 1.0, 2.0), [2]);
    echo 'shape=ok';
} catch (Throwable $e) {
    echo 'shape=err';
}
?>
--EXPECT--
quadCount=1
tl=12.8,12.8
br=115.2,115.2
bounds=12.8,12.8,115.2,115.2
maskCount=1
maskBounds=2.5,2.5,7.5,7.5
shape=err
