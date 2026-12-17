--TEST--
OCR Paddle DB head: component + convex hull + minimum rect, maps quad back to source
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
?>
--FILE--
<?php
use OnnxRuntime\Vision\Ocr;

$H = 8;
$W = 8;
$flat = [];
for ($y = 0; $y < $H; $y++) {
    for ($x = 0; $x < $W; $x++) {
        $flat[] = ($y >= 2 && $y <= 5 && $x >= 2 && $x <= 5) ? 0.9 : 0.0;
    }
}
$bytes = pack('f*', ...$flat);
$geo = ['imageW' => $W, 'imageH' => $H, 'scale' => 1.0];

$dense = Ocr::decodeDbHead($bytes, [1, 1, $H, $W], $geo);
$r = $dense[0];
echo 'dense=', count($dense),
    ' box=[', round($r['x1'], 2), ',', round($r['y1'], 2), ',',
    round($r['x2'], 2), ',', round($r['y2'], 2), '] ',
    'score=', number_format($r['score'], 6), "\n";

// Rank-3 head [1, H, W] drops the channel axis and detects the same.
$rank3 = Ocr::decodeDbHead($bytes, [1, $H, $W], $geo);
echo 'rank3=', count($rank3), ' score=', number_format($rank3[0]['score'], 6), "\n";

// A map below threshold yields no region.
$empty = Ocr::decodeDbHead(pack('f*', ...array_fill(0, $H * $W, 0.1)),
                           [1, 1, $H, $W], $geo);
echo 'empty=', count($empty), "\n";

// Byte/shape mismatch is rejected.
try {
    Ocr::decodeDbHead(substr($bytes, 0, 4), [1, 1, $H, $W], $geo);
    echo 'mismatch=ok';
} catch (Throwable $e) {
    echo 'mismatch=err', "\n";
}

// A non-finite probability is rejected.
$nan = $flat;
$nan[0] = NAN;
try {
    Ocr::decodeDbHead(pack('f*', ...$nan), [1, 1, $H, $W], $geo);
    echo 'nan=ok';
} catch (Throwable $e) {
    echo 'nan=err';
}
?>
--EXPECT--
dense=1 box=[1.38,1.38,6.63,6.63] score=0.900000
rank3=1 score=0.900000
empty=0
mismatch=err
nan=err
