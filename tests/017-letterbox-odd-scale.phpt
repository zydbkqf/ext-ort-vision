--TEST--
Letterbox non-integer scale on an odd-size source: geometry matches the formula
--SKIPIF--
<?php if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded'); ?>
--FILE--
<?php
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\Detector;

$img = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/odd-size.png'));

$cases = [
    ['modelW' => 640, 'modelH' => 640],
    ['modelW' => 320, 'modelH' => 240],
];

foreach ($cases as $opts) {
    $g = Detector::letterboxInfo($img, $opts);
    $srcW = $g['srcW'];
    $srcH = $g['srcH'];

    // Independent recompute of the geometry contract.
    $scale = min($opts['modelW'] / $srcW, $opts['modelH'] / $srcH);
    $rw = max(1, min($opts['modelW'], (int)round($srcW * $scale)));
    $rh = max(1, min($opts['modelH'], (int)round($srcH * $scale)));
    $padX = intdiv($opts['modelW'] - $rw, 2);
    $padY = intdiv($opts['modelH'] - $rh, 2);

    assert($g['padX'] === $padX && $g['padY'] === $padY);
    assert(abs($g['scale'] - $scale) < 1e-6);

    echo json_encode($g), "\n";
}
?>
--EXPECT--
{"srcW":37,"srcH":29,"modelW":640,"modelH":640,"scale":17.29729652404785,"padX":0,"padY":69,"resizedW":640,"resizedH":502,"scaleX":17.29729652404785,"scaleY":17.310344696044922}
{"srcW":37,"srcH":29,"modelW":320,"modelH":240,"scale":8.275861740112305,"padX":7,"padY":0,"resizedW":306,"resizedH":240,"scaleX":8.270270347595215,"scaleY":8.275861740112305}
