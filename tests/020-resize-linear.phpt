--TEST--
INTER_LINEAR resize matches the committed OpenCV reference pixels
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
?>
--FILE--
<?php
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\Detector;

$cases = [
    ['src' => 'resize-ramp.png',   'ref' => 'resize-ramp.ref.3x4.bin', 'w' => 3, 'h' => 4],
    ['src' => 'resize-blocks.png', 'ref' => 'resize-blocks.ref.5x5.bin', 'w' => 5, 'h' => 5],
    ['src' => 'resize-ramp2.png',  'ref' => 'resize-ramp2.ref.4x6.bin', 'w' => 4, 'h' => 6],
];

$dir = __DIR__ . '/fixtures';
foreach ($cases as $c) {
    $img = Image::fromBytes(file_get_contents($dir . '/' . $c['src']));
    $out = Detector::resizeRgb($img, (int)$c['w'], (int)$c['h']);
    $ref = file_get_contents($dir . '/' . $c['ref']);

    if (strlen($out) !== strlen($ref)) {
        echo $c['src'], ' length=', strlen($out), ' expected=', strlen($ref), "\n";
        continue;
    }
    $bad = 0;
    for ($i = 0; $i < strlen($out); $i++) {
        if ($out[$i] !== $ref[$i]) {
            $bad++;
        }
    }
    echo $c['src'], ' bad=', $bad, "\n";
}
?>
--EXPECT--
resize-ramp.png bad=0
resize-blocks.png bad=0
resize-ramp2.png bad=0
