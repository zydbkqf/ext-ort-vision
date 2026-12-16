--TEST--
INTER_LINEAR resize matches the committed OpenCV reference pixels
--SKIPIF--
<?php if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded'); ?>
--FILE--
<?php
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\Detector;

$cases = [
    ['src' => 'resize-ramp.png',    'ref' => 'resize-ramp.ref.3x4.bin',   'w' => 3, 'h' => 4],
    ['src' => 'resize-blocks.png',   'ref' => 'resize-blocks.ref.5x5.bin', 'w' => 5, 'h' => 5],
    ['src' => 'resize-ramp2.png',   'ref' => 'resize-ramp2.ref.4x6.bin',  'w' => 4, 'h' => 6],
    ['src' => 'resize-noise.png',   'ref' => 'resize-noise.ref.5x5.bin',  'w' => 5, 'h' => 5],
    ['src' => 'resize-checker.png',  'ref' => 'resize-checker.ref.5x5.bin','w' => 5, 'h' => 5],
    ['src' => 'resize-row.png',     'ref' => 'resize-row.ref.5x5.bin',    'w' => 5, 'h' => 5],
    ['src' => 'resize-col.png',      'ref' => 'resize-col.ref.5x5.bin',    'w' => 5, 'h' => 5],
    ['src' => 'resize-up.png',       'ref' => 'resize-up.ref.9x11.bin',    'w' => 9, 'h' => 11],
    ['src' => 'resize-half.png',     'ref' => 'resize-half.ref.7x9.bin',   'w' => 7, 'h' => 9],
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
    $maxAbs = 0;
    $first = -1;
    $firstGot = 0;
    $firstRef = 0;
    for ($i = 0; $i < strlen($out); $i++) {
        $got = ord($out[$i]);
        $want = ord($ref[$i]);
        $delta = abs($got - $want);
        if ($delta > 0) {
            $bad++;
            if ($delta > $maxAbs) {
                $maxAbs = $delta;
            }
            if ($first < 0) {
                $first = $i;
                $firstGot = $got;
                $firstRef = $want;
            }
        }
    }

    if ($bad === 0) {
        echo $c['src'], ' bad=0', "\n";
    } else {
        echo $c['src'], ' bad=', $bad, ' max=', $maxAbs, ' first=#', $first,
             ' got=', $firstGot, ' ref=', $firstRef, "\n";
    }
}
?>
--EXPECT--
resize-ramp.png bad=0
resize-blocks.png bad=0
resize-ramp2.png bad=0
resize-noise.png bad=0
resize-checker.png bad=0
resize-row.png bad=0
resize-col.png bad=0
resize-up.png bad=0
resize-half.png bad=0
