--TEST--
BlazeFace: one anchor fires a face with six landmarks, sub-threshold anchors dropped
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
?>
--FILE--
<?php
use OnnxRuntime\Vision\Face;

$anchors = 896;
$regStride = 16;
$reg = array_fill(0, $anchors * $regStride, 0.0);
$cls = array_fill(0, $anchors, 0.1);

// Anchor 0 (16x16 layer, first cell center 4,4): 40x40 box, landmarks at center.
$reg[0 * $regStride + 0] = 0.0;
$reg[0 * $regStride + 1] = 0.0;
$reg[0 * $regStride + 2] = 40.0;
$reg[0 * $regStride + 3] = 40.0;
$cls[0] = 0.9;

$faces = Face::detect(
    pack('f*', ...$reg), [1, $anchors, $regStride],
    pack('f*', ...$cls), [1, $anchors, 1],
    ['imageW' => 128, 'imageH' => 128, 'scale' => 1.0]
);
echo 'count=', count($faces), "\n";
$f = $faces[0];
echo 'box=', round($f['x1']), ',', round($f['y1']), ',', round($f['x2']), ',', round($f['y2']), "\n";
echo 'score=', number_format($f['score'], 6), "\n";
echo 'keypoints=', count($f['keypoints']), ' first=', $f['keypoints'][0]['name'], "\n";
?>
--EXPECT--
count=1
box=0,0,24,24
score=0.900000
keypoints=6 first=left_eye
