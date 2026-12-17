--TEST--
MoveNet: 17 COCO joints build a person box from visible joints; low visibility returns empty
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
?>
--FILE--
<?php
use OnnxRuntime\Vision\Pose;

$good = [];
for ($i = 0; $i < 17; ++$i) {
    $good[] = 0.5; // y
    $good[] = 0.5; // x
    $good[] = 0.9; // score
}
$people = Pose::detect(pack('f*', ...$good), [1, 17, 3], [
    'modelW' => 192, 'modelH' => 192,
    'imageW' => 192, 'imageH' => 192, 'scale' => 1.0,
]);
echo 'count=', count($people), "\n";
$p = $people[0];
echo 'score=', number_format($p['score'], 6), "\n";
echo 'box=', round($p['x1']), ',', round($p['y1']), ',', round($p['x2']), ',', round($p['y2']), "\n";
echo 'keypoints=', count($p['keypoints']), ' first=', $p['keypoints'][0]['name'], "\n";

$weak = [];
for ($i = 0; $i < 17; ++$i) {
    $weak[] = 0.5;
    $weak[] = 0.5;
    $weak[] = 0.05;
}
$empty = Pose::detect(pack('f*', ...$weak), [1, 17, 3]);
echo 'weakCount=', count($empty), "\n";
?>
--EXPECT--
count=1
score=0.900000
box=95,95,97,97
keypoints=17 first=nose
weakCount=0
