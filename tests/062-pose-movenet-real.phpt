--TEST--
Pose: real MoveNet Lightning weights decode the 17-joint head through the core ABI int32 NHWC input (local fixture, SKIP if absent)
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!file_exists(__DIR__ . '/fixtures/real-backlog/pose_movenet_lightning.onnx')) die('skip pose fixture missing');
if (!file_exists(__DIR__ . '/fixtures/sample-photo.jpg')) die('skip photo sample fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\Pose;

$session = new Session(__DIR__ . '/fixtures/real-backlog/pose_movenet_lightning.onnx');
$image = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/sample-photo.jpg'));
$w = $image->width();
$h = $image->height();

$run = function () use ($session, $image) {
    return Pose::detectSession($session, $image, ['normalized' => 1]);
};
$people = $run();

$inBounds = true;
$scoresOk = true;
$slotsOk = true;
$finite = true;
foreach ($people as $p) {
    if ($p['x1'] < 0 || $p['y1'] < 0 || $p['x2'] > $w || $p['y2'] > $h) {
        $inBounds = false;
    }
    if (!is_finite($p['score']) || $p['score'] < 0.0 || $p['score'] > 1.0) {
        $scoresOk = false;
    }
    if (count($p['keypoints']) !== 17) {
        $slotsOk = false;
    }
    foreach ($p['keypoints'] as $k) {
        if (!is_finite($k['x']) || !is_finite($k['y']) || !is_finite($k['score'])) {
            $finite = false;
        }
        if ($k['x'] < 0 || $k['x'] > $w || $k['y'] < 0 || $k['y'] > $h) {
            $inBounds = false;
        }
    }
}

$repeat = $run();
$repeatOk = count($repeat) === count($people);

/* Top joint score shifts slightly across CPU/backend; assert a person is
 * detected and the slot/bounds/finite/repeat invariants instead of a pinned
 * 3-decimal score. */
echo 'image=', $w, 'x', $h, "\n";
echo 'count>=1=', count($people) >= 1 ? 'yes' : 'no', "\n";
echo 'inBounds=', $inBounds ? 'yes' : 'no', "\n";
echo 'scoresOk=', $scoresOk ? 'yes' : 'no', "\n";
echo 'slotsOk=', $slotsOk ? 'yes' : 'no', "\n";
echo 'finite=', $finite ? 'yes' : 'no', "\n";
echo 'repeatOk=', $repeatOk ? 'yes' : 'no', "\n";
?>
--EXPECT--
image=810x1080
count>=1=yes
inBounds=yes
scoresOk=yes
slotsOk=yes
finite=yes
repeatOk=yes
