--TEST--
Tracker: rejects non-Detection objects and validates constructor options; same-class association is the default
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
?>
--FILE--
<?php
use OnnxRuntime\Vision\Tracker;

// Constructor options are validated before the tracker is built.
foreach ([['iouThreshold' => 1.5], ['iouThreshold' => NAN], ['maxAge' => -1]] as $bad) {
    try {
        new Tracker($bad);
        echo 'construct=ok', "\n";
    } catch (Throwable $e) {
        echo 'construct=err', "\n";
    }
}

class OtherTrackerObject {}

$tracker = new Tracker();

// Foreign objects are rejected, never reinterpreted as Detection layouts.
try {
    $tracker->update([new stdClass()]);
    echo 'obj=ok', "\n";
} catch (Throwable $e) {
    echo 'obj=err', "\n";
}
try {
    $tracker->update([new OtherTrackerObject()]);
    echo 'other=ok', "\n";
} catch (Throwable $e) {
    echo 'other=err', "\n";
}

// Plain arrays remain accepted, but coordinates/score/classId are still
// finite and bounded: NaN/Inf coordinates, a degenerate box, an out-of-range
// score, or a classId beyond int32 are rejected.
foreach ([
    ['x1' => NAN, 'y1' => 10, 'x2' => 50, 'y2' => 50],
    ['x1' => 10, 'y1' => 10, 'x2' => 5, 'y2' => 50],
    ['x1' => 10, 'y1' => 10, 'x2' => 50, 'y2' => 50, 'score' => NAN],
    ['x1' => 10, 'y1' => 10, 'x2' => 50, 'y2' => 50, 'score' => 2.0],
    ['x1' => 10, 'y1' => 10, 'x2' => 50, 'y2' => 50, 'classId' => 2147483648],
] as $bad) {
    try {
        $tracker->update([$bad]);
        echo 'box=ok', "\n";
    } catch (Throwable $e) {
        echo 'box=err', "\n";
    }
}

$r1 = $tracker->update([
    ['x1' => 10, 'y1' => 10, 'x2' => 50, 'y2' => 50, 'classId' => 0, 'className' => 'A'],
]);
echo 'array=ok id=', $r1[0]['trackId'], "\n";

// Same-class overlap keeps the stable track ID.
$r2 = $tracker->update([
    ['x1' => 12, 'y1' => 12, 'x2' => 52, 'y2' => 52, 'classId' => 0, 'className' => 'A'],
]);
echo 'same=id', $r2[0]['trackId'], "\n";

// Different classes do not share a track by default.
$byClass = new Tracker();
$byClass->update([
    ['x1' => 10, 'y1' => 10, 'x2' => 50, 'y2' => 50, 'classId' => 0, 'className' => 'A'],
]);
$rc = $byClass->update([
    ['x1' => 12, 'y1' => 12, 'x2' => 52, 'y2' => 52, 'classId' => 1, 'className' => 'B'],
]);
echo 'cross=count', count($rc), ' id=', $rc[0]['trackId'], "\n";

// requireSameClass=false opts back into cross-class association.
$anyClass = new Tracker(['requireSameClass' => false]);
$anyClass->update([
    ['x1' => 10, 'y1' => 10, 'x2' => 50, 'y2' => 50, 'classId' => 0, 'className' => 'A'],
]);
$rd = $anyClass->update([
    ['x1' => 12, 'y1' => 12, 'x2' => 52, 'y2' => 52, 'classId' => 1, 'className' => 'B'],
]);
echo 'any=id', $rd[0]['trackId'], "\n";
?>
--EXPECT--
construct=err
construct=err
construct=err
obj=err
other=err
box=err
box=err
box=err
box=err
box=err
array=ok id=1
same=id1
cross=count1 id=2
any=id1
