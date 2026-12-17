--TEST--
Tracker: greedy IoU association keeps stable track IDs across frames and opens new tracks
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
?>
--FILE--
<?php
use OnnxRuntime\Vision\Tracker;

$tracker = new Tracker(['iouThreshold' => 0.3, 'maxAge' => 2]);

function frameLine(array $results): string
{
    $parts = [];
    foreach ($results as $r) {
        $parts[] = "id={$r['trackId']} {$r['className']} hits={$r['hits']}";
    }
    return implode(' ', $parts);
}

$frame1 = [
    ['x1' => 10, 'y1' => 10, 'x2' => 50, 'y2' => 50, 'score' => 0.9, 'classId' => 0, 'className' => 'A'],
    ['x1' => 200, 'y1' => 200, 'x2' => 250, 'y2' => 250, 'score' => 0.8, 'classId' => 1, 'className' => 'B'],
];
$r1 = $tracker->update($frame1);
echo 'F1: ' . frameLine($r1) . "\n";

$frame2 = [
    ['x1' => 12, 'y1' => 12, 'x2' => 52, 'y2' => 52, 'score' => 0.88, 'classId' => 0, 'className' => 'A'],
    ['x1' => 300, 'y1' => 300, 'x2' => 340, 'y2' => 340, 'score' => 0.7, 'classId' => 2, 'className' => 'C'],
];
$r2 = $tracker->update($frame2);
echo 'F2: ' . frameLine($r2) . "\n";

$frame3 = [
    ['x1' => 14, 'y1' => 14, 'x2' => 54, 'y2' => 54, 'score' => 0.86, 'classId' => 0, 'className' => 'A'],
];
$r3 = $tracker->update($frame3);
$parts = [];
foreach ($r3 as $r) {
    $parts[] = "id={$r['trackId']} {$r['className']} hits={$r['hits']} age={$r['age']}";
}
echo 'F3: ' . implode(' ', $parts) . "\n";

$stable = $r1[0]['trackId'] === $r2[0]['trackId'] && $r2[0]['trackId'] === $r3[0]['trackId'];
echo 'stable=', $stable ? 'yes' : 'no', "\n";
?>
--EXPECT--
F1: id=1 A hits=1 id=2 B hits=1
F2: id=1 A hits=2 id=3 C hits=1
F3: id=1 A hits=3 age=0
stable=yes
