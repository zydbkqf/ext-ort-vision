--TEST--
Generic classifier head: top-k ranking over [N] / [1, N], best first, ties to lower index
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
?>
--FILE--
<?php
use OnnxRuntime\Vision\Classifier;

$labels = ['cat', 'dog', 'bird'];

// Pre-baked scores, [N] layout: dog > bird > cat.
$bytes = pack('f*', 1.0, 3.0, 2.0);
$all = Classifier::classify($bytes, [3], $labels, ['softmax' => false, 'topK' => 3]);
echo 'all=', count($all), ' ',
     implode(',', array_map(fn($r) => $r['label'] . ':' . $r['index'], $all)), "\n";

// topK=2 keeps the two best.
$two = Classifier::classify($bytes, [3], $labels, ['softmax' => false, 'topK' => 2]);
echo 'top2=', implode(',', array_map(fn($r) => $r['label'], $two)), "\n";

// [1, N] layout, softmax over logits; order is unchanged.
$logits = pack('f*', 0.5, 2.5, 1.5);
$sm = Classifier::classify($logits, [1, 3], $labels, ['softmax' => true, 'topK' => 3]);
echo 'sm=', implode(',', array_map(fn($r) => $r['label'], $sm)), "\n";

// Equal scores tie to the lower index.
$tie = pack('f*', 0.5, 0.5, 0.5);
$tieRows = Classifier::classify($tie, [3], $labels, ['softmax' => false, 'topK' => 3]);
echo 'tie=', implode(',', array_map(fn($r) => $r['index'], $tieRows)), "\n";

// topK above the count is clamped to the label table size.
$big = Classifier::classify($bytes, [3], $labels, ['topK' => 99]);
echo 'clamp=', count($big), "\n";

// Score/label count mismatch is rejected.
try {
    Classifier::classify($bytes, [3], ['only-one']);
    echo 'mismatch=ok';
} catch (Throwable $e) {
    echo 'mismatch=err';
}
?>
--EXPECT--
all=3 dog:1,bird:2,cat:0
top2=dog,bird
sm=dog,bird,cat
tie=0,1,2
clamp=3
mismatch=err
