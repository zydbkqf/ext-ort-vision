--TEST--
OCR classifier head: argmax top1 over [N] / [1, N], optional softmax, ties to lower index
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
?>
--FILE--
<?php
use OnnxRuntime\Vision\Ocr;

$labels = ['0', '180'];

// Pre-baked probabilities, [N] layout: class 1 wins.
$bytes = pack('f*', 0.1, 0.9);
$top = Ocr::classifyHead($bytes, [2], $labels, ['softmax' => false]);
echo 'case1 index=', $top['index'], ' score=', number_format($top['score'], 6),
     ' label=', $top['label'], "\n";

// [1, N] layout: class 0 wins.
$bytes2 = pack('f*', 0.7, 0.3);
$top2 = Ocr::classifyHead($bytes2, [1, 2], $labels, ['softmax' => false]);
echo 'case2 index=', $top2['index'], ' label=', $top2['label'], "\n";

// Logits with softmax applied: 2.0 > 1.0 -> class 0.
$bytes3 = pack('f*', 2.0, 1.0);
$top3 = Ocr::classifyHead($bytes3, [2], $labels, ['softmax' => true]);
echo 'case3 index=', $top3['index'], ' label=', $top3['label'], "\n";

// Equal scores tie to the lower index.
$bytes4 = pack('f*', 0.5, 0.5);
$top4 = Ocr::classifyHead($bytes4, [2], $labels, ['softmax' => false]);
echo 'tie index=', $top4['index'], "\n";

// Score/label count mismatch is rejected.
try {
    Ocr::classifyHead($bytes, [2], ['only-one']);
    echo 'mismatch=ok';
} catch (Throwable $e) {
    echo 'mismatch=err';
}
?>
--EXPECT--
case1 index=1 score=0.900000 label=180
case2 index=0 label=0
case3 index=0 label=0
tie index=0
mismatch=err
