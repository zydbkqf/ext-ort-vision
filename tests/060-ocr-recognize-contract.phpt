--TEST--
OCR recognize: contract-graph session round-trip, with the angle-classifier min-size guard
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!file_exists(__DIR__ . '/fixtures/ocr_rec_contract.onnx')) die('skip rec contract missing');
if (!file_exists(__DIR__ . '/fixtures/ocr_cls_contract.onnx')) die('skip cls contract missing');
if (!file_exists(__DIR__ . '/fixtures/odd-size.png')) die('skip fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\Ocr;

$rec = new Session(__DIR__ . '/fixtures/ocr_rec_contract.onnx');
$cls = new Session(__DIR__ . '/fixtures/ocr_cls_contract.onnx');
$image = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/odd-size.png'));

/* Charset ['a','b'] -> CTC classes = dict + 2 (blank, a, b, space).  The rec
 * contract decodes the constant head to "ab" for every region.  The cls
 * contract argmax 1 (180) whenever it runs; a strip below classifierMinSize
 * must skip the angle session and stay rotation 0. */
$regions = [
    ['x1' => 0, 'y1' => 0, 'x2' => 30, 'y2' => 20],  // large, eligible
    ['x1' => 0, 'y1' => 0, 'x2' => 3, 'y2' => 2],    // tiny, guarded out
];

$base = [
    'height' => 48, 'width' => 320, 'blankIndex' => 0, 'softmax' => false,
    'minScore' => 0.0,
    'classifierSession' => $cls,
    'classifierLabels' => ['0', '180'],
    'classifierWidth' => 196, 'classifierHeight' => 48,
    'classifierSoftmax' => true,
    'classifierMinSize' => 8,
];

/* cls contract logits [-1.0, 2.0] softmax to p1≈0.9526.  At the default
 * threshold 0.0 the eligible strip flips to 180; raised above p1 it stays 0. */
$lines = Ocr::recognize($rec, $image, ['a', 'b'], $regions, $base);
$lines2 = Ocr::recognize($rec, $image, ['a', 'b'], $regions,
    $base + ['classifierMinScore' => 0.98]);

echo 'lines=', count($lines), "\n";
foreach ($lines as $i => $line) {
    echo "line-$i text=", $line->text(),
        ' rotation=', $line->rotation(),
        ' score=', round($line->score(), 3), "\n";
}
echo 'gated=', count($lines2), "\n";
foreach ($lines2 as $i => $line) {
    echo "gated-$i rotation=", $line->rotation(), "\n";
}
?>
--EXPECT--
lines=2
line-0 text=ab rotation=180 score=0.9
line-1 text=ab rotation=0 score=0.9
gated=2
gated-0 rotation=0
gated-1 rotation=0
