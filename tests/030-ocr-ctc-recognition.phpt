--TEST--
OCR CTC greedy decode: collapses repeats, skips blank, maps classes to charset
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
?>
--FILE--
<?php
use OnnxRuntime\Vision\Ocr;

// Plain CRNN layout: blank=0, a=1, b=2, c=3; C = charset.size()+1 = 4.
// t0 a, t1 a (repeated -> collapsed), t2 blank, t3 b -> "ab".
$rows = [
    [0.1, 5.0, 0.1, 0.1],
    [0.1, 5.0, 0.1, 0.1],
    [5.0, 0.1, 0.1, 0.1],
    [0.1, 0.1, 5.0, 0.1],
];
$flat = [];
foreach ($rows as $row) {
    foreach ($row as $v) {
        $flat[] = $v;
    }
}
$bytes = pack('f*', ...$flat);
$charset = ['a', 'b', 'c'];

$rec = Ocr::decodeRecognitionHead($bytes, [1, count($rows), 4], $charset);
echo 'text=', $rec['text'], ' score=', number_format($rec['score'], 6), "\n";

// Rank-2 head [T, C] drops the batch axis and decodes the same.
$flat2 = [];
foreach ($rows as $row) {
    foreach ($row as $v) {
        $flat2[] = $v;
    }
}
$bytes2 = pack('f*', ...$flat2);
$rec2 = Ocr::decodeRecognitionHead($bytes2, [count($rows), 4], $charset);
echo 'flat text=', $rec2['text'], ' score=', number_format($rec2['score'], 6), "\n";

// PaddleOCR/RapidOCR layout: [blank, ...charset, " "] at index C-1;
// C = charset.size()+2 = 5.  t0 a, t1 space, t2 b -> "a b".
$spaceRows = [
    [0.1, 5.0, 0.1, 0.1, 0.1],
    [0.1, 0.1, 0.1, 0.1, 5.0],
    [0.1, 0.1, 5.0, 0.1, 0.1],
];
$spaceFlat = [];
foreach ($spaceRows as $row) {
    foreach ($row as $v) {
        $spaceFlat[] = $v;
    }
}
$spaceBytes = pack('f*', ...$spaceFlat);
$rec3 = Ocr::decodeRecognitionHead($spaceBytes, [1, count($spaceRows), 5], $charset);
echo 'space text=', $rec3['text'], ' score=', number_format($rec3['score'], 6), "\n";

// Charset/class count matching neither +1 nor +2 is rejected.
try {
    Ocr::decodeRecognitionHead($bytes, [1, count($rows), 5], ['a', 'b']);
    echo 'mismatch=ok';
} catch (Throwable $e) {
    echo 'mismatch=err';
}
?>
--EXPECT--
text=ab score=5.000000
flat text=ab score=5.000000
space text=a b score=5.000000
mismatch=err
