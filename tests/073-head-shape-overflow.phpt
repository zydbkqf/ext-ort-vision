--TEST--
OCR head decode rejects shape dimensions that overflow the element count without wrapping
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
?>
--FILE--
<?php
use OnnxRuntime\Vision\Ocr;
use OnnxRuntime\Vision\DecodeException;

$bytes = pack('f', 0.99);

// DB map with two axes whose product wraps 64-bit size_t; must be rejected,
// never allocated or indexed through.
try {
    Ocr::decodeDbHead($bytes, [1, 1, 8287725536120552833, 34359739009]);
    echo 'db=ok', "\n";
} catch (DecodeException $e) {
    echo 'db=rejected', "\n";
}

// Recognition head with overflowing axes.
try {
    Ocr::decodeRecognitionHead($bytes, [1, 8287725536120552833, 34359739009], ['a']);
    echo 'ctc=ok', "\n";
} catch (DecodeException $e) {
    echo 'ctc=rejected', "\n";
}
?>
--EXPECT--
db=rejected
ctc=rejected
