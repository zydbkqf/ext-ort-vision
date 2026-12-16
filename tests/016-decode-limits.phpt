--TEST--
Decode rejects over-budget pixel count and over-size compressed buffers
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
/* The compressed-bytes case stages a >64MB buffer; skip under a tight limit. */
$ml = ini_get('memory_limit');
if ($ml !== '-1' && $ml !== '') {
    $bytes = (int)preg_replace('/[^0-9]/', '', $ml) *
        (stripos($ml, 'G') !== false ? 1024 : (stripos($ml, 'K') !== false ? 1 : 1024 * 1024));
    if ($bytes < 96 * 1024 * 1024) die('skip memory_limit too small for the 64MB buffer case');
}
?>
--FILE--
<?php
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\DecodeException;

function attempt(string $label, string $data): void {
    try {
        Image::fromBytes($data);
        echo "$label=ok\n";
    } catch (DecodeException $e) {
        echo "$label=err:{$e->getMessage()}\n";
    }
}

attempt('pixels', file_get_contents(__DIR__ . '/fixtures/oversized-pixels.png'));

/* 64MB+1 zero bytes: the length ceiling rejects before format sniffing. */
attempt('compressed', str_repeat("\x00", 64 * 1024 * 1024 + 1));
?>
--EXPECT--
pixels=err:PNG: image exceeds 67108864 pixels
compressed=err:compressed image exceeds 67108864 bytes
