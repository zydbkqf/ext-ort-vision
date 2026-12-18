--TEST--
Decode rejects empty, unsupported, truncated and oversized inputs without a half-built Image
--SKIPIF--
<?php if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded'); ?>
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

attempt('empty', '');
attempt('unsupported', file_get_contents(__DIR__ . '/fixtures/unsupported.bin'));
attempt('truncated', file_get_contents(__DIR__ . '/fixtures/truncated.png'));
attempt('oversized', file_get_contents(__DIR__ . '/fixtures/oversized.png'));
attempt('oversized-jpeg', file_get_contents(__DIR__ . '/fixtures/oversized.jpg'));
attempt('cmyk', file_get_contents(__DIR__ . '/fixtures/cmyk.jpg'));
?>
--EXPECT--
empty=err:empty image buffer
unsupported=err:unsupported image format (JPEG, PNG, WebP, GIF, AVIF)
truncated=err:PNG decode failed: truncated PNG data
oversized=err:PNG: image dimension exceeds 16384 pixels
oversized-jpeg=err:JPEG: image dimension exceeds 16384 pixels
cmyk=err:CMYK / YCCK JPEG is not supported by v1
