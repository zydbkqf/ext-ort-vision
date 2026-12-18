--TEST--
Integer options and tracker classId reject values that would truncate before the int32 bound check
--SKIPIF--
<?php if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded'); ?>
--FILE--
<?php
use OnnxRuntime\Vision\Detector;
use OnnxRuntime\Vision\Tracker;
use OnnxRuntime\Vision\DecodeException;

function det(array $opts): void {
    try {
        Detector::decodeHead('', [1, 5, 1], $opts);
        echo 'ok', "\n";
    } catch (DecodeException $e) {
        echo 'err:', $e->getMessage(), "\n";
    }
}

det(['modelW' => 4294967297]);
det(['maxDet' => 4294967297]);

$tracker = new Tracker();
foreach ([2147483648, -2147483649] as $cid) {
    try {
        $tracker->update([
            ['x1' => 10, 'y1' => 10, 'x2' => 50, 'y2' => 50, 'classId' => $cid],
        ]);
        echo 'ok', "\n";
    } catch (DecodeException $e) {
        echo 'err:', $e->getMessage(), "\n";
    }
}
?>
--EXPECT--
err:modelW must be in [1, 4096]
err:maxDet must be in [1, 100000]
err:classId is out of the int32 range
err:classId is out of the int32 range
