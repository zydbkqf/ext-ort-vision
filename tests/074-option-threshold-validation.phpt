--TEST--
Detector options reject non-finite and out-of-range thresholds and bounds
--SKIPIF--
<?php if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded'); ?>
--FILE--
<?php
use OnnxRuntime\Vision\Detector;
use OnnxRuntime\Vision\DecodeException;

function attempt(array $opts): void {
    try {
        Detector::decodeHead('', [1, 5, 1], $opts);
        echo "ok\n";
    } catch (DecodeException $e) {
        echo "err:{$e->getMessage()}\n";
    }
}

attempt(['conf' => NAN]);
attempt(['iou' => INF]);
attempt(['maxDet' => 0]);
attempt(['conf' => 2.0]);
attempt(['iou' => -0.1]);
?>
--EXPECT--
err:conf must be a finite value in [0, 1]
err:iou must be a finite value in [0, 1]
err:maxDet must be in [1, 100000]
err:conf must be a finite value in [0, 1]
err:iou must be a finite value in [0, 1]
