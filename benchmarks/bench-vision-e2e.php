<?php
declare(strict_types=1);

/*
 * Core + vision steady-state end-to-end chain benchmark, matching
 * benchmarks/bench-core-e2e.php stage-for-stage. One repetition runs
 * Detector::detect -> GD ROI crop bridge -> Ocr::detectLines ->
 * Ocr::recognize on the already-decoded source image. Image decode and
 * session creation are timed once, outside the repetition loop.
 *
 * Usage: php bench-vision-e2e.php <image.jpg> <model_dir> [cpu|openvino]
 * Env: THREADS=N, REPS=N, INT8=1
 */

use OnnxRuntime\Runtime;
use OnnxRuntime\Session;
use OnnxRuntime\SessionOptions;
use OnnxRuntime\Vision\Detector;
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\Ocr;

$imagePath = $argv[1] ?? 'demo.jpg';
$modelDir  = rtrim($argv[2] ?? '.', '/');
$backend   = $argv[3] ?? 'cpu';
$threads   = (int) (getenv('THREADS') ?: 2);
$reps      = (int) (getenv('REPS') ?: 9);

function model_file(string $dir, string $stem): string
{
    if (getenv('INT8') !== '1') {
        return $dir . '/' . $stem . '.onnx';
    }
    $int8 = $dir . '/' . $stem . '_int8.onnx';
    if (!is_file($int8)) {
        throw new RuntimeException("INT8=1 but no quantized model: {$int8}");
    }
    return $int8;
}

function openvino_device(): OnnxRuntime\EpDevice
{
    static $device = null;
    if ($device !== null) {
        return $device;
    }
    $plugin = getenv('OV_PLUGIN') ?: '/opt/openvino-ep/runtimes/linux-x64/native/libonnxruntime_providers_openvino_plugin.so';
    Runtime::default()->registerExecutionProviderLibrary('openvino', $plugin);
    foreach (Runtime::default()->getEpDevices() as $d) {
        if ($d->epName() === 'OpenVINOExecutionProvider') {
            return $device = $d;
        }
    }
    throw new RuntimeException('OpenVINO plugin registered but exposed no CPU device');
}

function make_options(string $backend, int $threads): SessionOptions
{
    $so = new SessionOptions();
    $so->setIntraOpNumThreads($threads);
    if ($backend === 'openvino') {
        $so->appendEpDevice(openvino_device(), [
            'load_config' => '{"CPU":{"INFERENCE_NUM_THREADS":"' . $threads . '"}}',
        ]);
    }
    return $so;
}

$T0 = hrtime(true);
$bytes = file_get_contents($imagePath);
$image = Image::fromBytes($bytes);
$w = $image->width();
$h = $image->height();
$decodeMs = (hrtime(true) - $T0) / 1e6;

$gd = imagecreatefromjpeg($imagePath);
if ($gd === false) {
    throw new RuntimeException('Cannot decode source JPEG for ROI bridge');
}

$yolo = new Session(model_file($modelDir, 'yolo11n'), make_options($backend, $threads));
$det  = new Session(model_file($modelDir, 'ch_PP-OCRv4_det_infer'), make_options($backend, $threads));
$rec  = new Session(model_file($modelDir, 'ch_PP-OCRv4_rec_infer'), make_options($backend, $threads));
$charset = file($modelDir . '/ppocr_keys_v1.txt', FILE_IGNORE_NEW_LINES | FILE_SKIP_EMPTY_LINES);
$setupMs = (hrtime(true) - $T0) / 1e6;

$detOpts = ['modelW' => 640, 'modelH' => 640, 'classes' => 80, 'conf' => 0.35, 'iou' => 0.45, 'pad' => 114];
$recOpts = ['height' => 48, 'blankIndex' => 0, 'softmax' => false, 'minScore' => 0.0];

$runChain = function () use ($image, $gd, $w, $h, $yolo, $det, $rec, $charset, $detOpts, $recOpts) {
    $detResult = Detector::detect($yolo, $image, $detOpts);
    $dets = $detResult->detections();

    $roi = null;
    foreach ($dets as $d) { if ($d->classId() === 5) { $roi = $d; break; } }
    $roi ??= $dets[0] ?? null;
    if ($roi !== null) {
        $rx1 = (int) max(0, $roi->x1() - 6);
        $ry1 = (int) max(0, $roi->y1() - 6);
        $rx2 = (int) min($w, $roi->x2() + 6);
        $ry2 = (int) min($h, $roi->y2() + 6);
    } else {
        $rx1 = $ry1 = 0; $rx2 = $w; $ry2 = $h;
    }
    $cw = $rx2 - $rx1; $chh = $ry2 - $ry1;
    $r = min(960 / $cw, 960 / $chh, 2.0);
    $dw = max(32, (int) round($cw * $r / 32) * 32);
    $dh = max(32, (int) round($chh * $r / 32) * 32);
    $roiGd = imagecreatetruecolor($dw, $dh);
    imagefilledrectangle($roiGd, 0, 0, $dw, $dh, imagecolorallocate($roiGd, 0, 0, 0));
    imagecopyresampled($roiGd, $gd, 0, 0, $rx1, $ry1, $dw, $dh, max(1, $cw), max(1, $chh));
    $roiImage = Image::fromGd($roiGd);

    $regions = Ocr::detectLines($det, $roiImage, ['modelW' => $dw, 'modelH' => $dh, 'conf' => 0.30, 'unclipRatio' => 1.5]);
    $lines = Ocr::recognize($rec, $roiImage, $charset, $regions, $recOpts);
    return ['kept' => count($dets), 'regions' => count($regions),
            'texts' => array_map(static fn($l) => $l->text(), $lines)];
};

$first = $runChain();
$times = [];
for ($i = 0; $i < $reps; $i++) {
    $t = hrtime(true);
    $runChain();
    $times[] = (hrtime(true) - $t) / 1e6;
}
sort($times);
$median = $reps % 2 ? $times[($reps - 1) / 2] : ($times[$reps / 2 - 1] + $times[$reps / 2]) / 2;

printf("decode once   %.2f ms\n", $decodeMs);
printf("setup+sessions %.2f ms\n", $setupMs - $decodeMs);
printf("e2e chain median over %d runs: %.2f ms/image\n", $reps, $median);
printf("detections=%d regions=%d texts=%s\n", $first['kept'], $first['regions'], json_encode($first['texts']));
echo "\nJSON " . json_encode([
    'backend' => $backend, 'threads' => $threads, 'reps' => $reps,
    'decode_once_ms' => round($decodeMs, 3),
    'e2e_chain_median_ms' => round($median, 3),
    'detections' => $first['kept'], 'regions' => $first['regions'], 'lines' => $first['texts'],
], JSON_UNESCAPED_UNICODE) . "\n";
