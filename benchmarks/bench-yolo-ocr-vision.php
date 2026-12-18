<?php
declare(strict_types=1);

/*
 * Vision-runner benchmark on the same YOLO11n -> PP-OCRv4 det -> CTC rec path as
 * the core pipeline example. Every stage is timed with hrtime(true), matching
 * the core example's stage rows. Unlike core, the vision runners bundle
 * preprocess + inference + head decode in one call; the runner-median rows at
 * the bottom therefore cover that whole bundle, not inference alone.
 *
 * Usage:
 *   php bench-vision.php <image.jpg> <model_dir> [cpu|openvino]
 * Env:
 *   THREADS=N  intra-op threads per session, default 2
 *   REPS=N     steady-state median repetitions, default 9
 *   INT8=1     use *_int8.onnx builds
 */

use OnnxRuntime\Runtime;
use OnnxRuntime\Session;
use OnnxRuntime\SessionOptions;
use OnnxRuntime\Vision\Detector;
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\Ocr;

$imagePath = $argv[1] ?? 'demo.jpg';
$modelDir  = rtrim($argv[2] ?? getenv('MODEL_DIR') ?: '.', '/');
$backend   = $argv[3] ?? 'cpu';
$threads   = (int) (getenv('THREADS') ?: 2);
$reps      = (int) (getenv('REPS') ?: 9);
$int8      = getenv('INT8') === '1';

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
        $device = openvino_device();
        $so->appendEpDevice($device, [
            'load_config' => '{"CPU":{"INFERENCE_NUM_THREADS":"' . $threads . '"}}',
        ]);
    }
    return $so;
}

$T0   = hrtime(true);
$last = $T0;

function stage(string $name, int &$last, int $t0, string $note = ''): void
{
    $now = hrtime(true);
    printf("t=%9.2f ms   %8.2f ms   %-42s%s\n",
        ($now - $t0) / 1e6, ($now - $last) / 1e6, $name,
        $note === '' ? '' : '  ' . $note);
    $last = $now;
}

// ------------------------------------------------------------ 1: decode
$bytes = file_get_contents($imagePath);
$t = hrtime(true);
$image = Image::fromBytes($bytes);
$last = $t;
stage("1. Image::fromBytes (native JPEG) {$image->width()}x{$image->height()}", $last, $T0, strlen($bytes) . ' B');

// ------------------------------------------------------------ 2: YOLO session
$yoloPath = model_file($modelDir, 'yolo11n');
$t = hrtime(true);
$yolo = new Session($yoloPath, make_options($backend, $threads));
$last = $t;
stage("2. YOLO Session create ({$backend})", $last, $T0, basename($yoloPath));

// ------------------------------------------------------------ 3: detect
$detOpts = ['modelW' => 640, 'modelH' => 640, 'classes' => 80, 'conf' => 0.35, 'iou' => 0.45, 'pad' => 114];
$t = hrtime(true);
$detResult = Detector::detect($yolo, $image, $detOpts);
$last2 = $t;
stage("3. Detector::detect (letterbox+infer+decode/NMS)", $last2, $T0);
$last = $last2;

$dets = $detResult->detections();
foreach ($dets as $i => $d) {
    printf("   det[%d] cls=%d conf=%.2f  box=(%d,%d)-(%d,%d)\n",
        $i, $d->classId(), $d->score(), $d->x1(), $d->y1(), $d->x2(), $d->y2());
    if ($i >= 5) { break; }
}

// ------------------------------------------------------------ 4: ROI crop (GD bridge, mirrors core)
$srcW = $image->width();
$srcH = $image->height();
$roi = null;
foreach ($dets as $d) {
    if ($d->classId() === 5) { $roi = $d; break; }   // bus
}
$roi ??= $dets[0] ?? null;

$gd = imagecreatefromjpeg($imagePath);
if ($gd === false) {
    throw new RuntimeException('Cannot decode source JPEG for ROI crop');
}
if ($roi !== null) {
    $rx1 = (int) max(0, $roi->x1() - 6);
    $ry1 = (int) max(0, $roi->y1() - 6);
    $rx2 = (int) min($srcW, $roi->x2() + 6);
    $ry2 = (int) min($srcH, $roi->y2() + 6);
} else {
    $rx1 = $ry1 = 0;
    $rx2 = $srcW; $ry2 = $srcH;
}
$cw = $rx2 - $rx1;
$chh = $ry2 - $ry1;
$r = min(960 / $cw, 960 / $chh, 2.0);
$dw = max(32, (int) round($cw * $r / 32) * 32);
$dh = max(32, (int) round($chh * $r / 32) * 32);

$t = hrtime(true);
$roiGd = imagecreatetruecolor($dw, $dh);
imagefilledrectangle($roiGd, 0, 0, $dw, $dh, imagecolorallocate($roiGd, 0, 0, 0));
imagecopyresampled($roiGd, $gd, 0, 0, $rx1, $ry1, $dw, $dh, max(1, $cw), max(1, $chh));
$roiImage = Image::fromGd($roiGd);
$last = $t;
stage("4. GD crop ROI + resize -> vision Image", $last, $T0, "{$cw}x{$chh} -> {$dw}x{$dh}");

// ------------------------------------------------------------ 5: det session
$detPath = model_file($modelDir, 'ch_PP-OCRv4_det_infer');
$t = hrtime(true);
$det = new Session($detPath, make_options($backend, $threads));
$last = $t;
stage("5. det Session create ({$backend})", $last, $T0, basename($detPath));

// ------------------------------------------------------------ 6: detect lines
$detLineOpts = ['modelW' => $dw, 'modelH' => $dh, 'conf' => 0.30, 'unclipRatio' => 1.5];
$t = hrtime(true);
$regions = Ocr::detectLines($det, $roiImage, $detLineOpts);
$last2 = $t;
stage("6. Ocr::detectLines (letterbox+det infer+DB)", $last2, $T0, count($regions) . ' region(s)');
$last = $last2;

// ------------------------------------------------------------ 7: rec session
$charset = file($modelDir . '/ppocr_keys_v1.txt', FILE_IGNORE_NEW_LINES | FILE_SKIP_EMPTY_LINES);
$recPath = model_file($modelDir, 'ch_PP-OCRv4_rec_infer');
$t = hrtime(true);
$rec = new Session($recPath, make_options($backend, $threads));
$last = $t;
stage("7. rec Session create ({$backend})", $last, $T0, basename($recPath));

// ------------------------------------------------------------ 8: recognize
$recOpts = ['height' => 48, 'blankIndex' => 0, 'softmax' => false, 'minScore' => 0.0];
$t = hrtime(true);
$lines = Ocr::recognize($rec, $roiImage, $charset, $regions, $recOpts);
$last2 = $t;
stage("8. Ocr::recognize (warp+rec infer+CTC)", $last2, $T0, count($lines) . ' line(s)');
$last = $last2;

foreach ($lines as $l) {
    $b = $l->box();
    printf('   "%s"  score=%.2f  rot=%d  box=(%d,%d)-(%d,%d)' . "\n",
        $l->text(), $l->score(), $l->rotation(), $b->x1(), $b->y1(), $b->x2(), $b->y2());
}

// ------------------------------------------------------------ steady-state medians
$detTimes = [];
$lineTimes = [];
$recTimes = [];
for ($i = 0; $i < $reps; $i++) {
    $t = hrtime(true);
    Detector::detect($yolo, $image, $detOpts);
    $detTimes[] = (hrtime(true) - $t) / 1e6;

    $t = hrtime(true);
    Ocr::detectLines($det, $roiImage, $detLineOpts);
    $lineTimes[] = (hrtime(true) - $t) / 1e6;

    $t = hrtime(true);
    Ocr::recognize($rec, $roiImage, $charset, $regions, $recOpts);
    $recTimes[] = (hrtime(true) - $t) / 1e6;
}

$median = static function (array $v): float {
    sort($v);
    $n = count($v);
    return $n === 0 ? 0.0 : ($n % 2 ? $v[($n - 1) / 2] : ($v[$n / 2 - 1] + $v[$n / 2]) / 2);
};

printf("\nwarm median over %d runs (runner = preprocess + infer + decode):\n", $reps);
printf("   YOLO11n runner  %8.2f ms\n", $median($detTimes));
printf("   OCR det runner  %8.2f ms\n", $median($lineTimes));
printf("   OCR rec runner  %8.2f ms\n", $median($recTimes));

$summary = [
    'backend' => $backend,
    'threads' => $threads,
    'reps' => $reps,
    'int8' => $int8,
    'image' => ['w' => $srcW, 'h' => $srcH],
    'detections' => count($dets),
    'regions' => count($regions),
    'lines' => array_map(static fn($l) => ['text' => $l->text(), 'score' => $l->score()], $lines),
    'median_ms' => [
        'yolo_runner' => round($median($detTimes), 3),
        'ocr_det_runner' => round($median($lineTimes), 3),
        'ocr_rec_runner' => round($median($recTimes), 3),
    ],
];
echo "\nJSON " . json_encode($summary, JSON_UNESCAPED_UNICODE) . "\n";
