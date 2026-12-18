<?php
declare(strict_types=1);

/*
 * Core-only steady-state end-to-end chain benchmark, matching
 * benchmarks/bench-yolo-ocr-vision.php stage-for-stage. One repetition runs
 * the whole chain from the already-decoded source GD image: letterbox ->
 * tensor -> YOLO run -> PHP decode + NMS -> ROI crop -> det tensor -> det run
 * -> PHP DB components -> per-line crop/run/CTC. Image file decode and session
 * creation are timed once, outside the repetition loop.
 *
 * Usage: php bench-core-e2e.php <image.jpg> <model_dir> [cpu|openvino]
 * Env: THREADS=N, REPS=N, INT8=1
 */

use OnnxRuntime\Runtime;
use OnnxRuntime\Session;
use OnnxRuntime\SessionOptions;

const YOLO_SIZE   = 640;
const YOLO_CONF   = 0.35;
const YOLO_IOU    = 0.45;
const DET_LIMIT   = 960;
const DET_SCALE   = 2.0;
const DET_THRESH  = 0.30;
const REC_HEIGHT  = 48;
const REC_MAX_W   = 320;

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

function gd_to_rgb(GdImage $im): string
{
    $w = imagesx($im);
    $h = imagesy($im);
    ob_start();
    imagebmp($im, null, false);
    $bmp = ob_get_clean();
    $off    = unpack('V', substr($bmp, 10, 4))[1];
    $bmpW   = unpack('V', substr($bmp, 18, 4))[1];
    $bmpH   = unpack('V', substr($bmp, 22, 4))[1];
    if ($bmpW !== $w || $bmpH !== $h) {
        throw new RuntimeException("Unexpected BMP {$bmpW}x{$bmpH}");
    }
    $stride = intdiv($w * 3 + 3, 4) * 4;
    $rgb = '';
    for ($y = 0; $y < $h; $y++) {
        $row = substr($bmp, $off + ($h - 1 - $y) * $stride, $w * 3);
        $rgb .= implode('', array_map('strrev', str_split($row, 3)));
    }
    return $rgb;
}

function letterbox(GdImage $src, int $size): array
{
    $w = imagesx($src);
    $h = imagesy($src);
    $scale = min($size / $w, $size / $h);
    $nw = (int) round($w * $scale);
    $nh = (int) round($h * $scale);
    $padX = intdiv($size - $nw, 2);
    $padY = intdiv($size - $nh, 2);
    $dst = imagecreatetruecolor($size, $size);
    imagefilledrectangle($dst, 0, 0, $size, $size, imagecolorallocate($dst, 114, 114, 114));
    imagecopyresampled($dst, $src, $padX, $padY, 0, 0, $nw, $nh, $w, $h);
    return [$dst, $scale, $padX, $padY];
}

function crop_resize(GdImage $src, int $x1, int $y1, int $x2, int $y2, int $tw, int $th): GdImage
{
    $dst = imagecreatetruecolor($tw, $th);
    imagefilledrectangle($dst, 0, 0, $tw, $th, imagecolorallocate($dst, 0, 0, 0));
    imagecopyresampled($dst, $src, 0, 0, $x1, $y1, $tw, $th, max(1, $x2 - $x1), max(1, $y2 - $y1));
    return $dst;
}

function nms(array $boxes, float $iou): array
{
    usort($boxes, fn($a, $b) => $b[4] <=> $a[4]);
    $keep = [];
    foreach ($boxes as $b) {
        foreach ($keep as $k) {
            $ix1 = max($b[0], $k[0]); $iy1 = max($b[1], $k[1]);
            $ix2 = min($b[2], $k[2]); $iy2 = min($b[3], $k[3]);
            $iw = max(0.0, $ix2 - $ix1); $ih = max(0.0, $iy2 - $iy1);
            $inter = $iw * $ih;
            $union = ($b[2] - $b[0]) * ($b[3] - $b[1]) + ($k[2] - $k[0]) * ($k[3] - $k[1]) - $inter;
            if ($union > 0 && $inter / $union > $iou) {
                continue 2;
            }
        }
        $keep[] = $b;
    }
    return $keep;
}

function ctc_decode(string $bytes, int $steps, int $classes, array $dict): string
{
    $f = unpack('g*', $bytes);
    $text = '';
    $prev = -1;
    for ($t = 0; $t < $steps; $t++) {
        $base = $t * $classes;
        $best = 0;
        $bestV = $f[$base + 1];
        for ($c = 1; $c < $classes; $c++) {
            $v = $f[$base + $c + 1];
            if ($v > $bestV) { $bestV = $v; $best = $c; }
        }
        if ($best !== $prev && $best !== 0) {
            $text .= $dict[$best - 1] ?? '';
        }
        $prev = $best;
    }
    return $text;
}

// ---- one-time setup: decode + sessions + charset ----
$T0 = hrtime(true);
$src = imagecreatefromjpeg($imagePath);
if ($src === false) {
    throw new RuntimeException("Cannot decode {$imagePath}");
}
$w = imagesx($src);
$h = imagesy($src);
$decodeMs = (hrtime(true) - $T0) / 1e6;

$yolo = new Session(model_file($modelDir, 'yolo11n'), make_options($backend, $threads));
$det  = new Session(model_file($modelDir, 'ch_PP-OCRv4_det_infer'), make_options($backend, $threads));
$rec  = new Session(model_file($modelDir, 'ch_PP-OCRv4_rec_infer'), make_options($backend, $threads));
$dict = file($modelDir . '/ppocr_keys_v1.txt', FILE_IGNORE_NEW_LINES | FILE_SKIP_EMPTY_LINES);
$yoloIn = $yolo->inputNames()[0];
$detIn  = $det->inputNames()[0];
$recIn  = $rec->inputNames()[0];
$setupMs = (hrtime(true) - $T0) / 1e6;

// ---- one full-chain pass, returns summary counts ----
$runChain = function () use ($src, $w, $h, $yolo, $det, $rec, $yoloIn, $detIn, $recIn, $dict): array {
    [$lb, $scale, $padX, $padY] = letterbox($src, YOLO_SIZE);
    $rgb = gd_to_rgb($lb);
    $yoloT = OnnxRuntime\Tensor::fromBuffer($rgb, [1, 3, YOLO_SIZE, YOLO_SIZE], 'uint8', [
        'layout' => 'hwc', 'cast' => 'float32', 'scale' => 1 / 255,
    ]);
    $out = $yolo->run([$yoloIn => $yoloT]);
    $y = is_array($out) ? reset($out) : $out;
    $f = unpack('g*', $y->toBuffer());
    $anchors = 8400;
    $boxes = [];
    for ($a = 0; $a < $anchors; $a++) {
        $cx = $f[0 * $anchors + $a + 1];
        $cy = $f[1 * $anchors + $a + 1];
        $bw = $f[2 * $anchors + $a + 1];
        $bh = $f[3 * $anchors + $a + 1];
        $bestV = 0.0; $bestC = -1;
        for ($c = 4; $c < 84; $c++) {
            $v = $f[$c * $anchors + $a + 1];
            if ($v > $bestV) { $bestV = $v; $bestC = $c - 4; }
        }
        if ($bestV < YOLO_CONF) { continue; }
        $x1 = ($cx - $bw / 2 - $padX) / $scale;
        $y1 = ($cy - $bh / 2 - $padY) / $scale;
        $x2 = ($cx + $bw / 2 - $padX) / $scale;
        $y2 = ($cy + $bh / 2 - $padY) / $scale;
        $boxes[] = [max(0.0, $x1), max(0.0, $y1), min((float) $w, $x2), min((float) $h, $y2), $bestV, $bestC];
    }
    $kept = nms($boxes, YOLO_IOU);

    $roi = null;
    foreach ($kept as $b) { if ($b[5] === 5) { $roi = $b; break; } }
    $roi ??= $kept[0] ?? [0, 0, $w, $h, 0.0, -1];
    $x1 = (int) max(0, $roi[0] - 6);
    $y1 = (int) max(0, $roi[1] - 6);
    $x2 = (int) min($w, $roi[2] + 6);
    $y2 = (int) min($h, $roi[3] + 6);
    $cw = $x2 - $x1; $chh = $y2 - $y1;
    $r = min(DET_LIMIT / $cw, DET_LIMIT / $chh, DET_SCALE);
    $dw = max(32, (int) round($cw * $r / 32) * 32);
    $dh = max(32, (int) round($chh * $r / 32) * 32);
    $roiIm = crop_resize($src, $x1, $y1, $x2, $y2, $dw, $dh);

    $detBytes = gd_to_rgb($roiIm);
    $detT = OnnxRuntime\Tensor::fromBuffer($detBytes, [1, 3, $dh, $dw], 'uint8', [
        'layout' => 'hwc', 'cast' => 'float32', 'scale' => 1 / 255,
        'mean' => [0.485, 0.456, 0.406], 'std' => [0.229, 0.224, 0.225],
    ]);
    $detOut = $det->run([$detIn => $detT]);
    $do = is_array($detOut) ? reset($detOut) : $detOut;
    $ds = $do->shape();
    $oh = $ds[2] ?? 0; $ow = $ds[3] ?? 0;
    $db = unpack('g*', $do->toBuffer());
    $rows = [];
    for ($yy = 0; $yy < $oh; $yy++) {
        $base = $yy * $ow; $r = '';
        for ($xx = 0; $xx < $ow; $xx++) {
            $r .= $db[$base + $xx + 1] >= DET_THRESH ? '1' : '0';
        }
        $rows[] = $r;
    }
    $comps = [];
    for ($yy = 0; $yy < $oh; $yy++) {
        for ($xx = 0; $xx < $ow; $xx++) {
            if ($rows[$yy][$xx] !== '1') { continue; }
            $rows[$yy][$xx] = '0';
            $queue = [$yy * $ow + $xx]; $qhead = 0; $area = 0;
            $minX = $xx; $maxX = $xx; $minY = $yy; $maxY = $yy;
            while ($qhead < count($queue)) {
                $code = $queue[$qhead++];
                $cy = intdiv($code, $ow); $cx = $code - $cy * $ow; $area++;
                $minX = min($minX, $cx); $maxX = max($maxX, $cx);
                $minY = min($minY, $cy); $maxY = max($maxY, $cy);
                for ($dy = -1; $dy <= 1; $dy++) {
                    $ny = $cy + $dy; if ($ny < 0 || $ny >= $oh) { continue; }
                    $nrow = &$rows[$ny];
                    for ($dx = -1; $dx <= 1; $dx++) {
                        $nx = $cx + $dx; if ($nx < 0 || $nx >= $ow) { continue; }
                        if ($nrow[$nx] === '1') { $nrow[$nx] = '0'; $queue[] = $ny * $ow + $nx; }
                    }
                }
            }
            if ($area >= 30 && $maxX - $minX >= 10 && $maxY - $minY >= 6) {
                $comps[] = [$minX, $minY, $maxX, $maxY, $area];
            }
        }
    }
    usort($comps, fn($a, $b) => $b[4] <=> $a[4]);
    $comps = array_slice($comps, 0, 5);

    $texts = [];
    foreach ($comps as $c) {
        $padX = (int) max(4, round(0.06 * ($c[2] - $c[0])));
        $padY = (int) max(3, round(0.55 * ($c[3] - $c[1])));
        $tx1 = (int) max(0, $c[0] - $padX);
        $ty1 = (int) max(0, $c[1] - $padY);
        $tx2 = (int) min($dw, $c[2] + $padX);
        $ty2 = (int) min($dh, $c[3] + $padY);
        $tw = max(1, $tx2 - $tx1); $th_ = max(1, $ty2 - $ty1);
        $recW = (int) min(REC_MAX_W, max(32, round(REC_HEIGHT * $tw / $th_)));
        $recIm = crop_resize($roiIm, $tx1, $ty1, $tx2, $ty2, $recW, REC_HEIGHT);
        $recT = OnnxRuntime\Tensor::fromBuffer(gd_to_rgb($recIm), [1, 3, REC_HEIGHT, $recW], 'uint8', [
            'layout' => 'hwc', 'cast' => 'float32', 'scale' => 1 / 255, 'mean' => 0.5, 'std' => 0.5,
        ]);
        $recOut = $rec->run([$recIn => $recT]);
        $ro = is_array($recOut) ? reset($recOut) : $recOut;
        $shape = $ro->shape();
        $text = ctc_decode($ro->toBuffer(), $shape[1], $shape[2], $dict);
        if ($text !== '') { $texts[] = $text; }
    }
    return ['kept' => count($kept), 'regions' => count($comps), 'texts' => $texts];
};

// warm-up + steady repeats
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
