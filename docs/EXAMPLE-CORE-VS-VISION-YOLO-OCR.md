# End-to-end comparison: core only vs core + vision on YOLO11 + PP-OCRv4

The same task as the core walkthrough in
[`ext-onnxruntime/docs/EXAMPLE-OPENVINO-YOLO-OCR.md`](https://github.com/zydbkqf/ext-onnxruntime/blob/main/docs/EXAMPLE-OPENVINO-YOLO-OCR.md):
decode a street photo, detect the bus with YOLO11n, run the PP-OCRv4 text-line
detector over the ROI, then CTC-recognize each strip. This page shows the two
ways to write that pipeline side by side — raw core sessions and tensors on
the one hand, and the `ort_vision` layer on the other.

```text
JPEG
 └─ decode + letterbox ──► YOLO11n ──► object boxes
       └─ DB det on ROI ──► text-line quads
             └─ warp strip ──► CTC rec ──► text
```

## What stays on the core extension

`ort_vision` is a satellite over the core extension; it does not own inference.
Session creation, execution provider selection, thread settings, async runs and
IO binding all stay in core:

- `Runtime::default()`, plugin library registration, `EpDevice` enumeration.
- `SessionOptions` and `appendEpDevice()` / `appendExecutionProvider()`.
- The `Session` objects themselves; vision receives a loaded core `Session` and
  calls it through the ABI bridge.
- Steady-state session residency, thread count, and async/batching are unchanged
  by this layer.

The shared bootstrap below is identical for both paths; only what happens
*after* the sessions exist changes.

```php
use OnnxRuntime\Runtime;
use OnnxRuntime\Session;
use OnnxRuntime\SessionOptions;

$runtime = Runtime::default();
$runtime->registerExecutionProviderLibrary(
    'openvino',
    '/opt/openvino-ep/libonnxruntime_providers_openvino_plugin.so'
);

$options = new SessionOptions();
foreach ($runtime->getEpDevices() as $device) {
    if ($device->epName() === 'OpenVINOExecutionProvider') {
        $options->appendEpDevice($device, [
            'load_config' => '{"CPU":{"INFERENCE_NUM_THREADS":"2"}}',
        ]);
        break;
    }
}

$yolo = new Session('models/yolo11n.onnx', $options);
$det  = new Session('models/ch_PP-OCRv4_det_infer.onnx', $options);
$rec  = new Session('models/ch_PP-OCRv4_rec_infer.onnx', $options);
```

## Core only: what you hand-write

Without the vision layer every stage above is assembled in PHP. The full runnable
script is the core example's `examples/openvino-yolo-ocr/pipeline.php`; in
outline:

- **Decode.** GD `imagecreatefromjpeg`, then `imagebmp` to uncompressed BGR rows,
  reversed per pixel and per row into top-down RGB bytes.
- **Letterbox.** Manual aspect-ratio resize to the model canvas with centre
  padding, keeping the scale/padding needed to map boxes back.
- **Tensor.** `Tensor::fromBuffer($rgb, [1,3,640,640], 'uint8', ['layout'=>'hwc', 'cast'=>'float32', 'scale'=>1/255])`.
- **Inference.** `Session::run`, then `toBuffer()` + `unpack('g*')` to read the
  head floats without nested arrays.
- **YOLO decode + NMS.** PHP loop over anchors: box/score/class split, score
  threshold, then an NMS pass in PHP.
- **DB postprocess.** Threshold the `[1,1,H,W]` map, find 8-connected components
  per text line, crop from the upscaled ROI rather than the source frame.
- **Recognition.** Per line: crop, build the rec tensor with 0.5 mean/std, run,
  greedy CTC over the `[1,T,C]` head against the charset dictionary.

## With vision: the same pipeline

The decode, letterbox, head decode, NMS, DB quad, warp and CTC moves into the C++
layer; the application keeps the core sessions and supplies the image, weights and
charset.

```php
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\Detector;
use OnnxRuntime\Vision\Ocr;

$image = Image::fromBytes(file_get_contents($argv[1]));
$charset = file('models/ppocr_keys_v1.txt', FILE_IGNORE_NEW_LINES | FILE_SKIP_EMPTY_LINES);

// Object boxes: letterbox -> session -> C++ NMS, boxes in source pixels.
$objects = Detector::detect($yolo, $image, ['conf' => 0.25, 'iou' => 0.45]);
foreach ($objects->detections() as $d) {
    printf("box %d  %.1f,%.1f,%.1f,%.1f  score=%.3f\n",
        $d->classId(), $d->x1(), $d->y1(), $d->x2(), $d->y2(), $d->score());
}

// Text-line quads from the DB head.
$regions = Ocr::detectLines($det, $image, [
    'modelW' => 640, 'modelH' => 640, 'conf' => 0.3, 'unclipRatio' => 1.5,
]);

// Warp each quad to a horizontal strip and CTC-decode.
$lines = Ocr::recognize($rec, $image, $charset, $regions, [
    'height' => 48, 'blankIndex' => 0, 'softmax' => false, 'minScore' => 0.0,
]);
foreach ($lines as $line) {
    printf("%-16s score=%.3f rotation=%d\n", $line->text(), $line->score(), $line->rotation());
}
```

The optional 180° angle classifier is wired the same way as the real-model
PHPT: pass `classifierSession` plus `classifierLabels` (`["0","180"]`),
`classifierWidth`/`classifierHeight`, and the classifier score options; `recognize`
flips the quad 180° and reports `rotation: 180` when the classifier calls for it.

`Detector::detect` returns `x1/y1/x2/y2/score/classId`; `className()` is `null`
unless a label table was supplied with the head, so map COCO (or your export's)
names from `classId` on the application side.

## Responsibility mapping

| Stage | Core only | Core + vision |
| --- | --- | --- |
| Image decode | GD `imagecreatefromjpeg` + BMP byte bridge | `Image::fromBytes` (native JPEG/PNG/WebP/GIF/AVIF) |
| Letterbox / resize | Manual GD resample, track scale + pad | Letterbox in C, OpenCV-interpolated bilinear; geometry returned with the result |
| Tensor layout / cast / normalise | `Tensor::fromBuffer` layout, cast, scale, mean/std | Runner builds the model input per head |
| Inference | `Session::run` | Same `Session::run` through the core ABI bridge |
| YOLO head parse + NMS | PHP unpack + PHP NMS loop | `Detector::detect`; C++ NMS, source-pixel boxes |
| DB map → text-line quads | PHP threshold + 8-connected components | `Ocr::detectLines`; DB unclip and quad decode in C |
| ROI warp / crop | GD crop and upscale | `Ocr::recognize` quad warp in C |
| CTC decode | PHP greedy argmax over rows | `Ocr::recognize` CTC, blank/trailing-space charset layouts |
| Angle classification | Optional, hand-wired | `recognize` `classifierSession` option |

## What vision does not replace

- **EP and session lifecycle.** OpenVINO/CPU/CoreML/CUDA selection, session
  residency across a request pool, thread count, and `runAsync` stay on core.
- **Weights, labels and charset.** The ONNX files, the COCO class list and the
  PP-OCR dictionary are still supplied by the caller; vision ships no models.
- **Standalone head decoders.** The byte-level decoders remain exposed for custom
  pipelines: `Detector::decodeHead`, `Ocr::decodeDbHead`,
  `Ocr::decodeRecognitionHead`, `Embedder::vector`, and the other specialized
  heads. The session runners are a convenience layer over them.
- **GD / Imagick adapters.** `Image::fromGd` and `Image::fromImagick` are optional
  bridges; the native decoders do not require GD.

## Performance framing

The core example measured roughly 150 ms of PHP-side work per image on its box
(~103 ms GD decode/resize, ~29 ms PHP NMS, ~18 ms DB components and crops).
That PHP looping is the work the vision layer moves into C++; the EP and session
numbers (session create, warm inference, OpenVINO compile) are carried over
unchanged. This page adds no new benchmark: when timing a vision pipeline, use
the same method as the core example — `hrtime(true)` per stage, warm medians
over several repeats, and report the host CPU flags.

## Caveats

- The core extension **≥ 0.5.17** (ABI v1 C table) must be loaded; an older core
  without the C table is rejected by the runtime ABI check.
- Model contracts: YOLOv8/v10/v11 detection heads; PP-OCRv4/v5/v6 DB + CTC heads.
  Other exports need their own head decoder.
- One frame per call. Vision runners do not batch or queue; batching and async
  stay on core's `Session` API.
- Real model weights are not packaged; the acceptance PHPTs skip when the
  fixtures are absent.

## See also

- Core: [`EXAMPLE-OPENVINO-YOLO-OCR.md`](https://github.com/zydbkqf/ext-onnxruntime/blob/main/docs/EXAMPLE-OPENVINO-YOLO-OCR.md) — full GD + PHP pipeline and the measured CPU/OpenVINO timings
- Core: [EP-OPENVINO.md](https://github.com/zydbkqf/ext-onnxruntime/blob/main/docs/EP-OPENVINO.md) — plugin packaging, device names and options
- This README: [Detection heads](#detection-heads), [OCR](#ocr) and [Embedding heads](#embedding-heads)
