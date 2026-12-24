# PHP ONNX Runtime Vision Extension (`ort_vision`)

A Zend C++ satellite extension that sits on top of the
[`ext-onnxruntime`](https://github.com/zydbkqf/ext-onnxruntime) core extension. It
decodes JPEG/PNG/WebP/GIF/AVIF images into an owned RGB buffer, applies letterbox resize and
NCHW normalisation, runs inference through the core ABI, and decodes the YOLO
head with class-aware NMS and inverse letterbox coordinate mapping. It does not
link against ORT or the core extension directly: the versioned core C ABI is
resolved at runtime, so a missing or incompatible core degrades to a clear error
instead of failing at load time.

## Requirements

- PHP **8.0 – 8.6**; PHP 8.7 and newer are not claimed until their
  Zend ABI is verified. The extension builds against both ZTS and NTS headers;
  its adapter caches are per-thread (`thread_local`). The push/PR CI matrix runs
  Linux and macOS on NTS 8.6 (full PHPT against the released core ABI
  baseline), a build-only 8.0–8.5 compat matrix, and a core-HEAD advisory job.
  The `release-windows` workflow builds NTS and ZTS x64 PIE zips for PHP
  8.0–8.6 when a release is published.
- `phpize` / `php-config` from the same PHP installation that will load the
  module.
- A C++17 compiler (Apple clang on macOS; g++/clang++ on Linux).
- The `ext-onnxruntime` core extension **≥ 0.5.18** (ABI v1 C table) loaded in the
  same PHP process; the vision module consumes its public ABI header at build
  time but does not link its binary. Older core releases without the C table
  are rejected by the runtime ABI check. The core installs through PIE or from
  the prebuilt GitHub release ZIP; it is not published on PECL.
- System decode libraries located through `pkg-config`:

  | Library | pkg-config | Minimum | Purpose |
  | --- | --- | --- | --- |
  | libjpeg-turbo (or a compatible IJG libjpeg) | `libjpeg` | libjpeg-turbo 2.x / IJG 8 | JPEG decode |
  | libpng | `libpng` | 1.6 | PNG decode |
  | zlib | system / libpng dependency | 1.2 | PNG inflate |
  | libwebp *(optional)* | `libwebp` | 1.0 | static WebP decode (animated WebP rejected); omitted builds compile the codec out |
  | giflib *(optional)* | none (common-prefix probe) | 5.x / 6.x | GIF decode; omitted builds compile the codec out |
  | libavif *(optional)* | `libavif` | 1.0 | AVIF decode (with an AV1 decoder such as dav1d); omitted builds compile the codec out |

  Install examples:

  - macOS (Homebrew): `brew install jpeg-turbo libpng pkg-config webp giflib libavif`
  - Debian/Ubuntu: `sudo apt-get install pkg-config libjpeg-turbo8-dev libpng-dev zlib1g-dev libwebp-dev libgif-dev libavif-dev`
  - Fedora/RHEL: `sudo dnf install pkg-config libjpeg-turbo-devel libpng-devel zlib-devel libwebp-devel giflib-devel libavif-devel`

The GD adapter (`Image::fromGd`) needs the PHP **GD** extension loaded at
runtime; it is resolved lazily and reports unavailable otherwise. GD is never a
precondition for the JPEG/PNG self-decode path. The adapter reads PHP bundled
GD internals, so it is compiled only when the bundled GD development header
(`ext/gd/libgd/gd.h`) is present; otherwise a stub is built and `fromGd` reports
unavailable.

The Imagick adapter (`Image::fromImagick`, `Image::imagickAvailable()`) likewise
resolves the loaded **imagick** module lazily. It does not link ImageMagick
internals: it asks the `Imagick` object for its encoded blob through the public
method surface and decodes those bytes with the built-in decoders, so the source
image must be in a supported format (JPEG, PNG, WebP, GIF, AVIF). GMagick is not
supported (the PECL extension is unmaintained).

Animated GIF and AVIF containers decode their **first frame only**; no frame
sequence is exposed and there is no multi-frame accessor. Animated WebP is
rejected: the simple WebP decoder handles still images only.

Compiled-out backends expose a probe before decoding: `Image::webpAvailable()`,
`Image::gifAvailable()`, `Image::avifAvailable()`, `Image::gdAvailable()` and
`Image::imagickAvailable()`.

## Build

```sh
phpize
./configure --with-webp --with-gif --with-avif   # omit any flag to build that codec out
make -j"$(nproc)"
```

`--with-webp[=DIR]`, `--with-gif[=DIR]` and `--with-avif[=DIR]` follow the same
three-state model as the core extension: `=DIR` points at a SDK root, a bare
option searches the system package (giflib has no pkg-config file, so common
prefixes are probed directly), and omitting it compiles the codec out (a stub
reports unavailable at runtime). JPEG/PNG remain required.

The core public header is taken from the sibling core checkout
(`../ext-onnxruntime/include`) when it has not been installed into the PHP
include tree. Install the built `modules/ort_vision.so` into the `extension_dir`
of the matching PHP build and load it after the core extension.

On Windows the php-sdk toolchain uses `config.w32` instead of phpize: run
`buildconf`, `configure --with-webp --with-gif --with-avif` (omit a flag to
compile that codec out), then `nmake`. The required libjpeg-turbo, libpng and
zlib come from the PHP SDK deps; optional codecs take `--with-webp=DIR` and
friends the same way as the POSIX build.

## Usage

Load the ONNX model through the core extension, decode an image blob, and run
detection through `Detector`:

```php
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\Detector;

$session = new Session('/path/to/yolo11n.onnx');
$image = Image::fromBytes(file_get_contents('/path/to/photo.jpg'));

$result = Detector::detect($session, $image, ['conf' => 0.25, 'iou' => 0.45]);

foreach ($result->detections() as $d) {
    printf(
        "box=(%.1f, %.1f, %.1f, %.1f) score=%.3f class=%d (%s)\n",
        $d->x1(), $d->y1(), $d->x2(), $d->y2(),
        $d->score(), $d->classId(), $d->className(),
    );
}
```

`Image` also accepts a GD image (`Image::fromGd`), an Imagick object
(`Image::fromImagick`), or a stream resource (`Image::fromStream`). The same
`$session` can be reused across images. Other heads (`Classifier`, `Ocr`,
`Segmenter`, ...) expose the core model and result contracts described below.

## Testing

```sh
bash tests/run-tests.sh          # PHPT suite (core ABI + YOLO model gate)
bash tests/run-sanitizers.sh      # native ASan/UBSan decode + resize stress
```

The sanitizer runner links the Zend-free decoder and resampler directly (no PHP
module loaded) and repeats corrupt JPEG/PNG inputs through the library longjmp
error path. On macOS only ASan/UBSan are available; the leak gate runs on Linux
ASan+LSan.

## Preprocessing compatibility

The letterbox step keeps the source aspect ratio, centres the padding and maps
the detections back through the same scale and padding (the geometry and output
coordinates are exact). The resize follows OpenCV's 8-bit `INTER_LINEAR`
separable fixed-point bilinear pipeline: a half-pixel mapping, 11-bit fixed
coefficients, a horizontal `uchar -> int` intermediate pass and a vertical
`int -> uchar` fixed-point cast. `tests/020-resize-linear.phpt` compares the
output byte-for-byte against committed OpenCV reference fixtures.

The resampler keeps only a rolling two-row cache of the horizontal pass, so
intermediate memory scales with the target width rather than the source height.
The committed fixtures cover smooth ramps, blocks, deterministic noise,
checkerboards, degenerate one-row/one-column sources, upsampling and half-integer
coefficient placements, all matched bit-exactly. On larger high-frequency
downsampling a channel may still differ by up to 1 LSB at a rounding boundary;
that residual is not locked by the strict fixtures.

`Detector::resizeRgb` (alongside `letterboxInfo` and `decodeHead`) is an
advanced, decomposed hook: it exposes a raw resize to an owned RGB byte buffer
for composition and test verification, rather than the end-to-end detection
path. The primary entry point remains `Detector::detect`.

### Detection heads

`decodeHead` / `detect` accept YOLOv8/v11 raw heads in either channel-first
`[1, 4+nc, anchors]` (Ultralytics default) or a candidate-first transposed
`[1, anchors, 4+nc]` layout; the `classes` option pins the channel axis.
YOLOv10 NMS-free / end-to-end heads emit `[1, N, 6]` rows of
`(x0, y0, x1, y1, score, classId)`; pass `'endToEnd' => true`, and rows are
kept as final detections — sorted by score and capped, not suppressed a second
time.

### Classification heads

`Classifier::classify(bytes, shape, labels, options)` ranks a `[N]` or
`[1,N]` score/logit vector best-first, returning an array of
`{index, score, label}` rows; ties go to the lower index. Options:
`softmax` (true), `topK` (1; clamped to the label table size). This is the
generic image classifier; the OCR angle classifier stays on `Ocr::classifyHead`.

`Classifier::predict(session, image, labels, options)` runs the frame through a
generic classifier session: the shorter edge is resized to `shortest` (default
256) keeping the aspect ratio, then center-cropped to `width`/`height` (default
224); set `shortest` to 0 to stretch directly instead. Normalization follows
`scale` (1/255; empty `mean`/`std` are 0/1, three-entry arrays), then the result
is ranked through the same `softmax`/`topK` options. Returns the same
`{index, score, label}` rows as `classify`.

### Embedding heads

`Embedder::vector(bytes, shape, options)` reduces a raw float32 output to one
vector, returning `{dimensions, data:[float]}`. Options: `pooling` (`none` /
`mean` / `cls`, `none`), `normalize` (true; L2), `dimensions` (0 infers the
length; a mismatch rejects the head), `layout` (`nchw` / `nhwc` for spatial mean
pooling). `mean` averages token or spatial axes; `cls` keeps the first token
row. A zero norm under normalization, a non-finite value, or an unsupported
rank for the pooling mode is rejected.

`Embedder::embed(session, image, options)` runs the whole frame through a
generic image-to-vector model: the frame is stretched to the model input
(`width`/`height`, default 224), normalized (`scale` 1/255; empty `mean`/`std`
are 0/1 and can be overridden with three-entry arrays), passed to the session,
then pooled through the same embedding options. It returns
`{dimensions, data:[float]}`.

### Face recognition

`Face::recognize(session, image, faces, options)` produces one ArcFace-style
embedding per face. Each entry carries either `landmarks` — five points ordered
left eye, right eye, nose, left mouth corner, right mouth corner — or named
`keypoints`, or a `box` (`x0/y0/x1/y1`, `x1/y1/x2/y2`, or `x/y/width/height`).
The five landmarks are mapped onto the 112×112 template by a least-squares
similarity and inverse-warped to the model input; a box-only region falls back
to canonical proportions and cannot undo in-plane rotation. Named BlazeFace
keypoints derive the five points: the eye order is corrected by handedness, and
the mouth centre is split into two corners along the eye axis (half width 0.41
of the eye distance); ear points are dropped. When the expected points are
missing or the eyes are too close, the derivation falls back to the box. The
aligned crop runs the session, then its head is pooled through the embedding
options. Options: `width`/`height` (112), `scale` (1/255), `mean`/`std`
(0.5×3), and the embedding `pooling`/`normalize`/`dimensions`/`layout`. Each
returned row carries `{dimensions, data}`, plus the echoed `score` and `box`
when present. A `Face::detect` row can be handed over directly.

### Specialized heads

All entries are static and decode a raw float32 head through an optional letterbox
geometry (`imageW/imageH/scale/padX/padY`, plus `modelW/modelH` where the head
needs the input size); coordinates come back in source pixels.

- `Document::detectQuad(bytes, shape, options)` — direct four-corner regressor,
  shapes `[8]`, `[1,8]`, `[4,2]`, `[1,4,2]`, `[1,1,4,2]` ordered TL, TR, BR, BL.
  Returns `{x1,y1,x2,y2,score,quad:[{x,y}×4]}` or an empty array. Options:
  `normalized` (true), `score` (1.0), `modelW/modelH` (128).
- `Document::detectMask(bytes, shape, options)` — boundary quad from a mask
  `[H,W]`, `[1,H,W]`, `[1,1,H,W]`, `[1,C,H,W]` (channel 0). Options: `threshold`
  (0.5), `minSize` (64), `activation` (`auto`/`none`/`sigmoid`), `region`
  (`all`/`largest`).
- `Face::detect(regressors, regShape, classifiers, clsShape, options)` — BlazeFace
  short-range decoder, `[1,896,16]` regressors and `[1,896,1]` confidence; a head
  whose maximum exceeds 1 is sigmoid-activated. Returns rows with a box and six
  landmarks (`left_eye`, `right_eye`, `nose`, `mouth`, `left_ear`, `right_ear`).
  Options: `scoreThreshold` (0.5), `iouThreshold` (0.45), `maxDetections` (100).
- `Pose::detect(bytes, shape, options)` — MoveNet single-person decoder,
  `[1,1,17,3]` or `[1,17,3]` rows of `(y, x, score)` in COCO order. Returns at
  most one row with a box and 17 joints; empty when mean visibility is below
  `personThreshold`. Options: `normalized` (true), `keypointThreshold` (0.2),
  `personThreshold` (0.3), `modelW/modelH` (192).
- `Segmenter::segment(predictions, predShape, prototypes, protoShape, options)` —
  YOLOv8-seg decoder; predictions `[1, 4+classes+32, anchors]` or transposed,
  prototypes `[1,32,h,w]` or `[1,h,w,32]`. Each kept instance carries a cropped
  uint8 mask (255 inside, 0 outside) plus `width/height`. Options: `scoreThreshold`
  (0.25), `iouThreshold` (0.45), `maskThreshold` (0.5), `maxDetections` (100),
  `maxMaskExtent` (512).

### OCR

The `Ocr` class mirrors the two-stage PaddleOCR / CRNN split: a DB text-line
detector and a CTC recognizer. It targets PP-OCRv4/v5/v6 and RapidOCR weights;
all three share the same DB `[1,1,H,W]` head and the CTC `[1,T,C]` head with
the `C = charset + 2` blank/trailing-space layout (v6 ships no angle
classifier). The pure head decoders take raw float32 bytes and a shape,
so they can be composed without an ORT session:

- `Ocr::decodeDbHead(bytes, shape, options)` — binarize a `[1,1,H,W]` or
  `[1,H,W]` probability map into ordered quads, mapped back through the
  letterbox geometry. Options: `conf` (0.3), `unclipRatio` (1.5), `minSize` (3),
  `maxDet` (300), `imageW/imageH/scale/padX/padY`.
- `Ocr::decodeRecognitionHead(bytes, shape, charset, options)` — greedy CTC over
  a `[1,T,C]` or `[T,C]` head. Two layouts are accepted: a plain CRNN
  `[blank, ...charset]` (`C = charset.size() + 1`) and the PaddleOCR/RapidOCR
  layout `[blank, ...charset, " "]` (`C = charset.size() + 2`, last index decoded
  as a space). Options: `blankIndex` (0), `softmax` (false). Charset entries are
  used verbatim; strip line endings when loading from a dict file.
- `Ocr::classifyHead(bytes, shape, labels, options)` — argmax top-1 over a
  `[N]` or `[1,N]` score/logit vector; returns `{index, score, label}`. Options:
  `softmax` (true).

The session orchestration drives a loaded core session through the same bridge
as `Detector::detect`:

- `Ocr::detectLines(session, image, options)` — letterbox to the DB model size,
  run the session, decode regions into `TextRegion[]` (`x1/y1/x2/y2`, `score`,
  `quad` of four `{x,y}` points). Options: `modelW/modelH` (must match the
  export; defaults 640), `pad`, plus the DB options above.
- `Face::detectFaces(session, image, options)` — letterbox to 128×128, run the
  BlazeFace session, pair the `[1,896,16]` regressor with the `[1,896,1]`
  classifier (matched by last axis, falling back to output order), and return the
  same rows as the raw `Face::detect` decoder. Options: `modelW/modelH` (128),
  `pad`, `scoreThreshold`, `iouThreshold`, `maxDetections`.
- `Ocr::recognize(session, image, charset, regions, options)` — warp each
  region's quad into a horizontal strip, run the recognizer, and return
  `TextLine[]` (`text`, `score`, `rotation`, `box` where `box` is a
  `TextRegion`). `regions` accepts `TextRegion` objects or arrays with a
  `quad` of four `{x,y}` points or `x1/y1/x2/y2` bounds. A strip whose
  aspect-ratio width would exceed `maxWidth` is split into horizontal
  sub-quads, recognized in order, and the texts are joined. Options: `height`
  (48), `width` (0 = dynamic), `minWidth` (320), `maxWidth` (4096),
  `blankIndex`, `softmax`, `scale` (1/255), `mean`/`std` (0.5), `minScore`
  (0 = keep every line; drop a line whose CTC average confidence is below it).
  An optional second angle session is enabled with `classifierSession` +
  `classifierLabels` (`["0","180"]`), `classifierWidth` (196),
  `classifierHeight` (48), `classifierSoftmax`, `classifierMinScore` (default
  0 = flip to 180 on argmax 1; raise it to flip only when class 1's score
  reaches the threshold. The 0 default is provisional: no inverted-text
  positive sample has been scored yet, so a conservative non-zero gate awaits
  calibration on real 180° lines), `classifierMinSize` (0 = no size guard;
  skip the angle session for a strip whose smaller source-pixel edge is below
  it, so tiny fragments are not flipped on an unreadable sliver); index 1
  rotates the quad 180° and reports `rotation: 180`.
  Model weights are not packaged.

The backlog specialized heads also expose session runners mirroring the byte
decoders; each letterboxes the frame, runs the session, and returns the same row
shape as the corresponding raw head:

- `Document::detectQuadSession(session, image, options)` — corner regressor
  session; same row as `Document::detectQuad`. Options: `modelW/modelH` (128),
  `pad`, `normalized`, `score`.
- `Document::detectMaskSession(session, image, options)` — boundary mask
  session; same row as `Document::detectMask`. Options: `modelW/modelH` (128),
  `pad`, `threshold`, `minSize`, `activation`, `region`.
- `Pose::detectSession(session, image, options)` — MoveNet session; same rows
  as `Pose::detect`. Options: `modelW/modelH` (192), `pad`, `normalized`,
  `keypointThreshold`, `personThreshold`.
- `Segmenter::segmentSession(session, image, options)` — YOLOv8-seg session,
  pairing the predictions and prototype outputs; same rows as
  `Segmenter::segment`. Options: `modelW/modelH` (640), `pad`, plus the
  segmenter thresholds.

A worked YOLO11 + PP-OCRv4 pipeline, written both against raw core sessions and
through these runners side by side, is in
[`docs/EXAMPLE-CORE-VS-VISION-YOLO-OCR.md`](docs/EXAMPLE-CORE-VS-VISION-YOLO-OCR.md).

## Platforms

| Platform | Status |
| --- | --- |
| Linux x86_64 / arm64 | Source build supported; system libjpeg/libpng/zlib required |
| macOS arm64 / x86_64 | Source build supported; Homebrew or system decode libraries |
| Windows | Source build via `config.w32` under the php-sdk / nmake toolchain
  (libjpeg-turbo, libpng, zlib required; `--with-webp`, `--with-gif`,
  `--with-avif` optional). The advisory push/PR job compiles and links on
  windows-2025 (NTS); the `release-windows` workflow uploads NTS and ZTS x64
  PIE zips per PHP 8.0–8.6 to the GitHub release. |

## Distribution and runtime dependencies

A source-built module links **dynamically** against the system `libjpeg`,
`libpng16`, `zlib`, and (when built with the matching flag) `libwebp`, `libgif`
and `libavif`. On a source install those shared libraries must be present at
runtime alongside the module.

Prebuilt/binary packages must either:

- bundle the required decode libraries into the package and set an appropriate
  rpath / library search path, or
- declare them as platform runtime dependencies (for example the matching
  `libjpeg-turbo`, `libpng`, `zlib`, `libwebp`, `libgif` and `libavif` system
  packages) so the package manager installs them.

The module itself does not embed or redistribute libjpeg-turbo, libpng, zlib,
libwebp, giflib, libavif, ORT, or any model weights.

## What is not packaged

- The real model weights and photo samples are gitignored fixtures: the YOLOv11n
  ONNX, the YOLOv8n-seg ONNX, the AGPL-licensed natural-photo sample, and the
  PP-OCRv4/v5/v6 ONNX + dictionaries. The end-to-end PHPTs skip when they are
  absent; `tests/fetch-model-fixtures.sh` fetches them from fixed trusted sources
  (raw GitHub / jsDelivr / HuggingFace mirror / RapidOCR ModelScope registry)
  and verifies their SHA-256 checksums instead of shipping them in the release
  tarball. The source registry and per-file hashes are listed in
  `tests/fixtures/README.md`.
- Development scratch files, benchmarks and local tooling are not part of the
  PECL package.
