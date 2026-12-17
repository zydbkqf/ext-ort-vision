--TEST--
Face: BlazeFace decoder rows feed straight into recognize (detect -> recognize chain)
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!file_exists(__DIR__ . '/fixtures/embed_mean.onnx')) die('skip contract model missing');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\Face;

$anchors = 896;
$stride = 16;
$reg = array_fill(0, $anchors * $stride, 0.0);
$cls = array_fill(0, $anchors, 0.1);

// Anchor 0 (16x16 layer, center 4,4): a 40x40 box with six keypoint offsets.
$reg[0 * $stride + 2] = 40.0; // width
$reg[0 * $stride + 3] = 40.0; // height
$reg[0 * $stride + 4] = -2.0; // left_eye x
$reg[0 * $stride + 5] = -1.0; // left_eye y
$reg[0 * $stride + 6] = 2.0; // right_eye x
$reg[0 * $stride + 7] = -1.0; // right_eye y
$reg[0 * $stride + 8] = 0.0; // nose x
$reg[0 * $stride + 9] = 1.0; // nose y
$reg[0 * $stride + 10] = 0.0; // mouth x
$reg[0 * $stride + 11] = 3.0; // mouth y
$cls[0] = 0.9;

$faces = Face::detect(
    pack('f*', ...$reg), [1, $anchors, $stride],
    pack('f*', ...$cls), [1, $anchors, 1],
    ['imageW' => 2, 'imageH' => 2, 'scale' => 1.0]
);
echo 'detect-count=', count($faces), "\n";
$f = $faces[0];
echo 'keypoints=', count($f['keypoints']), "\n";
echo 'detect-box=', round($f['x1']), ',', round($f['y1']), ',', round($f['x2']), ',', round($f['y2']), "\n";

$session = new Session(__DIR__ . '/fixtures/embed_mean.onnx');
$image = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/rgb.jpg'));
$rows = Face::recognize($session, $image, $faces, [
    'width' => 112,
    'height' => 112,
    'pooling' => 'mean',
    'layout' => 'nchw',
]);
echo 'recognize-count=', count($rows), "\n";
$row = $rows[0];
echo 'dim=', $row['dimensions'], "\n";
$finite = true;
foreach ($row['data'] as $v) {
    if (!is_finite($v)) { $finite = false; }
}
echo 'finite=', $finite ? 'yes' : 'no', "\n";
echo 'box=', round($row['box']['x0']), ',', round($row['box']['y0']), ',',
     round($row['box']['x1']), ',', round($row['box']['y1']), "\n";
?>
--EXPECT--
detect-count=1
keypoints=6
detect-box=0,0,2,2
recognize-count=1
dim=3
finite=yes
box=0,0,2,2
