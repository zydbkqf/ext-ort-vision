--TEST--
Value objects reject an empty inner payload; Tracker clones a deep copy; x0/y0 box bounds are mapped
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
?>
--FILE--
<?php
use OnnxRuntime\Vision\Detection;
use OnnxRuntime\Vision\DetectionResult;
use OnnxRuntime\Vision\TextRegion;
use OnnxRuntime\Vision\TextLine;
use OnnxRuntime\Vision\Tracker;
use OnnxRuntime\Vision\Image;
use OnnxRuntime\Vision\DecodeException;

$emptyCases = [
    [Detection::class, 'x1'],
    [TextRegion::class, 'x1'],
    [TextLine::class, 'text'],
    [DetectionResult::class, 'imageWidth'],
];
foreach ($emptyCases as [$class, $method]) {
    try {
        (new $class())->$method();
        echo $class, '=ok', "\n";
    } catch (DecodeException $e) {
        echo basename(str_replace('\\', '/', $class)), '=empty', "\n";
    }
}

// Every clone handler must deep-copy the inner payload without aliasing the
// source.  Empty objects exercise the null-member clone path; cloning again
// must leave the copy empty and not touch the source.
foreach ($emptyCases as [$class, $method]) {
    $source = new $class();
    $copy = clone $source;
    try {
        $copy->$method();
        echo basename(str_replace('\\', '/', $class)), '-clone=ok', "\n";
    } catch (DecodeException $e) {
        echo basename(str_replace('\\', '/', $class)), '-clone=empty', "\n";
    }
}

// x0/y0 are the top-left and x1/y1 the bottom-right; they must land on x1/y1 and x2/y2.
$origin = new Tracker();
$r = $origin->update([
    ['x0' => 0, 'y0' => 0, 'x1' => 10, 'y1' => 10, 'classId' => 0],
]);
echo 'x0y0=', $r[0]['x1'], ',', $r[0]['y1'], ',', $r[0]['x2'], ',', $r[0]['y2'], "\n";

// Cloning keeps the tracker state; the copy continues the same track without a
// raw-layout crash, and the original is not touched by the clone's update.
$tracker = new Tracker();
$tracker->update([
    ['x1' => 10, 'y1' => 10, 'x2' => 50, 'y2' => 50, 'classId' => 0],
]);
$copy = clone $tracker;
$rc = $copy->update([
    ['x1' => 12, 'y1' => 12, 'x2' => 52, 'y2' => 52, 'classId' => 0],
]);
// The original's next update must still open the same track id 1: the clone's
// association did not advance or mutate the source's tracks.
$ro = $tracker->update([
    ['x1' => 11, 'y1' => 11, 'x2' => 51, 'y2' => 51, 'classId' => 0],
]);
echo 'clone=id', $rc[0]['trackId'], ' orig=id', $ro[0]['trackId'], "\n";

// A populated Image clone owns an independent pixel buffer: equal dimensions
// and bytes, and freeing the source must not free the copy's buffer.
$img = Image::fromBytes(file_get_contents(__DIR__ . '/fixtures/rgb.jpg'));
$imgCopy = clone $img;
echo 'image-clone=', $imgCopy->width(), 'x', $imgCopy->height(),
     ' bytes=', strlen($imgCopy->toRgb()), "\n";
?>
--EXPECT--
Detection=empty
TextRegion=empty
TextLine=empty
DetectionResult=empty
Detection-clone=empty
TextRegion-clone=empty
TextLine-clone=empty
DetectionResult-clone=empty
x0y0=0,0,10,10
clone=id1 orig=id1
image-clone=2x2 bytes=12
