--TEST--
ImageEmbedder head: none/mean/cls pooling over 1-D, 2-D and 3-D heads, L2 normalization and validation
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
?>
--FILE--
<?php
use OnnxRuntime\Vision\Embedder;

function show(array $r): string {
    return $r['dimensions'] . ':' .
        implode(',', array_map(fn($x) => round($x, 6), $r['data']));
}

// none pooling, [2], L2-normalized: [3, 4] -> [0.6, 0.8].
$none = Embedder::vector(pack('f*', 3, 4), [2], ['pooling' => 'none', 'normalize' => true]);
echo 'none=', show($none), "\n";

// mean over [1, 2, 2]: two tokens averaged per channel -> [2, 3], raw.
$mean2 = Embedder::vector(pack('f*', 1, 2, 3, 4), [1, 2, 2],
    ['pooling' => 'mean', 'normalize' => false]);
echo 'mean2=', show($mean2), "\n";

// cls keeps the first token row -> [1, 2], raw.
$cls = Embedder::vector(pack('f*', 1, 2, 3, 4), [1, 2, 2],
    ['pooling' => 'cls', 'normalize' => false]);
echo 'cls=', show($cls), "\n";

// mean over NCHW [1, 2, 2, 1]: channel 0 spatial mean 2, channel 1 spatial mean 6.
$mean3 = Embedder::vector(pack('f*', 1, 3, 5, 7), [1, 2, 2, 1],
    ['pooling' => 'mean', 'normalize' => false, 'layout' => 'nchw']);
echo 'mean3=', show($mean3), "\n";

// mean over NHWC [1, 2, 1, 2]: same channels averaged over two spatial pixels.
$meanNhwc = Embedder::vector(pack('f*', 1, 5, 3, 7), [1, 2, 1, 2],
    ['pooling' => 'mean', 'normalize' => false, 'layout' => 'nhwc']);
echo 'meanNhwc=', show($meanNhwc), "\n";

// Zero norm cannot be normalized.
try {
    Embedder::vector(pack('f*', 0, 0), [2], ['normalize' => true]);
    echo 'zero=ok';
} catch (Throwable $e) {
    echo 'zero=err';
}
echo "\n";

// Declared dimensions mismatch is rejected.
try {
    Embedder::vector(pack('f*', 1, 2), [2], ['dimensions' => 3]);
    echo 'dim=ok';
} catch (Throwable $e) {
    echo 'dim=err';
}
echo "\n";

// A non-finite value is rejected.
try {
    Embedder::vector(pack('f*', NAN, 2), [2], ['normalize' => false]);
    echo 'finite=ok';
} catch (Throwable $e) {
    echo 'finite=err';
}
?>
--EXPECT--
none=2:0.6,0.8
mean2=2:2,3
cls=2:1,2
mean3=2:2,6
meanNhwc=2:2,6
zero=err
dim=err
finite=err
