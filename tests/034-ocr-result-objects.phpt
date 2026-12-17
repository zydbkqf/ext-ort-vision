--TEST--
OCR result surface: TextRegion and TextLine classes are registered with their accessors
--SKIPIF--
<?php
if (!extension_loaded('ort_vision')) die('skip ort_vision not loaded');
?>
--FILE--
<?php
use OnnxRuntime\Vision\TextLine;
use OnnxRuntime\Vision\TextRegion;

$region = new ReflectionClass(TextRegion::class);
echo 'region_final=', $region->isFinal() ? 'yes' : 'no', "\n";
foreach (['x1', 'y1', 'x2', 'y2', 'score', 'quad'] as $m) {
    echo 'region_has_', $m, '=', $region->hasMethod($m) ? 'yes' : 'no', "\n";
}

$line = new ReflectionClass(TextLine::class);
echo 'line_final=', $line->isFinal() ? 'yes' : 'no', "\n";
foreach (['text', 'score', 'rotation', 'box'] as $m) {
    echo 'line_has_', $m, '=', $line->hasMethod($m) ? 'yes' : 'no', "\n";
}
?>
--EXPECT--
region_final=yes
region_has_x1=yes
region_has_y1=yes
region_has_x2=yes
region_has_y2=yes
region_has_score=yes
region_has_quad=yes
line_final=yes
line_has_text=yes
line_has_score=yes
line_has_rotation=yes
line_has_box=yes
