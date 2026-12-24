<?php declare(strict_types=1);

namespace OnnxRuntime\Vision;

/**
 * Recognized text line with score, rotation and bounding region.
 */
final class TextLine
{
    public function text(): string
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    public function score(): float
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    public function rotation(): int
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    public function box(): TextRegion
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }
}
