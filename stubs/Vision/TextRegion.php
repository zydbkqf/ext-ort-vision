<?php declare(strict_types=1);

namespace OnnxRuntime\Vision;

/**
 * Quadrilateral text region returned by OCR detection.
 */
final class TextRegion
{
    public function x1(): float
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    public function y1(): float
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    public function x2(): float
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    public function y2(): float
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    public function score(): float
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    /**
     * @return array<int, array{x: float, y: float}>
     */
    public function quad(): array
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }
}
