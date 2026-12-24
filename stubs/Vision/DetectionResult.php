<?php declare(strict_types=1);

namespace OnnxRuntime\Vision;

/**
 * Result of a detection run, with source/model geometry and the detection list.
 */
final class DetectionResult
{
    public function imageWidth(): int
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    public function imageHeight(): int
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    public function modelWidth(): int
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    public function modelHeight(): int
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    /**
     * @return array<int, Detection>
     */
    public function detections(): array
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }
}
