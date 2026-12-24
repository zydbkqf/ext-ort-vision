<?php declare(strict_types=1);

namespace OnnxRuntime\Vision;

/**
 * Frame-to-frame detection tracker (SORT-style).
 */
final class Tracker
{
    /**
     * @param array<string, mixed>|null $options Tracker parameters.
     */
    public function __construct(?array $options = null)
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    /**
     * Feed the current frame's detections and return tracked boxes.
     *
     * @param array<int, array<string, mixed>> $detections
     * @return array<int, array{
     *     trackId: int,
     *     x1: float,
     *     y1: float,
     *     x2: float,
     *     y2: float,
     *     score: float,
     *     classId: int,
     *     className: string,
     *     age: int,
     *     hits: int
     * }>
     */
    public function update(array $detections): array
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }
}
