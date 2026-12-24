<?php declare(strict_types=1);

namespace OnnxRuntime\Vision;

use OnnxRuntime\Session;

/**
 * YOLO segmentation runner (prediction + prototype masks).
 */
final class Segmenter
{
    /**
     * Decode raw prediction and prototype heads into segmentation masks.
     *
     * @param array<int, int> $predShape
     * @param array<int, int> $protoShape
     * @param array<string, mixed>|null $options
     * @return array<int, array{
     *     classId: int,
     *     score: float,
     *     x1: float,
     *     y1: float,
     *     x2: float,
     *     y2: float,
     *     width: int,
     *     height: int,
     *     mask: string
     * }>
     */
    public static function segment(string $predBytes, array $predShape, string $protoBytes, array $protoShape, ?array $options = null): array
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    /**
     * Run segmentation through a loaded session.
     *
     * @param array<string, mixed>|null $options
     * @return array<int, array{
     *     classId: int,
     *     score: float,
     *     x1: float,
     *     y1: float,
     *     x2: float,
     *     y2: float,
     *     width: int,
     *     height: int,
     *     mask: string
     * }>
     */
    public static function segmentSession(Session $session, Image $image, ?array $options = null): array
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }
}
