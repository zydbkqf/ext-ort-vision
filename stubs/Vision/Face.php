<?php declare(strict_types=1);

namespace OnnxRuntime\Vision;

use OnnxRuntime\Session;

/**
 * BlazeFace detection and face recognition runner.
 */
final class Face
{
    /**
     * Decode raw regressor/classifier heads into face detections.
     *
     * @param array<int, int> $regShape
     * @param array<int, int> $clsShape
     * @param array<string, mixed>|null $options
     * @return array<int, array{x1: float, y1: float, x2: float, y2: float, score: float, keypoints: array<int, array{x: float, y: float, score: float, name: string}>}>
     */
    public static function detect(string $regBytes, array $regShape, string $clsBytes, array $clsShape, ?array $options = null): array
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    /**
     * Detect faces through a loaded session.
     *
     * @param array<string, mixed>|null $options
     * @return array<int, array{x1: float, y1: float, x2: float, y2: float, score: float, keypoints: array<int, array{x: float, y: float, score: float, name: string}>}>
     */
    public static function detectFaces(Session $session, Image $image, ?array $options = null): array
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    /**
     * Align and embed the given faces.
     *
     * @param array<int, array<string, mixed>> $faces
     * @param array<string, mixed>|null $options
     * @return array<int, array<int, float>>
     */
    public static function recognize(Session $session, Image $image, array $faces, ?array $options = null): array
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }
}
