<?php declare(strict_types=1);

namespace OnnxRuntime\Vision;

use OnnxRuntime\Session;

/**
 * MoveNet pose keypoint detection runner.
 */
final class Pose
{
    /**
     * Decode a raw pose head into person detections.
     *
     * @param array<int, int> $shape
     * @param array<string, mixed>|null $options
     * @return array<int, array{x1: float, y1: float, x2: float, y2: float, score: float, keypoints: array<int, array{x: float, y: float, score: float, name: string}>}>
     */
    public static function detect(string $bytes, array $shape, ?array $options = null): array
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    /**
     * Detect poses through a loaded session.
     *
     * @param array<string, mixed>|null $options
     * @return array<int, array{x1: float, y1: float, x2: float, y2: float, score: float, keypoints: array<int, array{x: float, y: float, score: float, name: string}>}>
     */
    public static function detectSession(Session $session, Image $image, ?array $options = null): array
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }
}
