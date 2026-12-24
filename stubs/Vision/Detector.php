<?php declare(strict_types=1);

namespace OnnxRuntime\Vision;

use OnnxRuntime\Session;

/**
 * YOLO-family object detection head runner.
 */
final class Detector
{
    /**
     * Run detection over an image through a loaded session.
     *
     * @param array<string, mixed>|null $options NMS/preprocessing options.
     */
    public static function detect(Session $session, Image $image, ?array $options = null): DetectionResult
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    /**
     * @return array<string, mixed> Letterbox geometry for the image.
     */
    public static function letterboxInfo(Image $image, ?array $options = null): array
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    /**
     * Raw resize to an owned RGB byte buffer.
     */
    public static function resizeRgb(Image $image, ?int $width = null, ?int $height = null): string
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    /**
     * Decode a raw model head output into detections.
     *
     * @param array<int, int> $shape
     * @param array<string, mixed>|null $options
     * @return array<int, Detection>
     */
    public static function decodeHead(string $bytes, array $shape, ?array $options = null): array
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }
}
