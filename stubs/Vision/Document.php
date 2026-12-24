<?php declare(strict_types=1);

namespace OnnxRuntime\Vision;

use OnnxRuntime\Session;

/**
 * Document layout / page boundary detector runner.
 */
final class Document
{
    /**
     * Decode a document quad detection head.
     *
     * @param array<int, int> $shape
     * @param array<string, mixed>|null $options
     * @return array<int, array{x1: float, y1: float, x2: float, y2: float, score: float, quad: array<int, array{x: float, y: float}>}>
     */
    public static function detectQuad(string $bytes, array $shape, ?array $options = null): array
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    /**
     * Decode a document mask head.
     *
     * @param array<int, int> $shape
     * @param array<string, mixed>|null $options
     * @return array<int, array{x1: float, y1: float, x2: float, y2: float, score: float, quad: array<int, array{x: float, y: float}>}>
     */
    public static function detectMask(string $bytes, array $shape, ?array $options = null): array
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    /**
     * Detect the document quad through a loaded session.
     *
     * @param array<string, mixed>|null $options
     * @return array<int, array{x1: float, y1: float, x2: float, y2: float, score: float, quad: array<int, array{x: float, y: float}>}>
     */
    public static function detectQuadSession(Session $session, Image $image, ?array $options = null): array
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    /**
     * Detect the document mask through a loaded session.
     *
     * @param array<string, mixed>|null $options
     * @return array<int, array{x1: float, y1: float, x2: float, y2: float, score: float, quad: array<int, array{x: float, y: float}>}>
     */
    public static function detectMaskSession(Session $session, Image $image, ?array $options = null): array
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }
}
