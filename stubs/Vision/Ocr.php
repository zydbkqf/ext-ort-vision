<?php declare(strict_types=1);

namespace OnnxRuntime\Vision;

use OnnxRuntime\Session;

/**
 * OCR detection (DB) and recognition (CTC) head runners.
 */
final class Ocr
{
    /**
     * Decode a CTC recognition head into text and confidence score.
     *
     * @param array<int, int> $shape
     * @param array<int, string> $charset
     * @param array<string, mixed>|null $options
     * @return array{text: string, score: float}
     */
    public static function decodeRecognitionHead(string $bytes, array $shape, array $charset, ?array $options = null): array
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    /**
     * Decode a DB segmentation head into text regions.
     *
     * @param array<int, int> $shape
     * @param array<string, mixed>|null $options
     * @return array<int, TextRegion>
     */
    public static function decodeDbHead(string $bytes, array $shape, ?array $options = null): array
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    /**
     * Rank a raw classifier head (shared with OCR direction/angle classification).
     *
     * @param array<int, int> $shape
     * @param array<int, string> $labels
     * @param array<string, mixed>|null $options
     * @return array<int, array{index: int, score: float, label: string}>
     */
    public static function classifyHead(string $bytes, array $shape, array $labels, ?array $options = null): array
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    /**
     * Detect text lines through a loaded DB session.
     *
     * @param array<string, mixed>|null $options
     * @return array<int, TextRegion>
     */
    public static function detectLines(Session $session, Image $image, ?array $options = null): array
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    /**
     * Recognize the given regions through a loaded recognition session.
     *
     * @param array<int, string> $charset
     * @param array<int, TextRegion> $regions
     * @param array<string, mixed>|null $options
     * @return array<int, TextLine>
     */
    public static function recognize(Session $session, Image $image, array $charset, array $regions, ?array $options = null): array
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }
}
