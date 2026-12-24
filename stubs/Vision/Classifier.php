<?php declare(strict_types=1);

namespace OnnxRuntime\Vision;

use OnnxRuntime\Session;

/**
 * Generic image classifier head runner.
 */
final class Classifier
{
    /**
     * Rank a raw score/logit vector best-first.
     *
     * @param array<int, int> $shape
     * @param array<int, string> $labels
     * @param array<string, mixed>|null $options
     * @return array<int, array{index: int, score: float, label: string}>
     */
    public static function classify(string $bytes, array $shape, array $labels, ?array $options = null): array
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    /**
     * Preprocess an image through the session and rank the classifier head.
     *
     * @param array<int, string> $labels
     * @param array<string, mixed>|null $options
     * @return array<int, array{index: int, score: float, label: string}>
     */
    public static function predict(Session $session, Image $image, array $labels, ?array $options = null): array
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }
}
