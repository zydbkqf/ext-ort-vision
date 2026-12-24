<?php declare(strict_types=1);

namespace OnnxRuntime\Vision;

use OnnxRuntime\Session;

/**
 * Image embedding head runner.
 */
final class Embedder
{
    /**
     * Project a raw feature vector to an embedding.
     *
     * @param array<int, int> $shape
     * @param array<string, mixed>|null $options
     * @return array<int, float>
     */
    public static function vector(string $bytes, array $shape, ?array $options = null): array
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    /**
     * Embed a single image through a loaded session.
     *
     * @param array<string, mixed>|null $options
     * @return array<int, float>
     */
    public static function embed(Session $session, Image $image, ?array $options = null): array
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    /**
     * Embed a batch of images through a loaded session.
     *
     * @param array<int, Image> $images
     * @param array<string, mixed>|null $options
     * @return array<int, array<int, float>>
     */
    public static function embedImages(Session $session, array $images, ?array $options = null): array
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }
}
