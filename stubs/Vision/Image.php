<?php declare(strict_types=1);

namespace OnnxRuntime\Vision;

/**
 * Decoded image held as an owned RGB byte buffer. Obtained through a static
 * factory; GD and Imagick inputs are resolved lazily.
 */
final class Image
{
    /**
     * Decode an encoded JPEG/PNG/WebP/GIF/AVIF blob.
     */
    public static function fromBytes(string $data): Image
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    /**
     * @param mixed $stream Stream resource holding encoded image bytes.
     */
    public static function fromStream(mixed $stream): Image
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    /**
     * @param mixed $gdImage PHP GD image resource/object.
     */
    public static function fromGd(mixed $gdImage): Image
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    /**
     * @param mixed $imagick Imagick object.
     */
    public static function fromImagick(mixed $imagick): Image
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    public function width(): int
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    public function height(): int
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    public function channels(): int
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    /**
     * Raw interleaved RGB byte buffer.
     */
    public function toRgb(): string
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    public static function gdAvailable(): bool
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    public static function imagickAvailable(): bool
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    public static function gifAvailable(): bool
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    public static function avifAvailable(): bool
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }

    public static function webpAvailable(): bool
    {
        throw new \Error('Extension "ort_vision" is not loaded.');
    }
}
