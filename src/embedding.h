/*
 * Image embedding head reduction: pool an output tensor into one float32
 * vector, optionally L2-normalized.  Pure C++ over plain arrays; no Zend
 * objects or ORT handles.
 */

#ifndef PHP_ORT_VISION_EMBEDDING_H
#define PHP_ORT_VISION_EMBEDDING_H

#include <cstdint>
#include <vector>

namespace ortv {

enum class EmbeddingPooling { None, Mean, Cls };

struct EmbeddingOptions {
    EmbeddingPooling pooling = EmbeddingPooling::None;
    /* L2-normalize the result so a dot product is a cosine similarity. */
    bool normalize = true;
    /* Expected vector length; 0 infers it from the pooled output.  A
     * mismatch rejects the head rather than truncating or padding. */
    int32_t dimensions = 0;
    /* Channel order for mean pooling on a 4-D-ish 3-D sample [C,H,W] vs
     * [H,W,C]. */
    bool nchw = true;
};

/*
 * Reduce `head` to one vector.  A leading batch axis is dropped when the
 * shape has more than one dimension.  Throws DecodeError on a non-finite
 * value, an unsupported rank for the pooling mode, a zero norm under
 * normalization, or a dimension mismatch against `options.dimensions`.
 */
std::vector<float> reduceEmbedding(const float *head,
                                  const std::vector<int64_t> &shape,
                                  const EmbeddingOptions &opts);

}  // namespace ortv

#endif  // PHP_ORT_VISION_EMBEDDING_H
