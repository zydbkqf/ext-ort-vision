/*
 * Generic classifier head decoder: argmax over a [N] or [1, N] float32
 * score/logit vector.  Used by the optional OCR angle (0/180) classifier.
 * Pure C++ over plain arrays; no Zend objects or ORT handles.
 */

#ifndef PHP_ORT_VISION_CLASSIFY_H
#define PHP_ORT_VISION_CLASSIFY_H

#include <cstdint>
#include <string>
#include <vector>

namespace ortv {

struct Classification {
    int32_t index = -1;
    float score = 0.0f;
};

struct ClassifyOptions {
    /* Apply a max-subtracted softmax to logits before ranking.  Set false when
     * the graph already bakes probabilities into the output. */
    bool softmax = true;
    /* Rows kept, best first; clamped to [1, count]. */
    int32_t topK = 1;
};

/*
 * Rank `count` scores best-first; ties go to the lower index.  `count` must
 * equal `labels.size()`.  Throws DecodeError on a non-finite score, an empty
 * label table, or a label/score count mismatch.
 */
std::vector<Classification> classifyTopK(const float *head, int64_t count,
                                       const std::vector<std::string> &labels,
                                       const ClassifyOptions &opts);

/* Top-1 wrapper over classifyTopK. */
Classification classifyTop(const float *head, int64_t count,
                          const std::vector<std::string> &labels,
                          const ClassifyOptions &opts);

}  // namespace ortv

#endif  // PHP_ORT_VISION_CLASSIFY_H
