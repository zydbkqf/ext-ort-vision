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
    /* Apply a max-subtracted softmax to logits before argmax.  Set false when
     * the graph already bakes probabilities into the output. */
    bool softmax = true;
};

/*
 * Argmax top-1 over `count` scores.  `count` must equal `labels.size()`;
 * ties go to the lower index for a stable answer.  Throws DecodeError on a
 * non-finite score, an empty label table, or a label/score count mismatch.
 */
Classification classifyTop(const float *head, int64_t count,
                          const std::vector<std::string> &labels,
                          const ClassifyOptions &opts);

}  // namespace ortv

#endif  // PHP_ORT_VISION_CLASSIFY_H
