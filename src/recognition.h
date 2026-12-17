/*
 * PaddleOCR / CRNN recognition head postprocess: CTC greedy decode over a
 * [1, T, C] or [T, C] probability/logit head.  Pure C++ over plain arrays;
 * no Zend objects or ORT handles.
 */

#ifndef PHP_ORT_VISION_RECOGNITION_H
#define PHP_ORT_VISION_RECOGNITION_H

#include <cstdint>
#include <string>
#include <vector>

namespace ortv {

struct Recognition {
    std::string text;
    float score = 0.0f;
};

struct CtcOptions {
    /* PaddleOCR layout puts the CTC blank at index 0; a dictionary that
     * places it elsewhere still maps correctly because the blank is skipped
     * by index, not by position. */
    int32_t blankIndex = 0;
    /* Set when the graph emits logits.  Argmax is unchanged; only `score`
     * differs.  PaddleOCR exports already emit probabilities, so the default
     * reads the raw maximum as the confidence. */
    bool softmax = false;
};

/*
 * Greedy CTC decode.  `steps` is the time axis T, `classes` the class axis C.
 * Two layouts are accepted: a plain CRNN [blank, ...charset] (C = charset + 1)
 * and the PaddleOCR/RapidOCR layout [blank, ...charset, " "] (C = charset + 2),
 * where the last index is decoded as a space.  Repeats of the same class are
 * collapsed before the blank is removed, so "a a blank a" reads "aa".
 * Throws DecodeError on a non-finite value, an empty axis, a class/charset
 * mismatch, an out-of-range blankIndex, or a class id with no charset entry.
 */
Recognition decodeCtc(const float *head, int64_t steps, int64_t classes,
                      const std::vector<std::string> &charset,
                      const CtcOptions &opts);

}  // namespace ortv

#endif  // PHP_ORT_VISION_RECOGNITION_H
