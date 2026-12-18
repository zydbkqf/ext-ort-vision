/*
 * Cross-frame detection association.  A stateful greedy tracker matches each
 * frame's detections to existing tracks by box IoU, keeps stable track IDs,
 * ages out tracks that miss too many frames, and opens a new track for an
 * unmatched detection.  Pure C++ over plain structs; no ORT or Zend dependency.
 */

#ifndef PHP_ORT_VISION_TRACKER_H
#define PHP_ORT_VISION_TRACKER_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "vision_error.h"

namespace ortv {

struct TrackedBox {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float score = 0.0f;
    int32_t classId = 0;
    std::string className;
};

struct TrackResult {
    uint32_t trackId = 0;
    TrackedBox box;
    int32_t age = 0;
    int32_t hits = 0;
};

struct TrackerOptions {
    /* Minimum IoU for a detection to match an existing track. */
    float iouThreshold = 0.3f;
    /* Consecutive misses after which a track is dropped. */
    int32_t maxAge = 2;
    /* Only match detections to tracks carrying the same classId.  Set false to
     * allow cross-class association. */
    bool requireSameClass = true;
};

class Tracker {
public:
    explicit Tracker(TrackerOptions opts = {}) : opts_(opts) {}

    /*
     * Associate `detections` to the current tracks and return one result per
     * detection, carrying the matched (or newly assigned) track ID.  Tracks
     * that miss this frame age by one; those older than `maxAge` are dropped.
     */
    std::vector<TrackResult> update(const std::vector<TrackedBox> &detections) {
        const int32_t n = static_cast<int32_t>(detections.size());
        const int32_t m = static_cast<int32_t>(tracks_.size());

        std::vector<bool> detUsed(n, false);
        std::vector<bool> trackUsed(m, false);
        std::vector<int32_t> matchDet(n, -1);

        struct Pair {
            float iou;
            int32_t det;
            int32_t track;
        };
        std::vector<Pair> pairs;
        pairs.reserve(ortv::sizeProduct(static_cast<size_t>(n),
                                        static_cast<size_t>(m),
                                        "tracker pairs"));

        for (int32_t i = 0; i < n; ++i) {
            for (int32_t j = 0; j < m; ++j) {
                if (!tracks_[j].active) continue;
                if (opts_.requireSameClass &&
                    detections[i].classId != tracks_[j].box.classId) {
                    continue;
                }
                const float iou = boxIou(detections[i], tracks_[j].box);
                if (iou >= opts_.iouThreshold) {
                    pairs.push_back({iou, i, j});
                }
            }
        }
        std::sort(pairs.begin(), pairs.end(), [](const Pair &a, const Pair &b) {
            if (a.iou != b.iou) return a.iou > b.iou;
            if (a.det != b.det) return a.det < b.det;
            return a.track < b.track;
        });

        for (const Pair &p : pairs) {
            if (detUsed[p.det] || trackUsed[p.track]) continue;
            detUsed[p.det] = true;
            trackUsed[p.track] = true;
            matchDet[p.det] = p.track;
        }

        std::vector<TrackResult> results;
        results.reserve(detections.size());

        for (int32_t i = 0; i < n; ++i) {
            if (matchDet[i] >= 0) {
                Track &t = tracks_[matchDet[i]];
                t.box = detections[i];
                t.age = 0;
                ++t.hits;
                results.push_back({t.id, t.box, t.age, t.hits});
            } else {
                const uint32_t id = ++nextId_;
                Track t;
                t.id = id;
                t.box = detections[i];
                t.age = 0;
                t.hits = 1;
                t.active = true;
                tracks_.push_back(t);
                results.push_back({id, t.box, t.age, t.hits});
            }
        }

        for (int32_t j = 0; j < m; ++j) {
            if (tracks_[j].active && !trackUsed[j]) {
                ++tracks_[j].age;
                if (tracks_[j].age > opts_.maxAge) {
                    tracks_[j].active = false;
                }
            }
        }

        // Drop retired tracks outright so the association vector does not grow
        // unbounded over a long video stream.
        tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
            [](const Track &t) { return !t.active; }), tracks_.end());

        return results;
    }

private:
    struct Track {
        uint32_t id = 0;
        TrackedBox box;
        int32_t age = 0;
        int32_t hits = 0;
        bool active = false;
    };

    static float boxIou(const TrackedBox &a, const TrackedBox &b) {
        const float x1 = std::max(a.x1, b.x1);
        const float y1 = std::max(a.y1, b.y1);
        const float x2 = std::min(a.x2, b.x2);
        const float y2 = std::min(a.y2, b.y2);
        const float iw = std::max(0.0f, x2 - x1);
        const float ih = std::max(0.0f, y2 - y1);
        const float inter = iw * ih;
        const float areaA = (a.x2 - a.x1) * (a.y2 - a.y1);
        const float areaB = (b.x2 - b.x1) * (b.y2 - b.y1);
        const float unionArea = areaA + areaB - inter;
        return unionArea <= 0.0f ? 0.0f : inter / unionArea;
    }

    TrackerOptions opts_;
    std::vector<Track> tracks_;
    uint32_t nextId_ = 0;
};

}  // namespace ortv

#endif  // PHP_ORT_VISION_TRACKER_H
