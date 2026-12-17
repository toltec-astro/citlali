#pragma once
#include "citlali/core/point/feedback.h"
#include <citlali/core/pipeline/fruit_pass.h>
#include <array>
#include <stdexcept>
#include <string>
#include <utility>

namespace citlali::point {
// Fixed order a1100, a1400, a2000. The pass owner projects each preceding
// model into the original calibrated samples. No residual map is accumulated.
struct BandMap {
    FrameIdentity id;
    Map image;
};
using PointMaps = std::array<BandMap, 3>;
using PointSources = std::array<Selection, 3>;

struct LoopResult {
    int last;
    std::string reason;
    PointMaps maps;
};

// The pass consumes its immutable input synchronously. The observer records
// evidence after selection, including all bands when one selection fails.
// A failed pass or receipt must unwind the observation before publication.
template <class Pass, class Observe>
LoopResult run_fruit(const std::string &observation, const std::string &health, int budget,
                     Pass &&pass, Observe &&observe) {
    if (budget < 0 || observation.empty() || health.empty())
        throw std::invalid_argument("invalid POINT loop request");
    std::array<Feedback, 3> selectors;
    const std::array<std::string, 3> bands{"a1100", "a1400", "a2000"};
    PointSources previous;
    std::array<std::array<double, 7>, 3> geometry{};
    for (auto step = pipeline::FruitPass::from_feedback_count(0, budget);; step = step.next()) {
        const int cycle = static_cast<int>(step.index());
        PointMaps maps = pass(cycle, step.uses_previous() ? &std::as_const(previous) : nullptr);
        for (size_t k = 0; k < 3; ++k) {
            const auto &id = maps[k].id;
            const auto &m = maps[k].image;
            const std::array<double, 7> grid{double(m.rows), double(m.cols), m.ref_x, m.ref_y,
                                             m.step_x,       m.step_y,       m.beam};
            if (!cycle)
                geometry[k] = grid;
            if (id.band != bands[k] || id.observation != observation ||
                id.frozen_health != health || id.cycle != cycle || geometry[k] != grid ||
                id.map_sha256.size() != 64 ||
                id.map_sha256.find_first_not_of("0123456789abcdef") != std::string::npos)
                throw std::invalid_argument("POINT loop identity or geometry changed");
        }
        if (step.terminal())
            return {cycle, budget ? "fixed_budget_completed" : "feedback_disabled",
                    std::move(maps)};
        bool ready = true;
        for (size_t k = 0; k < 3; ++k) {
            previous[k] = selectors[k].select(maps[k].id, maps[k].image);
            ready &= previous[k].ready();
        }
        observe(cycle, std::as_const(previous));
        if (!ready)
            return {cycle, "source_feedback_unavailable", std::move(maps)};
    }
}
} // namespace citlali::point
