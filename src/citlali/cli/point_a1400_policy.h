#pragma once

#include <stdexcept>
#include <string>
#include <string_view>

namespace citlali::cli::detail {
// Only --point resolves an absent trial to the ordinary POINT policy.
// Legacy requests without a resolved policy keep their prior behavior.
struct PointA1400Policy {
    bool short_rank;
    bool peer_advisory;

    static std::string standalone(std::string_view trial) {
        if (trial.empty()) return "combined-v1";
        if (trial=="short-rank" || trial=="peer") return std::string(trial);
        throw std::invalid_argument("Unknown POINT a1400 trial");
    }

    static PointA1400Policy resolve(std::string_view policy, bool ordinary_point) {
        if (policy.empty()) return {false,false};
        if (ordinary_point) {
            if (policy=="combined-v1") return {true,true};
            if (policy=="short-rank") return {true,false};
            if (policy=="peer") return {false,true};
        }
        throw std::invalid_argument("Invalid POINT a1400 policy or scope");
    }
};
} // namespace citlali::cli::detail
