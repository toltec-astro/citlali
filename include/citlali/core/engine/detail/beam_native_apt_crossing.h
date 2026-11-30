#pragma once

#include <citlali/core/timestream/beam_native_support.h>
#include <algorithm>
#include <cmath>
#include <limits>

namespace independent_beam {

struct AptCrossing {
    static constexpr double missing = std::numeric_limits<double>::quiet_NaN();
    Eigen::Index map_iteration = -1; // Citlali zero-based internal iteration
    Eigen::Index scan = -1;          // one-based telescope scan
    BeamSample sample;
    double separation_arcsec = missing;
    double pointing_lookup_offset_sec = missing;
};

// A lower bound on distance lets the search skip entire scan tracks after
// finding a closer sample. The detector mask is applied to the exact samples.
struct AptTrackBounds {
    double x_min = std::numeric_limits<double>::infinity();
    double x_max = -std::numeric_limits<double>::infinity();
    double y_min = std::numeric_limits<double>::infinity();
    double y_max = -std::numeric_limits<double>::infinity();

    void add(const BeamSample &s) {
        x_min = std::min(x_min, s.az_rad);
        x_max = std::max(x_max, s.az_rad);
        y_min = std::min(y_min, s.el_rad);
        y_max = std::max(y_max, s.el_rad);
    }

    double minimum_distance2(double x, double y) const {
        const double dx = std::max({0., x_min-x, x-x_max});
        const double dy = std::max({0., y_min-y, y-y_max});
        return dx*dx + dy*dy;
    }
};

} // namespace independent_beam
