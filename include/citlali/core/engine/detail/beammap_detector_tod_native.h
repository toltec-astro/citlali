#pragma once

#include <citlali/core/timestream/beam_native_support.h>
#include <cmath>
#include <limits>
#include <vector>

namespace beammap_detector_tod_selection {
// Select the closest retained crossing in each telescope scan using the same
// AltAz detector-map frame and PTC flags used for map accumulation.
template<class Ptcs, class Apt>
Eigen::Index native_scan_distances(const Ptcs &ptcs, const Apt &apt, Eigen::Index det,
                                   double x_arcsec, double y_arcsec,
                                   std::vector<double> &distances_arcsec) {
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    distances_arcsec.assign(ptcs.size(), nan);
    double nearest = std::numeric_limits<double>::infinity();
    Eigen::Index selected = -1;
    for (std::size_t scan = 0; scan < ptcs.size(); ++scan) {
        const auto &ptc = ptcs[scan];
        if (!ptc.beam_native_support) throw std::logic_error("Detector TOD lacks native timing");
        if (det < 0 || det >= ptc.flags.data.cols() || ptc.weights.data.size() != ptc.flags.data.cols())
            throw std::logic_error("Invalid native BEAM detector TOD columns or weights");
        auto flags = ptc.flags.data.col(det);
        const auto &timing = *ptc.beam_native_support;
        const auto nw = timing.detector_network(apt, det, flags);
        const double weight = ptc.weights.data(det);
        if (!(std::isfinite(weight) && weight > 0.0)) continue;
        const auto &samples = timing.network_samples(nw);
        double best2 = std::numeric_limits<double>::infinity();
        for (Eigen::Index i = 0; i < flags.size(); ++i) {
            if (flags(i)) continue;
            if (samples[i].association != independent_beam::BeamAssociation::pointed)
                throw std::logic_error("Live detector TOD sample lacks native pointing");
            const auto dx = samples[i].az_rad * RAD_TO_ASEC - x_arcsec;
            const auto dy = samples[i].el_rad * RAD_TO_ASEC - y_arcsec;
            const auto d2 = dx*dx + dy*dy;
            if (d2 < best2) best2 = d2;
        }
        if (std::isfinite(best2)) {
            distances_arcsec[scan] = std::sqrt(best2);
            if (best2 < nearest) {
                nearest = best2;
                selected = static_cast<Eigen::Index>(scan);
            }
        }
    }
    return selected;
}
}  // namespace beammap_detector_tod_selection
