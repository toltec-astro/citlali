#pragma once

#include <citlali/core/timestream/beam_native_support.h>
#include <citlali/core/timestream/rtc/filter.h>

#include <cmath>
#include <map>
#include <stdexcept>

namespace timestream {

// Frequency selection may pool network PSDs. The time-domain operation uses
// each detector's own retained samples, flags and network rate.
template<class Chunk>
void apply_line_audit_notch_filter(Chunk &chunk, Filter &notches,
                                  double nominal_rate_hz, bool use_kernel) {
    const auto &support = chunk.beam_native_support;
    if (!support) {
        notches.make_notch_filter(nominal_rate_hz);
        notches.iir(chunk.scans.data);
        if (use_kernel) notches.iir(chunk.kernel.data);
        return;
    }
    const auto rows = chunk.scans.data.rows(), cols = chunk.scans.data.cols();
    if (support->detector_count() != cols || chunk.flags.data.rows() != rows ||
        chunk.flags.data.cols() != cols ||
        (use_kernel && (chunk.kernel.data.rows() != rows || chunk.kernel.data.cols() != cols)))
        throw std::logic_error("BEAM native notch input shape mismatch");

    std::map<int,Filter> filters;
    for (Eigen::Index det = 0; det < cols; ++det) {
        const auto nw = support->bound_detector_network(det);
        const auto &samples = support->network_samples(nw);
        if (static_cast<Eigen::Index>(samples.size()) != rows)
            throw std::logic_error("BEAM native notch row count mismatch");
        Eigen::Index i = 0;
        while (i < rows) {
            if (chunk.flags.data(i,det)) { ++i; continue; }
            if (samples[i].association != independent_beam::BeamAssociation::pointed)
                throw std::logic_error("Live BEAM notch sample lacks native support");
            const auto begin = i++;
            while (i < rows && !chunk.flags.data(i,det) &&
                   support->consecutive(samples[i-1],samples[i])) ++i;
            if (i-begin == 1) continue; // no within-run frequency content
            auto [entry,first] = filters.try_emplace(nw);
            auto &filter = entry->second;
            if (first) {
                const double period = support->network_period_sec(nw,0,rows);
                if (!std::isfinite(period) || period <= 0.0)
                    throw std::logic_error("No native period for BEAM notch filter");
                const double rate = 1.0/period;
                filter.notch_zero_phase = notches.notch_zero_phase;
                filter.w0s = notches.w0s;
                filter.qs = notches.qs;
                for (const auto freq : filter.w0s)
                    if (!(freq > 0.0 && freq < rate/2))
                        throw std::invalid_argument("BEAM notch is outside native network Nyquist range");
                filter.make_notch_filter(rate);
            }
            auto signal = chunk.scans.data.block(begin,det,i-begin,1);
            filter.iir(signal);
            if (use_kernel) {
                auto kernel = chunk.kernel.data.block(begin,det,i-begin,1);
                filter.iir(kernel);
            }
        }
    }
}
}  // namespace timestream
