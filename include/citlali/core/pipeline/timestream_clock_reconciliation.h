#pragma once

#include <Eigen/Core>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace citlali::pipeline {

// One file, one physical network, in native occurrence order. The receiver
// supplies evidence about the UTC second only, never sub-second pointing.
struct NativeClockEvidence {
    NativeClockEvidence(int nw, std::size_t size, double offset)
        : network(nw), rows(size), interface_sec(offset) {}

    int network;
    std::size_t rows;
    double interface_sec;
    std::string decision = "no-receive-axis";
    std::size_t valid = 0, inside = 0, blocks = 0, bad_blocks = 0;
    std::optional<double> median_sec;
    double first_sec = 0., last_sec = 0.;
    int candidate_sec = 0, applied_sec = 0;
    std::vector<int> witnesses;

    std::string record() const {
        std::ostringstream out;
        out << std::setprecision(17) << "native-epoch-v1 network=" << network
            << " decision=" << decision << " rows=" << rows
            << " valid=" << valid << " inside=" << inside
            << " blocks=" << blocks << " bad_blocks=" << bad_blocks
            << " interface_sec=" << interface_sec;
        out << " input_first_sec=" << first_sec << " input_last_sec=" << last_sec
            << " output_first_sec=" << first_sec + applied_sec
            << " output_last_sec=" << last_sec + applied_sec;
        if (median_sec) out << " receive_minus_native_sec=" << *median_sec;
        out << " candidate_sec=" << candidate_sec << " applied_sec=" << applied_sec
            << " witnesses=";
        for (std::size_t i = 0; i < witnesses.size(); ++i)
            out << (i ? "," : "") << witnesses[i];
        return out.str();
    }
};

namespace epoch_detail {
inline double median(std::vector<double> &values) {
    auto middle = values.begin() + values.size() / 2;
    std::nth_element(values.begin(), middle, values.end());
    if (values.size() % 2) return *middle;
    return (*middle + *std::max_element(values.begin(), middle)) / 2;
}
}  // namespace epoch_detail

template <class Matrix>
NativeClockEvidence screen_native_epoch(
    int network, const Eigen::VectorXd &time, const Matrix &ts,
    const std::vector<double> &arrival, double interface_sec = 0.0) {
    if (network < 0 || time.size() == 0 || ts.rows() != time.size() ||
        ts.cols() < 6 || !std::isfinite(interface_sec))
        throw std::invalid_argument("invalid native clock identity or axis");
    NativeClockEvidence e{network, static_cast<std::size_t>(time.size()), interface_sec};
    e.first_sec = time[0];
    e.last_sec = time[time.size()-1];
    if (interface_sec != 0.0) {
        e.decision = "explicit-offset";
        return e;
    }
    if (arrival.size() != e.rows) return e;

    constexpr double tolerance = 0.100; // seconds
    std::vector<double> deltas, block, medians;
    deltas.reserve(e.rows);
    for (Eigen::Index i = 0; i < time.size(); ++i) {
        if (!std::isfinite(time[i]) || (i && (time[i] <= time[i-1] ||
            ts(i,1) < ts(i-1,1))) || ts(i,0) != ts(0,0) || ts(i,5) != ts(0,5)) {
            e.decision = "unstable-native-clock";
            return e;
        }
        const double received = arrival[i];
        if (std::isfinite(received) && received > 0 && received < 1.e10) {
            deltas.push_back(received - time[i]);
            block.push_back(deltas.back());
        }
        if (i + 1 == time.size() || ts(i+1,1) != ts(i,1)) {
            ++e.blocks;
            if (block.empty()) ++e.bad_blocks;
            else medians.push_back(epoch_detail::median(block));
            block.clear();
        }
    }
    e.valid = deltas.size();
    if (e.valid == 0 || e.valid < e.rows - e.rows / 20 || e.blocks < 5) {
        e.decision = "insufficient-evidence";
        return e;
    }
    e.median_sec = epoch_detail::median(deltas);
    const double nearest = std::round(*e.median_sec);
    if (std::abs(nearest) > 1) {
        e.decision = "outside-one-second";
        return e;
    }
    e.candidate_sec = static_cast<int>(nearest);
    for (double m : medians)
        if (std::abs(m - nearest) > tolerance) ++e.bad_blocks;
    for (double d : deltas)
        if (std::abs(d - nearest) <= tolerance) ++e.inside;
    if (e.bad_blocks || e.inside < e.valid - e.valid / 20)
        e.decision = "inconsistent-receive-time";
    else
        e.decision = e.candidate_sec ? "candidate" : "aligned";
    return e;
}

// Inputs belong to one verified acquisition. Compare both ends of the
// recording as well as receiver residuals. A genuine late start or a host
// buffering a second of data is not itself evidence of an epoch error.
inline void reconcile_native_epochs(std::vector<Eigen::VectorXd> &axes,
                                    std::vector<NativeClockEvidence> &evidence) {
    if (axes.size() != evidence.size())
        throw std::invalid_argument("native clock population mismatch");
    std::set<int> networks;
    for (std::size_t i = 0; i < axes.size(); ++i) {
        const auto &e = evidence[i];
        if (axes[i].size() == 0 || e.rows != static_cast<std::size_t>(axes[i].size()) ||
            e.first_sec != axes[i][0] || e.last_sec != axes[i][axes[i].size()-1] ||
            !networks.insert(e.network).second || e.applied_sec != 0 ||
            ((e.decision == "candidate" || e.decision == "aligned") && !e.median_sec))
            throw std::invalid_argument("mismatched or repeated native clock");
    }
    for (std::size_t i = 0; i < axes.size(); ++i) {
        auto &e = evidence[i];
        if (e.decision != "candidate") continue;
        const double shift = e.candidate_sec;
        const auto &t = axes[i];
        for (std::size_t j = 0; j < axes.size(); ++j) {
            const auto &peer = evidence[j];
            if (peer.decision != "aligned") continue;
            const auto &p = axes[j];
            if (std::abs(*e.median_sec - shift - *peer.median_sec) <= 0.020 &&
                std::abs(t[0] + shift - p[0]) <= 0.100 &&
                std::abs(t[t.size()-1] + shift - p[p.size()-1]) <= 0.100)
                e.witnesses.push_back(peer.network);
        }
        if (e.witnesses.size() < 2) {
            e.decision = "insufficient-peer-support";
            continue;
        }
        std::sort(e.witnesses.begin(), e.witnesses.end());
        axes[i].array() += shift;
        e.applied_sec = e.candidate_sec;
        e.decision = "corrected";
    }
}

}  // namespace citlali::pipeline
