#pragma once

#include <tula/logging.h>
#include <citlali/core/engine/telescope.h>
#include <citlali/core/pipeline/timestream_native_pointing.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <algorithm>
#include <iterator>
#include <map>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace independent_beam {

// This commissioning comparison has exactly two arms. Units in the launch
// environment are integer microseconds. Do not reuse a network-clock offset.
inline double parse_pointing_lookup_offset_sec(const char *value) {
    if (!value || std::string_view(value) == "0") return 0.;
    if (std::string_view(value) == "16384") return 0.016384;
    throw std::invalid_argument("BEAM_POINTING_LOOKUP_OFFSET_US must be 0 or 16384");
}

struct BeamObservationTiming {
    int observation;
    citlali::pipeline::RawTelescopeTrajectory trajectory;
    citlali::pipeline::NativePointingOffsetModel offsets;
    std::vector<Eigen::Index> network_ids;  // measured RoachIndex in file order
    int subobservation = 0;
    int acquisition_scan = 0;
    double pointing_lookup_offset_sec = 0.;
};

// Clocks follow raw-file slots. Packet paths, native masks and calibration rows use physical IDs.
inline std::size_t beam_clock_slot(const std::vector<Eigen::Index> &ids, int physical_nw) {
    auto it = std::find(ids.begin(), ids.end(), physical_nw);
    if (it == ids.end() || std::find(std::next(it), ids.end(), physical_nw) != ids.end())
        throw std::invalid_argument("Missing or repeated physical network in BEAM hardware clock list");
    return static_cast<std::size_t>(it - ids.begin());
}

enum class BeamAssociation { missing, ambiguous, outside_pointing, pointed };
struct BeamSample {
    static constexpr double unavailable = std::numeric_limits<double>::quiet_NaN();
    Eigen::Index native_row = -1;
    double unix_sec = unavailable;
    double residual_sec = unavailable;  // native time minus storage slot time
    double az_rad = unavailable;
    double el_rad = unavailable;
    BeamAssociation association = BeamAssociation::missing;
    // Corrected telescope encoder coordinates. The tangent-plane offsets
    // above are appropriate for sky masks, but not an elevation for airmass.
    double actual_az_rad = unavailable;
    double actual_el_rad = unavailable;
};

class BeamScanSupport {
    using Samples = std::vector<BeamSample>;
    struct Detector { int uid, nw, channel; };

    citlali::pipeline::NativeObservationScope scope_;
    std::map<int, Samples> by_network_;
    std::vector<Detector> detectors_;
    Eigen::Index rows_;
    double pointing_lookup_offset_sec_;

    BeamScanSupport(citlali::pipeline::NativeObservationScope scope, Eigen::Index rows,
                    double pointing_lookup_offset_sec)
        : scope_(scope), rows_(rows), pointing_lookup_offset_sec_(pointing_lookup_offset_sec) {}

    double pointing_time(double native_unix_sec) const {
        return native_unix_sec + pointing_lookup_offset_sec_;
    }

public:
    template<class Inputs, class Calib>
    BeamScanSupport(const BeamObservationTiming &timing, const Inputs &inputs,
                    const Calib &cal, Eigen::Index rows)
        : BeamScanSupport(citlali::pipeline::NativeObservationScope{
              timing.observation, timing.subobservation, timing.acquisition_scan}, rows,
              timing.pointing_lookup_offset_sec) {
        if (rows <= 0 || inputs.networks.empty() ||
            inputs.networks.size() != timing.network_ids.size() || cal.n_dets <= 0) {
            throw std::invalid_argument("Invalid BEAM native timing domain");
        }
        for (const auto *key : {"uid","nw","kids_tone"}) {
            if (cal.apt.at(key).size() != cal.n_dets)
                throw std::invalid_argument("Incomplete BEAM acquisition identity columns");
        }
        for (const auto &[nw, net] : inputs.networks) {
            beam_clock_slot(timing.network_ids, nw);
            const auto [begin,end] = cal.nw_limits.at(nw);
            if (begin != static_cast<Eigen::Index>(detectors_.size()) ||
                end > cal.n_dets || end - begin != static_cast<Eigen::Index>(net.rows.size())) {
                throw std::invalid_argument("Noncontiguous BEAM detector identity");
            }
            by_network_.emplace(nw, Samples(rows));
            for (const auto &r : net.rows) {
                const auto col = static_cast<Eigen::Index>(detectors_.size());
                if (r.nw != nw || cal.apt.at("uid")(col) != r.uid ||
                    cal.apt.at("nw")(col) != nw || cal.apt.at("kids_tone")(col) != r.channel) {
                    throw std::invalid_argument("BEAM network/UID/channel mismatch");
                }
                detectors_.push_back({r.uid,nw,r.channel});
            }
        }
        if (static_cast<Eigen::Index>(detectors_.size()) != cal.n_dets)
            throw std::invalid_argument("Incomplete BEAM detector coverage");
    }

    auto obsnum() const { return scope_.observation; }
    double pointing_lookup_offset_sec() const { return pointing_lookup_offset_sec_; }
    const auto &scope() const { return scope_; }
    const BeamSample &sample(int nw, Eigen::Index i) const { return by_network_.at(nw).at(i); }

    void mark_ambiguous(int nw, Eigen::Index i) {
        by_network_.at(nw).at(i).association = BeamAssociation::ambiguous;
    }

    bool assign(const BeamObservationTiming &timing, int nw, Eigen::Index i,
                Eigen::Index native_row, double utc, double tick) {
        auto &s = by_network_.at(nw).at(i);
        s.native_row = native_row;
        s.unix_sec = utc;
        s.residual_sec = utc - tick;
        s.association = BeamAssociation::outside_pointing;
        const auto &model = timing.offsets;
        const auto &limits = model.support_times_unix_sec();
        const double query = pointing_time(utc);
        if (!std::isfinite(query) || query < timing.trajectory.support_start_unix_sec() ||
            query > timing.trajectory.support_end_unix_sec() ||
            (model.source_value_count() == 2 && (query < limits(0) || query > limits(1)))) return false;
        s.association = BeamAssociation::pointed;
        return true;
    }

    void evaluate(const BeamObservationTiming &timing) {
        for (auto &[nw, samples] : by_network_) {
            std::vector<Eigen::Index> slots;
            Eigen::Index previous_native_row = -1;
            for (Eigen::Index i = 0; i < rows_; ++i) {
                if (samples[i].native_row >= 0) {
                    if (samples[i].native_row <= previous_native_row)
                        throw std::logic_error("Reused or reversed native BEAM occurrence within a scan");
                    previous_native_row = samples[i].native_row;
                }
                if (samples[i].association == BeamAssociation::pointed) slots.push_back(i);
            }
            if (slots.empty()) continue;
            Eigen::VectorXd times(slots.size());
            for (std::size_t k = 0; k < slots.size(); ++k) times(k) = pointing_time(samples[slots[k]].unix_sec);
            engine::Telescope telescope;
            telescope.tel_data = citlali::pipeline::evaluate_raw_telescope_trajectory_at(timing.trajectory, times);
            for (const auto *name : {"SourceAz", "SourceEl", "TelAzCor", "TelElCor"}) {
                if (!telescope.tel_data.contains(name)) throw std::invalid_argument("Incomplete BEAM raw AltAz trajectory");
            }
            telescope.calc_tan_altaz();
            const auto offsets = timing.offsets.evaluate_at(times);
            const auto &az = telescope.tel_data.at("az_phys");
            const auto &el = telescope.tel_data.at("alt_phys");
            const auto actual_az = telescope.tel_data.at("TelAzAct") -
                                   telescope.tel_data.at("TelAzCor");
            const auto actual_el = telescope.tel_data.at("TelElAct") -
                                   telescope.tel_data.at("TelElCor");
            for (std::size_t k = 0; k < slots.size(); ++k) {
                auto &s = samples[slots[k]];
                s.actual_az_rad = actual_az(k);
                s.actual_el_rad = actual_el(k);
                s.az_rad = az(k) + offsets.at("az")(k) * ASEC_TO_RAD;
                s.el_rad = el(k) + offsets.at("alt")(k) * ASEC_TO_RAD;
                if (!std::isfinite(s.az_rad) || !std::isfinite(s.el_rad) ||
                    !std::isfinite(s.actual_el_rad) || !std::isfinite(s.actual_az_rad))
                    throw std::logic_error("Nonfinite BEAM native sky position");
            }
        }
    }

    std::shared_ptr<const BeamScanSupport> inner(Eigen::Index first, Eigen::Index length) const {
        if (first < 0 || length <= 0 || first > rows_ || length > rows_ - first)
            throw std::out_of_range("Invalid BEAM native support crop");
        auto result = std::shared_ptr<BeamScanSupport>(new BeamScanSupport(scope_, length, pointing_lookup_offset_sec_));
        result->detectors_ = detectors_;
        for (const auto &[nw, samples] : by_network_)
            result->by_network_.emplace(nw, Samples(samples.begin()+first, samples.begin()+first+length));
        return result;
    }

    template<class Apt, class Flags>
    int detector_network(const Apt &apt, Eigen::Index det, const Flags &flags) const {
        const auto &d = detectors_.at(det);
        if (apt.at("uid")(det) != d.uid || apt.at("nw")(det) != d.nw ||
            apt.at("kids_tone")(det) != d.channel || flags.size() != rows_) {
            throw std::logic_error("BEAM detector columns differ from native timing support");
        }
        return d.nw;
    }

    const Samples &network_samples(int nw) const { return by_network_.at(nw); }

    // The producer binds this detector-column order to the acquisition APT.
    int bound_detector_network(Eigen::Index det) const { return detectors_.at(det).nw; }
    Eigen::Index detector_count() const { return static_cast<Eigen::Index>(detectors_.size()); }

    static bool consecutive(const BeamSample &left, const BeamSample &right) {
        return left.association == BeamAssociation::pointed &&
               right.association == BeamAssociation::pointed &&
               right.native_row == left.native_row + 1;
    }

    // Estimate the network period from adjacent occurrences in the supplied
    // storage rows. Endpoints across absent/ambiguous samples have no vote.
    double network_period_sec(int nw, Eigen::Index start, Eigen::Index count) const {
        if (start < 0 || count < 0 || start > rows_ || count > rows_ - start)
            throw std::out_of_range("Invalid BEAM network period range");
        const auto &samples = network_samples(nw);
        double elapsed = 0.0;
        Eigen::Index pairs = 0;
        for (Eigen::Index i = start+1; i < start+count; ++i) {
            if (!consecutive(samples[i-1],samples[i])) continue;
            const double dt = samples[i].unix_sec-samples[i-1].unix_sec;
            if (!std::isfinite(dt) || dt <= 0.0)
                throw std::logic_error("Invalid BEAM native sampling interval");
            elapsed += dt;
            ++pairs;
        }
        return pairs > 0 ? elapsed / static_cast<double>(pairs) : BeamSample::unavailable;
    }

    template<class Apt, class Flags>
    std::tuple<Eigen::VectorXd,Eigen::VectorXd> detector_pointing(
        const Apt &apt, Eigen::Index det, const Flags &flags) const {
        const auto nw = detector_network(apt, det, flags);
        Eigen::VectorXd lat(rows_), lon(rows_);
        const auto &samples = network_samples(nw);
        for (Eigen::Index i = 0; i < rows_; ++i) {
            const auto &s = samples[i];
            if (s.association != BeamAssociation::pointed && !flags(i))
                throw std::logic_error("Live BEAM sample lacks native pointing");
            lat(i) = s.el_rad;
            lon(i) = s.az_rad;
        }
        return {std::move(lat),std::move(lon)};
    }
};
} // namespace independent_beam
