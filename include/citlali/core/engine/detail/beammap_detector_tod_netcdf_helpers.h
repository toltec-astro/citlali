#pragma once

// Beammap detector TOD NetCDF output helpers.

#include <citlali/core/engine/detail/beammap_detector_tod_selection.h>
#include <citlali/core/config/runtime_config.h>
#include <citlali/core/config/timestream_config.h>
#include <citlali/core/timestream/beam_native_support.h>

#include <Eigen/Core>

#include <netcdf>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace beammap_detector_tod_netcdf_helpers {

template <class Telescope>
inline void put_output_metadata(netCDF::NcFile &fo,
                                const std::string &obsnum,
                                Telescope &telescope,
                                citlali::config::ReductionType reduction_type,
                                citlali::config::TodType tod_type,
                                double sample_rate_hz,
                                int output_iter,
                                int n_uniform,
                                int n_dense) {
    const std::string reduction_type_name{
        citlali::config::to_string(reduction_type)};
    const std::string tod_type_name{
        citlali::config::to_string(tod_type)};

    netCDF::NcDim n_tod_output_type_dim = fo.addDim("n_tod_output_type", 1);
    netCDF::NcVar tod_output_type_var =
        fo.addVar("tod_output_type", netCDF::ncString,
                  n_tod_output_type_dim);
    const std::vector<size_t> tod_output_type_index = {0};
    std::string tod_output_type_name = "ptc_detector_tod";
    tod_output_type_var.putVar(tod_output_type_index, tod_output_type_name);

    netCDF::NcVar obsnum_v = fo.addVar("obsnum", netCDF::ncInt);
    obsnum_v.putAtt("units", "N/A");
    int obsnum_int = std::stoi(obsnum);
    obsnum_v.putVar(&obsnum_int);
    add_netcdf_var<std::string>(fo, "SOURCE", telescope.source_name);
    add_netcdf_var<std::string>(fo, "PROJID", telescope.project_id);
    add_netcdf_var<std::string>(fo, "GOAL", reduction_type_name);
    add_netcdf_var<std::string>(fo, "OBSGOAL", telescope.obs_goal);
    add_netcdf_var<std::string>(fo, "TYPE", tod_type_name);
    add_netcdf_var<std::string>(fo, "PIPELINE", "CITLALI");
    add_netcdf_var<std::string>(fo, "VERSION", CITLALI_GIT_VERSION);
    add_netcdf_var<std::string>(fo, "KIDS", KIDSCPP_GIT_VERSION);
    add_netcdf_var<std::string>(fo, "TULA", TULA_GIT_VERSION);
    add_netcdf_var(fo, "SourceRa", telescope.tel_header["Header.Source.Ra"](0));
    add_netcdf_var(fo, "SourceDec", telescope.tel_header["Header.Source.Dec"](0));
    add_netcdf_var(fo, "PTC_SAMPRATE", sample_rate_hz);
    add_netcdf_var(fo, "FRUITLOOPS_ITER", output_iter);
    add_netcdf_var(fo, "CONFIG.BEAMMAP.DETECTOR_TOD.N_UNIFORM", n_uniform);
    add_netcdf_var(fo, "CONFIG.BEAMMAP.DETECTOR_TOD.N_SOURCE_DENSE", n_dense);
}

inline void put_detector_int(netCDF::NcFile &fo,
                             const std::vector<netCDF::NcDim> &det_dims,
                             const std::string &name,
                             const std::string &comment,
                             const std::vector<int> &values) {
    netCDF::NcVar v = fo.addVar(name, netCDF::ncInt, det_dims);
    v.putAtt("units", "N/A");
    v.putAtt("comment", comment);
    v.putVar(values.data());
}

inline void put_detector_double(netCDF::NcFile &fo,
                                const std::vector<netCDF::NcDim> &det_dims,
                                const std::string &name,
                                const std::string &units,
                                const std::string &comment,
                                const std::vector<double> &values) {
    netCDF::NcVar v = fo.addVar(name, netCDF::ncDouble, det_dims);
    v.putAtt("units", units);
    v.putAtt("comment", comment);
    v.putVar(values.data());
}

inline void put_slot_int(netCDF::NcFile &fo,
                         const std::vector<netCDF::NcDim> &det_slot_dims,
                         const std::vector<std::size_t> &det_slot_chunks,
                         const std::string &name,
                         const std::string &comment,
                         const std::vector<int> &values) {
    netCDF::NcVar v = fo.addVar(name, netCDF::ncInt, det_slot_dims);
    v.putAtt("units", "N/A");
    v.putAtt("comment", comment);
    set_netcdf_chunking_and_compression(v, det_slot_chunks, 1);
    v.putVar(values.data());
}

inline void put_slot_double(netCDF::NcFile &fo,
                            const std::vector<netCDF::NcDim> &det_slot_dims,
                            const std::vector<std::size_t> &det_slot_chunks,
                            const std::string &name,
                            const std::string &units,
                            const std::string &comment,
                            const std::vector<double> &values) {
    netCDF::NcVar v = fo.addVar(name, netCDF::ncDouble, det_slot_dims);
    v.putAtt("units", units);
    v.putAtt("comment", comment);
    set_netcdf_chunking_and_compression(v, det_slot_chunks, 1);
    v.putVar(values.data());
}

template <class AptTable>
std::vector<int> apt_int_values(const AptTable &apt,
                                const std::string &key,
                                Eigen::Index n_dets,
                                int fill_value) {
    std::vector<int> values(static_cast<std::size_t>(n_dets), fill_value);
    auto it = apt.find(key);
    if (it != apt.end() && it->second.size() == n_dets) {
        for (Eigen::Index det = 0; det < n_dets; ++det) {
            values[static_cast<std::size_t>(det)] =
                static_cast<int>(std::llround(it->second(det)));
        }
    }
    return values;
}

// The stored signal is detector x selected slot x inner PTC row. A network
// shares one clock/pointing record across its detectors, including their gaps.
template <class Calib, class Ptcs>
void put_native_timing(netCDF::NcFile &fo, const Calib &cal, const Ptcs &ptcs,
                       int obsnum, Eigen::Index n_scans,
                       const netCDF::NcDim &det_dim, const netCDF::NcDim &row_dim) {
    using independent_beam::BeamAssociation;
    if (n_scans <= 0 || static_cast<std::size_t>(n_scans) != ptcs.size() ||
        cal.nw_limits.empty() || cal.n_dets <= 0 || !ptcs.front().beam_native_support) {
        throw std::logic_error("Missing BEAM network or scan domain in native TOD output");
    }
    std::vector<int> networks;
    Eigen::Index next = 0;
    for (const auto &[network, range] : cal.nw_limits) {
        const auto [begin,end] = range;
        if (begin != next || end <= begin || end > cal.n_dets) {
            throw std::logic_error("Invalid BEAM acquisition network columns in TOD output");
        }
        networks.push_back(static_cast<int>(network));
        next = end;
    }
    if (next != cal.n_dets) throw std::logic_error("Incomplete BEAM acquisition network coverage");
    for (const auto *key : {"uid", "nw", "kids_tone"}) {
        if (cal.apt.at(key).size() != cal.n_dets)
            throw std::logic_error("Missing BEAM acquisition identity column in TOD output");
    }
    const auto network_dim = fo.addDim("n_beam_networks", networks.size());
    const auto scan_dim = fo.addDim("n_beam_scans", ptcs.size());
    put_detector_int(fo, {network_dim}, "beam_native_network", "Physical readout network for the timing axis", networks);
    put_detector_int(fo, {det_dim}, "detector_tod_channel", "Acquisition tone index within detector_tod_network",
                     apt_int_values(cal.apt, "kids_tone", cal.n_dets, -1));
    fo.putAtt("beam_native_join",
        "Match detector_tod_network to beam_native_network. Use detector_tod_scan_index minus one on "
        "the scan axis and the same zero-based inner PTC row as signal. Detector validity also requires flags=0.");
    auto subobs = fo.addVar("beam_native_subobservation", netCDF::ncInt64, scan_dim);
    auto acquisition = fo.addVar("beam_native_acquisition_scan", netCDF::ncInt64, scan_dim);
    acquisition.putAtt("comment", "Acquisition scan identifier from the raw network files");

    const std::vector<netCDF::NcDim> dims{network_dim, scan_dim, row_dim};
    const std::size_t width = row_dim.getSize();
    const std::vector<std::size_t> chunks{1,1,width};
    auto add_field = [&](const char *name, const netCDF::NcType &type, const char *units, const char *description) {
        auto var = fo.addVar(name, type, dims);
        var.putAtt("units", units);
        var.putAtt("comment", description);
        set_netcdf_chunking_and_compression(var, chunks, 1);
        return var;
    };
    auto occurrence = add_field("beam_native_occurrence", netCDF::ncInt64, "index",
        "Zero-based row in this network acquisition. -1 means no unique occurrence");
    auto clock = add_field("beam_native_unix_sec", netCDF::ncDouble, "s since 1970-01-01 00:00:00 UTC",
        "Reconstructed detector sample time");
    auto residual = add_field("beam_native_residual_sec", netCDF::ncDouble, "s",
        "Reconstructed detector time minus common storage slot time");
    auto association = add_field("beam_native_association", netCDF::ncByte, "code",
        "-1=padding, 0=missing, 1=ambiguous, 2=outside pointing support, 3=pointed");
    auto az = add_field("beam_native_az_offset_rad", netCDF::ncDouble, "rad",
        "Detector-map tangent-plane Az evaluated at beam_native_unix_sec + beam_pointing_lookup_offset_sec");
    auto el = add_field("beam_native_el_offset_rad", netCDF::ncDouble, "rad",
        "Detector-map tangent-plane El evaluated at beam_native_unix_sec + beam_pointing_lookup_offset_sec");
    static_assert(static_cast<int>(BeamAssociation::missing) == 0 &&
                  static_cast<int>(BeamAssociation::ambiguous) == 1 &&
                  static_cast<int>(BeamAssociation::outside_pointing) == 2 &&
                  static_cast<int>(BeamAssociation::pointed) == 3);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const auto &bound_scope = ptcs.front().beam_native_support->scope();
    const double offset_sec = ptcs.front().beam_native_support->pointing_lookup_offset_sec();
    fo.putAtt("beam_pointing_lookup_offset_sec", netCDF::ncDouble, offset_sec);
    for (std::size_t scan = 0; scan < ptcs.size(); ++scan) {
        const auto &ptc = ptcs[scan];
        const auto &support = ptc.beam_native_support;
        const auto rows = ptc.scans.data.rows();
        if (!support || support->obsnum() != obsnum || support->pointing_lookup_offset_sec() != offset_sec ||
            support->scope().subobservation != bound_scope.subobservation || support->scope().scan != bound_scope.scan ||
            ptc.index.data != static_cast<Eigen::Index>(scan) ||
            rows <= 0 || static_cast<std::size_t>(rows) > width || ptc.flags.data.rows() != rows ||
            ptc.scans.data.cols() != cal.n_dets || ptc.flags.data.cols() != cal.n_dets) {
            throw std::logic_error("Missing or mismatched native support in BEAM TOD output");
        }
        const std::vector<std::size_t> scan_index{scan};
        const long long sub_id = support->scope().subobservation, acq_id = support->scope().scan;
        subobs.putVar(scan_index, {1}, &sub_id);
        acquisition.putVar(scan_index, {1}, &acq_id);
        for (std::size_t ni = 0; ni < networks.size(); ++ni) {
            const int nw = networks[ni];
            const auto [begin,end] = cal.nw_limits.at(nw);
            for (Eigen::Index det = begin; det < end; ++det) {
                if (support->detector_network(cal.apt, det, ptc.flags.data.col(det)) != nw)
                    throw std::logic_error("Wrong network in BEAM TOD output detector join");
            }
            const auto &samples = support->network_samples(nw);
            std::vector<long long> occurrences(width, -1);
            std::vector<signed char> codes(width, -1);
            std::vector<double> times(width, nan), residuals(width, nan), azimuth(width, nan), elevation(width, nan);
            for (Eigen::Index row = 0; row < rows; ++row) {
                const auto &s = samples.at(row);
                if (s.association != BeamAssociation::pointed && !ptc.flags.data.block(row,begin,1,end-begin).all()) {
                    throw std::logic_error("Live BEAM TOD output sample lacks native pointing");
                }
                occurrences[row] = s.native_row;
                codes[row] = static_cast<signed char>(s.association);
                times[row] = s.unix_sec;
                residuals[row] = s.residual_sec;
                azimuth[row] = s.az_rad;
                elevation[row] = s.el_rad;
            }
            const std::vector<std::size_t> start{ni,scan,0};
            occurrence.putVar(start, chunks, occurrences.data());
            association.putVar(start, chunks, codes.data());
            clock.putVar(start, chunks, times.data());
            residual.putVar(start, chunks, residuals.data());
            az.putVar(start, chunks, azimuth.data());
            el.putVar(start, chunks, elevation.data());
        }
    }
}

template <class Ptcs>
void put_detector_tod_signal_flags(
    netCDF::NcVar &signal_v,
    netCDF::NcVar &flags_v,
    const Ptcs &ptcs,
    const std::vector<int> &slot_scan_index,
    Eigen::Index n_dets,
    Eigen::Index n_slots,
    Eigen::Index n_samples_max,
    float fill_signal,
    signed char fill_flag) {
    std::vector<float> signal_block(
        static_cast<std::size_t>(n_slots) *
            static_cast<std::size_t>(n_samples_max),
        fill_signal);
    std::vector<signed char> flags_block(
        static_cast<std::size_t>(n_slots) *
            static_cast<std::size_t>(n_samples_max),
        fill_flag);

    for (Eigen::Index det = 0; det < n_dets; ++det) {
        std::fill(signal_block.begin(), signal_block.end(), fill_signal);
        std::fill(flags_block.begin(), flags_block.end(), fill_flag);
        for (Eigen::Index slot = 0; slot < n_slots; ++slot) {
            const auto meta_idx =
                beammap_detector_tod_selection::flat_detector_slot(
                    det, slot, n_slots);
            const int scan_1based = slot_scan_index[meta_idx];
            if (scan_1based <= 0) {
                continue;
            }
            const Eigen::Index scan_index =
                static_cast<Eigen::Index>(scan_1based - 1);
            if (scan_index < 0 ||
                scan_index >= static_cast<Eigen::Index>(ptcs.size())) {
                continue;
            }
            const auto &ptc = ptcs[scan_index];
            if (det >= ptc.scans.data.cols() ||
                det >= ptc.flags.data.cols()) {
                continue;
            }
            const Eigen::Index n_copy =
                std::min<Eigen::Index>(n_samples_max,
                                       ptc.scans.data.rows());
            for (Eigen::Index sample = 0; sample < n_copy; ++sample) {
                const auto data_idx =
                    static_cast<std::size_t>(slot) *
                        static_cast<std::size_t>(n_samples_max) +
                    static_cast<std::size_t>(sample);
                signal_block[data_idx] =
                    static_cast<float>(ptc.scans.data(sample, det));
                flags_block[data_idx] =
                    ptc.flags.data(sample, det)
                        ? static_cast<signed char>(1)
                        : static_cast<signed char>(0);
            }
        }

        std::vector<std::size_t> start = {
            static_cast<std::size_t>(det), 0, 0};
        std::vector<std::size_t> size = {
            1, static_cast<std::size_t>(n_slots),
            static_cast<std::size_t>(n_samples_max)};
        signal_v.putVar(start, size, signal_block.data());
        flags_v.putVar(start, size, flags_block.data());
    }
}

} // namespace beammap_detector_tod_netcdf_helpers
