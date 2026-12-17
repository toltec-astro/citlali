#pragma once

#include <citlali/core/pipeline/jinc_processing_provenance.h>

// Beammap PTC cleaning implementation detail.
// Include this only after Beammap has been declared.

#include <citlali/core/pipeline/beammap_mapmaking_policy.h>
#include <citlali/core/pipeline/map_grouping_policy.h>
#include <citlali/core/pipeline/output_policy.h>
#include <citlali/core/pipeline/reduction_config_accessors.h>
#include <citlali/core/pipeline/stage_profile.h>
#include <fstream>
#include <iomanip>

bool Beammap::subtract_beammap_model_for_ptc_scan(
    int scan_index, bool measurement_iter, citlali::pipeline::DetectorFruit &feedback) {
    if (!citlali::pipeline::mapmaking_enabled(*this) || !measurement_iter) {
        return false;
    }
    auto map_grouping =
        citlali::pipeline::active_map_grouping_name(*this);
    if (!citlali::pipeline::fruit_loops_config(*this).enabled) {
        logger->info("subtracting gaussian from tod");
        ptcproc.add_gaussian<timestream::TCProc::SourceType::NegativeGaussian>(
            ptcs[scan_index], params, telescope.pixel_axes, map_grouping,
            calib.apt, omb.pixel_size_rad, omb.n_rows, omb.n_cols);
        return false;
    }

    logger->info("subtracting map from tod");
    ptcproc.map_to_tod<timestream::TCProc::SourceType::NegativeMap>(
        omb, ptcs[scan_index], calib, ptcs[scan_index].map_indices.data,
        telescope.pixel_axes, map_grouping, nullptr,
        ptcs[scan_index].beam_native_support ? &feedback : nullptr);
    return true;
}

void Beammap::restore_beammap_model_for_ptc_scan(
    int scan_index, bool measurement_iter, citlali::pipeline::DetectorFruit &feedback) {
    if (!citlali::pipeline::mapmaking_enabled(*this) || !measurement_iter) {
        return;
    }
    auto map_grouping =
        citlali::pipeline::active_map_grouping_name(*this);
    if (!citlali::pipeline::fruit_loops_config(*this).enabled) {
        logger->info("adding gaussian to tod");
        ptcproc.add_gaussian<timestream::TCProc::SourceType::Gaussian>(
            ptcs[scan_index], params, telescope.pixel_axes, map_grouping,
            calib.apt, omb.pixel_size_rad, omb.n_rows, omb.n_cols);
        return;
    }

    if(ptcs[scan_index].beam_native_support) {
        feedback.apply(ptcs[scan_index],true);
        return;
    }
    logger->info("adding map to tod");
    ptcproc.map_to_tod<timestream::TCProc::SourceType::Map>(
        omb, ptcs[scan_index], calib, ptcs[scan_index].map_indices.data,
        telescope.pixel_axes, map_grouping);
}

void Beammap::remove_bad_beammap_dets_for_scan(int scan_index,
                                               bool locator_iter,
                                               bool detector_grouping) {
    // For detector-grouped beammaps, keep the locator pass permissive so
    // bright-source scans are less likely to be rejected before we have
    // any source-location estimate to feed back into later iterations.
    if (detector_grouping && locator_iter) {
        logger->info(
            "skipping remove_bad_dets on beammap locator iter {} for detector scan {}",
            current_iter, ptcs[scan_index].index.data + 1);
        return;
    }

    auto map_grouping =
        citlali::pipeline::active_map_grouping_name(*this);
    calib_scans[scan_index] = ptcproc.remove_bad_dets(
        ptcs[scan_index], calib_scans[scan_index], map_grouping);
}

void Beammap::apply_beammap_ptc_scan_weights(int scan_index,
                                             bool measurement_iter,
                                             bool detector_grouping,
                                             citlali::pipeline::BeamNoiseTrial *trial) {
    auto map_grouping =
        citlali::pipeline::active_map_grouping_name(*this);
    if (detector_grouping) {
        const auto &rfi_config =
            citlali::pipeline::beammap_config(*this).rfi_mask;
        auto rfi_summary = apply_rfi_sample_mask(ptcs[scan_index]);
        if (rfi_config.enabled) {
            if (rfi_summary.n_samples_flagged > 0 ||
                rfi_summary.n_det_rejected > 0) {
                logger->info(
                    "beammap rfi mask scan {}: masked {} samples across {}/{} detectors ({} rejected by max_flagged_fraction={:.4f})",
                    ptcs[scan_index].index.data + 1,
                    rfi_summary.n_samples_flagged,
                    rfi_summary.n_det_flagged,
                    rfi_summary.n_det_candidates,
                    rfi_summary.n_det_rejected,
                    rfi_config.max_flagged_fraction);
            }
            else {
                logger->debug(
                    "beammap rfi mask scan {}: no samples masked",
                    ptcs[scan_index].index.data + 1);
            }
        }

        const auto detector_weighting_mode =
            citlali::pipeline::beammap_config(*this)
                .detector_weighting_mode;
        const auto detector_weighting_mode_name =
            citlali::config::to_string(detector_weighting_mode);
        const bool use_ptc_weights =
            citlali::pipeline::use_beammap_detector_ptc_weights(
                detector_weighting_mode, measurement_iter);
        if (use_ptc_weights) {
            logger->info(
                "calculating detector-mode PTC weights for scan {} (mode={})",
                ptcs[scan_index].index.data + 1,
                detector_weighting_mode_name);
            ptcproc.calc_weights(ptcs[scan_index], calib_scans[scan_index].apt, telescope);
            if(trial)trial->limit(ptcs[scan_index].weights.data);
            calib_scans[scan_index] = ptcproc.reset_weights(
                ptcs[scan_index], calib_scans[scan_index], map_grouping);
        }
        else {
            // Constant weights remain the safest default for bright beammaps.
            ptcs[scan_index].weights.data.resize(ptcs[scan_index].scans.data.cols());
            ptcs[scan_index].weights.data.setOnes();
        }
        return;
    }

    logger->info("calculating weights for scan {}", ptcs[scan_index].index.data + 1);
    ptcproc.calc_weights(ptcs[scan_index], calib_scans[scan_index].apt, telescope);
    calib_scans[scan_index] = ptcproc.reset_weights(
        ptcs[scan_index], calib_scans[scan_index], map_grouping);
}

Beammap::AuditInterval Beammap::process_beammap_ptc_scan(
    int scan_index, bool locator_iter, bool measurement_iter,
    bool detector_grouping,
    const std::shared_ptr<std::mutex> &ptc_line_audit_mutex,
    citlali::pipeline::PtcEigensolve solver, citlali::pipeline::BeamNoiseTrial *trial) {
    citlali::pipeline::DetectorFruit feedback;
    const bool model_subtracted_for_ptc_line_audit =
        subtract_beammap_model_for_ptc_scan(scan_index, measurement_iter, feedback);

    AuditInterval interval;
    {
        // Native filters, FFTs and calibration data belong to one scan.
        // RTCProc synchronizes its scan-keyed diagnostic maps internally.
        // Keep serialization for the legacy path and external FFT planners.
        std::unique_lock<std::mutex> lock(*ptc_line_audit_mutex, std::defer_lock);
#if defined(EIGEN_FFTW_DEFAULT) || defined(EIGEN_MKL_DEFAULT)
        lock.lock();
#else
        if (!ptcs[scan_index].beam_native_support) lock.lock();
#endif
        interval.first = std::chrono::steady_clock::now();
        apply_model_protected_ptc_line_audit(
            ptcs[scan_index], calib_scans[scan_index],
            model_subtracted_for_ptc_line_audit);
        interval.second = std::chrono::steady_clock::now();
    }

    logger->info("processed time chunk processing for scan {}", scan_index + 1);
    auto map_grouping =
        citlali::pipeline::active_map_grouping_name(*this);
    if(trial)trial->learn(ptcproc,ptcs[scan_index],calib_scans[scan_index].apt,measurement_iter);
    ptcproc.run(
        ptcs[scan_index], ptcs[scan_index], calib_scans[scan_index],
        telescope.pixel_axes, map_grouping, solver);

    restore_beammap_model_for_ptc_scan(scan_index, measurement_iter, feedback);
    remove_bad_beammap_dets_for_scan(scan_index, locator_iter, detector_grouping);
    apply_beammap_ptc_scan_weights(scan_index, measurement_iter, detector_grouping,trial);
    auto &chunk = ptcs[scan_index];
    independent_beam::for_excluded(calib_scans[scan_index].apt, [&](Eigen::Index c) {
        if (!chunk.flags.data.col(c).all()) throw std::runtime_error("Excluded detector has live samples");
        chunk.weights.data(c) = 0.;
    });

    if(trial)trial->measure(ptcproc,chunk,calib_scans[scan_index].apt);
    citlali::pipeline::record_jinc_ptc_scan_state_if_available(
        *this, ptcs[scan_index], calib_scans[scan_index].apt,
        ptcs[scan_index].map_indices.data);

    logger->debug("calculating stats");
    diagnostics.calc_stats(ptcs[scan_index]);
    return interval;
}

void Beammap::run_beammap_ptc_cleaning_pass(bool locator_iter,
                                            bool measurement_iter,
                                            bool detector_grouping,
    citlali::pipeline::StageProfileCollector &stage_profile) {
    // The observation creates exactly one task per scan. Verify ownership
    // before dispatch, since the summary and statistics keys are scan indices.
    if (ptcs.size() != calib_scans.size() || scan_in_vec.size() != ptcs.size() ||
        scan_out_vec.size() != ptcs.size())
        throw std::logic_error("BEAM cleaning scan roster mismatch");
    for (std::size_t i = 0; i < ptcs.size(); ++i) {
        if (scan_in_vec[i] != static_cast<int>(i) ||
            ptcs[i].index.data != scan_in_vec[i])
            throw std::logic_error("BEAM cleaning scan ownership mismatch");
    }
    const bool native_support = !ptcs.empty() && bool(ptcs.front().beam_native_support);
    for (const auto &chunk : ptcs) {
        if (bool(chunk.beam_native_support) != native_support)
            throw std::logic_error("Inconsistent BEAM native support across scans");
    }
    ptcproc.configure_beam_source_protection(detector_grouping, native_support);
    const auto *experiment = std::getenv("BEAM_INTERPOLATION_TRIAL");
    const auto treatment = citlali::pipeline::beam_treatment(experiment);
    logger->info("BEAM pass={} source_protection={} cleaning_radius_arcsec={} "
                 "weight_radius_arcsec={} reference_cap={}",
                 current_iter, ptcproc.explicit_detector_centers
                    ? "registered_or_feedback_v1" : "legacy_map_center",
                 ptcproc.mask_radius_arcsec, ptcproc.source_mask_radius_arcsec,
                 treatment == citlali::pipeline::BeamTreatment::weighting ? "on" : "off");
    // An explicit benchmark uses this same executable for both arms.
    // Normal BEAM never opens a group trace.
    const auto *arm=std::getenv("BEAM_PCA_BENCHMARK");
    std::vector<citlali::pipeline::BeamNoiseTrial> trials;
    if(experiment) {
        if(arm || !detector_grouping || ptcs.empty() || !ptcs.front().beam_native_support ||
           ptcproc.weighting_type!="full" || ptcproc.mask_radius_arcsec!=15. ||
           ptcproc.source_mask_radius_arcsec!=15. ||
           citlali::pipeline::beammap_config(*this).detector_weighting_mode!=
                citlali::config::BeammapDetectorWeightingMode::ptc_after_iter0)
            throw std::invalid_argument("Expected native 15 arcsec BEAM noise trial with full weights after M0");
        trials.resize(ptcs.size());
        for(auto &trial:trials)trial.treatment=treatment;
    }
    auto solver=citlali::pipeline::PtcEigensolve::leading_plus_four;
    if(arm) {
        if(ptcs.empty() || !ptcs.front().beam_native_support ||
           (std::string(arm)!="full" && std::string(arm)!="seven"))
            throw std::invalid_argument("Expected native BEAM PCA benchmark full or seven");
        if(std::string(arm)=="full")solver=citlali::pipeline::PtcEigensolve::full;
    }
    std::vector<AuditInterval> intervals(ptcs.size());
    auto ptc_line_audit_mutex = std::make_shared<std::mutex>();

    const auto profile_scope =
        citlali::pipeline::profile_stage(stage_profile,
            "beammap.ptc.cleaning", logger,
            "iter=" + std::to_string(current_iter) +
                " phase=" + beammap_iter_phase_name(current_iter));
    grppi::map(tula::grppi_utils::dyn_ex(omb.parallel_policy), scan_in_vec, scan_out_vec, [&](auto i) {
        intervals[i] = process_beammap_ptc_scan(
            i, locator_iter, measurement_iter, detector_grouping,
            ptc_line_audit_mutex,solver,experiment ? &trials[i] : nullptr);
        return 0;
    });

    if(experiment) {
        const auto profile=stage_profile.output_path();
        if(profile.empty())throw std::runtime_error("Missing BEAM trial profile directory");
        std::ofstream evidence;
        evidence.exceptions(std::ios::failbit | std::ios::badbit);
        evidence.open(std::filesystem::path(profile).parent_path() /
                      ("beam-noise-"+std::to_string(current_iter)+".tsv"));
        evidence<<"arm\tpass\tscan\tnw\tmeasurement\tactive\tunknown\tsamples\tin_known_disk\torigin_only"
                  "\tpositive\tlimited\tunavailable\tafter_reset\tweighted_samples\tweighted_in_known_disk\n";
        for(std::size_t i=0;i<trials.size();++i)for(const auto &[nw,c]:trials[i].networks)
            evidence<<experiment<<'\t'<<current_iter<<'\t'<<i<<'\t'<<nw<<'\t'<<measurement_iter
                    <<'\t'<<c.active<<'\t'<<c.unknown<<'\t'<<c.samples<<'\t'<<c.protected_samples
                    <<'\t'<<c.origin_only<<'\t'<<c.positive<<'\t'<<c.limited<<'\t'<<c.unavailable<<'\t'<<c.after_reset
                    <<'\t'<<c.weighted_samples<<'\t'<<c.weighted_crossings<<'\n';
        evidence.close();
    }
    if(arm) {
        const auto profile=stage_profile.output_path();
        if(profile.empty())throw std::runtime_error("Missing PCA benchmark profile directory");
        std::ofstream out;
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.open(std::filesystem::path(profile).parent_path() /
                 ("beam-pca-"+std::to_string(current_iter)+".tsv"));
        out<<"arm\tpass\tscan_index\tnw\tband\tgrouping\tgroup_key\tsupplied\tactive\teligible"
              "\tcut\trank\troute\tsolve_s\tgroup_s\n"<<std::setprecision(17);
        for(std::size_t i=0;i<ptcs.size();++i) {
            for(const auto &g:ptcproc.snapshot_pca_realization_summary(i)) {
                const auto &s=g.stats;
                out<<arm<<'\t'<<current_iter<<'\t'<<i<<'\t'<<g.network<<'\t'
                   <<g.array_index<<'\t'<<g.grouping<<'\t'<<g.group_key<<'\t'
                   <<s.supplied<<'\t'<<s.active<<'\t'<<s.eligible<<'\t'
                   <<g.configured_cut<<'\t'<<g.applied_cut<<'\t'<<s.route<<'\t'
                   <<s.solve_s<<'\t'<<s.group_s<<'\n';
            }
        }
        out.close();
    }

    // Union of intervals gives elapsed wall time with at least one audit
    // active. Worker seconds overlap. Neither number is additive to cleaning.
    if (!intervals.empty()) {
        std::sort(intervals.begin(), intervals.end());
        auto end = intervals.front().first;
        std::chrono::duration<double> active{}, workers{};
        for (const auto &[a, b] : intervals) {
            workers += b - a;
            if (b > end) active += b - std::max(a, end);
            end = std::max(end, b);
        }
        stage_profile.record("beammap.ptc.line_audit",
            "iter=" + std::to_string(current_iter) +
            " scans=" + std::to_string(intervals.size()) +
            " worker_s=" + std::to_string(workers.count()), active.count(), logger);
    }
}
