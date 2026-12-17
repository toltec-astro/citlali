#pragma once

// Beammap mapmaking stage implementation detail.
// Include this only after Beammap has been declared.

#include <citlali/core/pipeline/beammap_map_population.h>
#include <citlali/core/pipeline/runtime_policy.h>

#include <cstdlib>

void Beammap::populate_beammap_maps(
    citlali::config::MapGrouping mapmaking_grouping,
    citlali::config::MapMethod mapmaking_method,
    const Eigen::Matrix<bool, Eigen::Dynamic, 1> *active_maps,
    bool update_progress) {
    tula::logging::progressbar pb(
        [&](const auto &msg) { logger->info("{}", msg); }, 100,
        "PTC progress ");
    const bool make_noise_maps =
        citlali::pipeline::noise_maps_enabled(*this);

    mapmaking::BeamMapWork work;
    const auto *mode = std::getenv("CITLALI_BEAM_MAP_WORK");
    // Only the ordered detector loop uses the inner thread budget.
    // Each scan still has to prove independent destinations at the consumer.
    if (mode || (citlali::config::is_detector_map_grouping(mapmaking_grouping) &&
                 citlali::config::is_naive_map_method(mapmaking_method) && !make_noise_maps)) {
        work.budget = mapmaking::BeamMapWork::runtime_budget(
            mode, map_parallel_policy, citlali::pipeline::runtime_thread_count(*this));
        if (!mode && work.budget > 1) mode = "parallel";
    }
    citlali::pipeline::populate_beammap_maps_production(
        mapmaking_grouping, mapmaking_method, map_parallel_policy, jinc_mm,
        naive_mm, omb, cmb, ptcs, calib_scans, scan_in_vec, scan_out_vec,
        telescope, calib.apt["array"], make_noise_maps, active_maps, logger,
        [&] {
            if (update_progress) {
                pb.count(telescope.scan_indices.cols(), 1);
            }
        }, mode ? &work : nullptr);
    if (mode) {
        logger->info("beam_map_work mode={} budget={} scans={} parallel_scans={} "
                     "peak_active={} gather_s={} sparse_s={} check_s={} merge_s={}",
                     mode, work.budget, work.scans, work.parallel_scans, work.peak_active,
                     work.gather_s, work.sparse_s, work.check_s, work.merge_s);
    }
}
