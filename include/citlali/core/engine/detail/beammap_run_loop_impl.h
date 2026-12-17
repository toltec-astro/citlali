#pragma once

// Beammap implementation detail.
// Include this only after Beammap has been declared.

#include <citlali/core/engine/detail/beammap_mapmaking_stage_impl.h>
#include <citlali/core/engine/detail/beammap_ptc_cleaning_impl.h>
#include <citlali/core/engine/detail/beammap_fit_stage_impl.h>
#include <citlali/core/pipeline/beammap_provenance_lifecycle.h>
#include <citlali/core/pipeline/noise_execution_plan.h>
#include <citlali/core/pipeline/fruit_pass.h>
#include <citlali/core/pipeline/output_policy.h>
#include <citlali/core/pipeline/reduction_config_accessors.h>

bool Beammap::update_beammap_convergence_state(
    citlali::pipeline::StageProfileCollector &stage_profile) {
    (void)stage_profile;
    if (!has_completed_beammap_measurement_iter(current_iter)) {
        return false;
    }

    // only do convergence test if tolerance is above zero, otherwise run all iterations
    const auto &iteration_config =
        citlali::pipeline::beammap_config(*this).iteration;
    if (citlali::pipeline::mapmaking_enabled(*this) &&
        iteration_config.tolerance > 0) {
        // loop through maps and check if it is converged
        logger->info("checking convergence in fitted-source aperture radius={:.3f} arcsec",
                     iteration_config.convergence_radius_arcsec);
        const auto convergence_profile_scope =
            citlali::pipeline::profile_stage(stage_profile,
                "beammap.convergence", logger,
                "completed_iter=" + std::to_string(current_iter - 1) +
                    " radius_arcsec=" +
                    std::to_string(
                        iteration_config.convergence_radius_arcsec));
        Eigen::VectorXd convergence_delta =
            Eigen::VectorXd::Constant(map_indices.n_maps, std::numeric_limits<double>::quiet_NaN());
        grppi::map(tula::grppi_utils::dyn_ex(omb.parallel_policy), det_in_vec, det_out_vec, [&](auto i) {
            if (!converged(i)) {
                const double delta = calc_beammap_convergence_delta(i);
                convergence_delta(i) = delta;
                if (std::isfinite(delta) &&
                    delta <= iteration_config.tolerance) {
                    // set as converged
                    converged(i) = true;
                    // set convergence iteration
                    converge_iter(i) = current_iter;
                }
            }
            return 0;
        });

        Eigen::Index n_delta_finite = 0;
        Eigen::Index n_delta_invalid = 0;
        double max_delta = 0.0;
        for (Eigen::Index i = 0; i < convergence_delta.size(); ++i) {
            if (std::isfinite(convergence_delta(i))) {
                n_delta_finite++;
                max_delta = std::max(max_delta, convergence_delta(i));
            }
            else if (!converged(i)) {
                n_delta_invalid++;
            }
        }

        logger->info(
            "{} maps cumulatively frozen after completed iter {} versus previous {} "
            "(legacy_converge_iter={} finite_metrics={} invalid_metrics={} max_delta={})",
            (converged.array() == true).count(), current_iter - 1, current_iter - 2,
            current_iter,
            n_delta_finite, n_delta_invalid, max_delta);

        // stop if all maps converged
        if ((converged.array() == true).all()) {
            logger->info("all maps converged");
            return true;
        }
    }
    else {
        logger->info("bypassing convergence check");
    }
    return false;
}

bool Beammap::advance_beammap_iteration_state(
    citlali::pipeline::StageProfileCollector &stage_profile) {
    bool keep_going = true;

    // Observe the terminal pair before incrementing the counter or updating
    // previous-fit state. This never changes convergence/freezing decisions.
    const auto step = citlali::pipeline::FruitPass::from_map_count(current_iter,
        citlali::pipeline::beammap_config(*this).iteration.max_iterations);
    if (step.terminal())write_beammap_terminal_convergence_diagnostic();

    // The legacy completed-count field is also used in terminal receipts.
    current_iter = step.terminal() ? step.index()+1 : step.next().index();
    if (!step.terminal()) {
        // check if all detectors are converged
        if ((converged.array() == true).all()) {
            logger->info("all maps converged");
            keep_going = false;
        }
        else if (update_beammap_convergence_state(stage_profile)) {
            keep_going = false;
        }

        // set previous iteration fits to current iteration fits
        p0 = params;
        perror0 = perrors;
    }
    else {
        logger->info("max iteration reached");
        keep_going = false;
    }

    return keep_going;
}

void Beammap::write_or_clear_beammap_ptc_products_for_iter(int completed_iter,
                                                           bool keep_going,
    citlali::pipeline::StageProfileCollector &stage_profile) {
    const bool beammap_iter_is_final = !keep_going;
    // The default is the actual last attempted iteration, including early
    // convergence, so the saved PTC reflects the final cleaning state.
    const int beammap_tod_output_iter =
        citlali::pipeline::default_beammap_tod_output_iter();
    const bool write_beammap_ptc_this_iter =
        (beammap_tod_output_iter < 0 && beammap_iter_is_final) ||
        (beammap_tod_output_iter >= 0 && completed_iter == beammap_tod_output_iter);
    if (write_beammap_ptc_this_iter) {
        write_beammap_ptc_products(completed_iter, stage_profile);
    }
    else {
        clear_beammap_ptc_diagnostics();
    }
}

template <class KidsProc, class RawObs>
void Beammap::run_loop(
    KidsProc &kidsproc, RawObs &rawobs,
    citlali::pipeline::StageProfileCollector &stage_profile) {
    // variable to control iteration
    bool keep_going = true;

    // declare random number generator
    boost::random::mt19937 eng{citlali::pipeline::noise_random_seed};

    // boost random number generator (0,1)
    boost::random::uniform_int_distribution<> rands{0,1};
    const bool detector_grouping =
        citlali::pipeline::mapmaking_config(*this).grouping ==
        citlali::config::MapGrouping::detector;
    const auto &phase_config =
        citlali::pipeline::beammap_config(*this).phase_strategy;

    log_beammap_masking_config();

    // iterative loop
    while (keep_going) {
        const bool locator_iter = is_beammap_locator_iter(current_iter);
        const bool measurement_iter = is_beammap_measurement_iter(current_iter);
        const bool first_measurement_iter = is_beammap_first_measurement_iter(current_iter);
        citlali::pipeline::begin_beammap_internal_iteration_if_available(
            *this, current_iter, locator_iter, measurement_iter,
            first_measurement_iter,
            (converged.array() == false).count());
        logger->info(
            "starting iter {} phase={} locator_iter={} measurement_start_iter={}",
            current_iter, beammap_iter_phase_name(current_iter),
            phase_config.locator_iter, phase_config.measurement_start_iter);

        const bool rerun_source_aware_rtc =
            maybe_run_beammap_source_aware_rtc(
                kidsproc, rawobs, first_measurement_iter, detector_grouping,
                stage_profile);
        citlali::pipeline::record_beammap_source_aware_rtc_if_available(
            *this, rerun_source_aware_rtc);

        {
            const auto setup = citlali::pipeline::profile_stage(
                stage_profile, "beammap.iteration.prepare", logger,
                "iter=" + std::to_string(current_iter));
            prepare_beammap_iteration_state(
                rerun_source_aware_rtc, measurement_iter, first_measurement_iter,
                detector_grouping);
        }

        // cleaning (separate from mapmaking loop due to jinc mapmaking parallelization)
        run_beammap_ptc_cleaning_pass(
            locator_iter, measurement_iter, detector_grouping,
            stage_profile);

        run_beammap_mapmaking_stage(
            locator_iter, measurement_iter, detector_grouping, rands, eng,
            stage_profile);

        const int completed_iter = current_iter;
        keep_going = advance_beammap_iteration_state(stage_profile);
        write_or_clear_beammap_ptc_products_for_iter(
            completed_iter, keep_going, stage_profile);
        auto termination_reason =
            citlali::pipeline::BeammapTerminationReason::none;
        if (!keep_going) {
            termination_reason =
                current_iter >= static_cast<Eigen::Index>(
                    citlali::pipeline::beammap_config(*this)
                        .iteration.max_iterations)
                    ? citlali::pipeline::BeammapTerminationReason::maximum_iterations
                    : citlali::pipeline::BeammapTerminationReason::all_maps_converged;
        }
        citlali::pipeline::complete_beammap_internal_iteration_if_available(
            *this, (converged.array() == true).count(),
            termination_reason);
    }
}
