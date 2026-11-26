#pragma once

// Beammap-owned, observation-local diagnostic. Include after Beammap.
#include <fstream>
#include <stdexcept>

YAML::Node Beammap::beammap_terminal_convergence_diagnostic() const {
    const auto &config = citlali::pipeline::beammap_config(*this);
    YAML::Node result;
    result["schema_version"] = "citlali-beammap-terminal-diagnostic-v1";
    result["assessment_kind"] = "diagnostic_only";
    result["source_version"] = CITLALI_GIT_VERSION;
    result["completed_iteration"] = static_cast<long long>(current_iter);
    result["previous_iteration"] = current_iter > 0
        ? YAML::Node(static_cast<long long>(current_iter - 1)) : YAML::Node();
    result["completed_phase"] = beammap_iter_phase_name(current_iter);
    result["previous_phase"] = current_iter > 0
        ? beammap_iter_phase_name(current_iter - 1) : "unavailable";
    result["phase_strategy_enabled"] = config.phase_strategy.enabled;
    result["consecutive_measurement_pair"] = current_iter > 0 &&
        is_beammap_measurement_iter(current_iter) &&
        is_beammap_measurement_iter(current_iter - 1);
    result["termination_reason"] = "maximum_iterations";
    result["max_iterations"] = config.iteration.max_iterations;
    result["tolerance"] = config.iteration.tolerance;
    result["aperture_radius_arcsec"] = config.iteration.convergence_radius_arcsec;
    result["minimum_valid_pixels"] = std::max(8, map_fitter.n_params + 1);
    result["legacy_state_changed"] = false;
    result["legacy_converge_iter_semantics"] =
        "next-loop counter on freeze; meaningful only when legacy_converged=true";

    const bool detector_identity =
        citlali::pipeline::mapmaking_config(*this).grouping ==
            citlali::config::MapGrouping::detector &&
        map_indices.n_maps == calib.n_dets;
    result["identity_kind"] = detector_identity ? "detector" : "map_only";
    const char *skip = nullptr;
    if (!citlali::pipeline::mapmaking_enabled(*this)) skip = "mapmaking_disabled";
    else if (!(config.iteration.tolerance > 0.0)) skip = "tolerance_disabled";
    else if (current_iter <= 0 || !is_beammap_measurement_iter(current_iter))
        skip = "no_previous_comparable_map";

    Eigen::Index assessed = 0, passed = 0, invalid = 0, frozen = 0;
    YAML::Node rows(YAML::NodeType::Sequence);
    for (Eigen::Index i = 0; i < map_indices.n_maps; ++i) {
        YAML::Node row;
        row["map_index"] = static_cast<long long>(i);
        for (const auto *key : {"uid", "array", "nw"}) {
            const auto it = calib.apt.find(key);
            row[key] = detector_identity && it != calib.apt.end() &&
                i < it->second.size() && std::isfinite(it->second(i))
                ? YAML::Node(it->second(i)) : YAML::Node();
        }
        const bool already_frozen = i < converged.size() && converged(i);
        row["legacy_converged"] = already_frozen;
        row["legacy_converge_iter"] = i < converge_iter.size()
            ? YAML::Node(converge_iter(i)) : YAML::Node();
        row["assessed"] = !already_frozen && skip == nullptr;
        row["passed"] = YAML::Node();
        row["delta"] = YAML::Node();
        row["valid_pixels"] = YAML::Node();
        row["metric_reason"] = already_frozen ? "already_frozen" :
            (skip ? skip : "not_assessed");
        row["previous_iteration"] = YAML::Node();
        row["completed_iteration"] = YAML::Node();
        row["center_source"] = "unavailable";
        row["previous_weight_used"] = false;
        row["current_weight_used"] = false;
        if (already_frozen) ++frozen;
        if (!already_frozen && skip == nullptr) {
            ++assessed;
            citlali::engine_detail::beammap::ConvergenceMetricDiagnostic detail;
            const double delta = calc_beammap_convergence_delta(i, &detail);
            const bool finite = std::isfinite(delta);
            const bool pass = finite && delta <= config.iteration.tolerance;
            row["passed"] = pass;
            if (finite) row["delta"] = delta;
            row["metric_reason"] = detail.reason;
            row["valid_pixels"] = static_cast<long long>(detail.valid_pixels);
            row["center_source"] = detail.center_source;
            row["previous_weight_used"] = detail.previous_weight_used;
            row["current_weight_used"] = detail.current_weight_used;
            row["previous_iteration"] = static_cast<long long>(current_iter - 1);
            row["completed_iteration"] = static_cast<long long>(current_iter);
            passed += pass;
            invalid += !finite;
        }
        rows.push_back(row);
    }
    result["assessed_count"] = static_cast<long long>(assessed);
    result["passing_count"] = static_cast<long long>(passed);
    result["invalid_count"] = static_cast<long long>(invalid);
    result["already_frozen_count"] = static_cast<long long>(frozen);
    result["rows"] = rows;
    return result;
}

void Beammap::write_beammap_terminal_convergence_diagnostic() const {
    const auto diagnostic = beammap_terminal_convergence_diagnostic();
    // Observation directory already belongs to the ordinary output lifecycle.
    const auto path = std::filesystem::path(output_paths.obsnum_dir_name) /
        "raw" / "beammap_terminal_convergence_diagnostic.yaml";
    YAML::Emitter emitter;
    emitter.SetDoublePrecision(std::numeric_limits<double>::max_digits10);
    emitter << diagnostic;
    if (!emitter.good()) {
        throw std::runtime_error("cannot serialize terminal convergence diagnostic");
    }
    std::ofstream output;
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output.open(path);
    output << emitter.c_str() << '\n';
    output.close();
    logger->info(
        "terminal convergence diagnostic-only: completed={} previous={} "
        "assessed={} passing={} invalid={} already_frozen={} file={}; "
        "legacy convergence and stopping state unchanged",
        current_iter, current_iter - 1,
        diagnostic["assessed_count"].as<long long>(),
        diagnostic["passing_count"].as<long long>(),
        diagnostic["invalid_count"].as<long long>(),
        diagnostic["already_frozen_count"].as<long long>(), path.string());
}
