#pragma once

#include <fstream>
#include <stdexcept>

#include <citlali/core/pipeline/timing_gap_log_file.h>
#include <citlali/core/pipeline/timing_gap_policy.h>

namespace citlali::pipeline {

template <class Engine, class Logger>
void record_timing_gaps_if_needed(const Engine &engine, const Logger &logger) {
    if (has_timing_gaps(engine)) {
        warn_timing_gaps_found(engine, logger);
        if (should_write_timing_gaps_log(engine)) {
            write_timing_gaps_log_file(engine, logger);
        }
    }
}

template <class Engine, class Logger>
void record_reduction_observation_timing_gaps_if_needed(
    const Engine &engine, const Logger &logger) {
    record_timing_gaps_if_needed(engine, logger);
    // Clock evidence is required even without gaps and with verbose logs off.
    if constexpr (requires { engine.alignment.clock_evidence; }) {
        if (engine.alignment.clock_evidence.empty()) return;
        const auto path = engine.output_paths.obsnum_dir_name + "/native-epochs.txt";
        std::ofstream stream(path);
        for (const auto &entry : engine.alignment.clock_evidence)
            stream << entry.record() << '\n';
        stream.close();
        if (!stream) throw std::runtime_error("cannot write " + path);
    }
}

}  // namespace citlali::pipeline
