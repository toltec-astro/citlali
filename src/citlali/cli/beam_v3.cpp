#include "beam_v3.h"

#include <citlali/core/cli/standard_reduction_execution.h>
#include <citlali/core/timestream/beam_readout.h>
#include <iostream>
#include <stdexcept>

namespace citlali::cli {
int run_beam_v3(const tula::config::YamlConfig &runtime,
                const std::shared_ptr<spdlog::logger> &logger) {
    session::ReductionSession session;
    const auto result = session.run([&](auto &profile) {
        auto loaded = load_merged_yaml_config_files(runtime, logger);
        auto &config = loaded.config;
        if (read_reduction_type_config(config) != "beammap")
            throw std::invalid_argument("--beam-v3 requires runtime.reduction_type=beammap");
        for (const auto *key : {"BEAM_V3_PACKETS", "BEAM_V3_LEDGER", "BEAM_V3_SITES"})
            (void)independent_beam::input(key);
        (void)independent_beam::parse_pointing_lookup_offset_sec(
            std::getenv("BEAM_POINTING_LOOKUP_OFFSET_US"));
        auto coordinator = make_io_coordinator_from_config<StandardIOCoordinator>(config);
        auto processor = StandardBeammapTodProcessor::from_config(config);
        return run_standard_reduction_processor_session<
            StandardBeammapTodProcessor, StandardBeammapTodProcessor,
            StandardPointingTodProcessor, StandardKidsDataProcessor>(
                processor, coordinator, config, loaded.filepaths, profile, logger);
    });
    report_reduction_result_diagnostics(result, std::cerr);
    return reduction_result_exit_code(result);
}
}  // namespace citlali::cli
