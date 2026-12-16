#include <citlali_config/config.h>
#include "point_native.h"
#include <citlali_config/gitversion.h>
#include <citlali_config/default_config.h>
#include <tula/logging.h>

#include <cstdlib>
#include <iostream>

#include <citlali/core/cli/argument_parsing.h>
#include <citlali/core/cli/canonical_apt_contract_protocol_v1.h>
#include <citlali/core/cli/canonical_apt_contract_protocol_v2.h>
#include <citlali/core/cli/default_config_dump.h>
#include <citlali/core/cli/exception_reporting.h>
#include <citlali/core/cli/process_control.h>
#include <citlali/core/cli/run_environment.h>
#include <citlali/core/cli/default_development_execution.h>
#include <citlali/core/provenance/deployment_identity.h>

using rc_t = citlali::cli::RuntimeConfig;

// @brief Run citlali reduction.
/// @param rc The runtime config.
int run(const rc_t &rc) {
    auto run_environment = citlali::cli::configure_citlali_cli_run_environment();
    auto logger = run_environment.logger;
    // set pattern for logger
    //spdlog::set_pattern("[%H:%M:%S %z] [%s] %v");

    // start the main process
    auto exitcode = citlali::cli::load_and_run_successor_development(rc, logger);

    // re-enable default logger
    citlali::cli::restore_citlali_cli_run_environment(run_environment);

    return exitcode;
}

int main(int argc, char *argv[]) {
    // The versioned contract protocol is a clean machine boundary. Dispatch
    // it before default-config handling, logging, ordinary argument parsing,
    // or any reduction configuration is initialized.
    if (const auto protocol_exit =
            citlali::cli::canonical_apt_contract_protocol_v2::
                dispatch_if_requested(argc, argv, std::cin, std::cout)) {
        return *protocol_exit;
    }
    if (const auto protocol_exit =
            citlali::cli::canonical_apt_contract_protocol_v1::
                dispatch_if_requested(argc, argv, std::cin, std::cout)) {
        return *protocol_exit;
    }
     // to do the dump_config, we need to make sure the output is
    // not contaminated with any logging message. Therefore this has
    // to go first
    if (citlali::cli::dump_default_config_if_requested(
            argc, argv, CITLALI_GIT_VERSION, CITLALI_BUILD_TIMESTAMP,
            citlali::cli::successor_default_config)) {
        return EXIT_SUCCESS;
    }
    // now with normal CLI interface
    return citlali::cli::run_with_exception_reporting([&]() {
        tula::logging::init();
        citlali::provenance::require_runtime_deployment_matches_build();
        if (argc >= 2 && std::string(argv[1]) == "--point") {
            if (argc != 4)
                throw std::invalid_argument("usage: citlali --point CONFIG RTC_PROFILE_DIRECTORY");
            return citlali::cli::native_point::run(argv[2], argv[3]);
        }
        auto rc = citlali::cli::parse_args(argc, argv);
        SPDLOG_INFO("rc {}", rc.pformat());
        return citlali::cli::run_configured_process(
            rc, [](const auto &runtime_config) { return run(runtime_config); },
            std::cout);
    });
}
