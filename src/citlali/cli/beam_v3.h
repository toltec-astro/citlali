#pragma once

#include <memory>
#include <spdlog/spdlog.h>
#include <tula/config/yamlconfig.h>

namespace citlali::cli {
int run_beam_v3(const tula::config::YamlConfig &runtime,
                const std::shared_ptr<spdlog::logger> &logger);
}
