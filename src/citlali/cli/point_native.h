#pragma once
#include <citlali/core/point/fruit_loop.h>
#include <citlali/core/pipeline/timestream_cal_atmosphere.h>
#include <filesystem>
#include <functional>
#include <string>

namespace citlali::cli::native_point {
namespace fs = std::filesystem;
// Synchronous health (0), then M0..Mn (1..n+1). The session owns all
// calibrated streams and verifies original inputs after the last consumer.
using Apply = std::function<void(int, const fs::path &, const fs::path &,
                                 const std::string &)>;
using Reduce = std::function<point::LoopResult(const Apply &)>;
point::LoopResult execute(const fs::path &work, unsigned workers,
                          const std::string &observation_sha,
                          const Reduce &reduce, std::optional<pipeline::PointAtmosphere> atmosphere);
point::LoopResult drive(const fs::path &work, const std::string &observation,
                        int budget, int workers, const Apply &apply);
int run(const fs::path &config, const fs::path &profiles);
} // namespace citlali::cli::native_point
