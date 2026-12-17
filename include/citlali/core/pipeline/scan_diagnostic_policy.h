#pragma once

#include <citlali/core/config/runtime_config.h>
#include <stdexcept>
#include <string_view>

namespace citlali::pipeline {

// Optional scan x detector NetCDF only. Leave scientific observers, selected
// TOD, compact exclusion records and required map products independent.
struct ScanDiagnosticPolicy {
    bool rtc;
    bool ptc;
};

inline ScanDiagnosticPolicy scan_diagnostic_policy(
    config::ReductionType mode, bool native_required, const char *request) {
    if (native_required) return {false, false};
    if (mode == config::ReductionType::oof) return {true, true};
    const std::string_view value = request ? request : "off";
    if (value == "off") return {false, false};
    if (value == "rtc") return {true, false};
    if (value == "ptc") return {false, true};
    if (value == "all") return {true, true};
    throw std::invalid_argument(
        "CITLALI_SCAN_DIAGNOSTICS must be off, rtc, ptc or all");
}

}  // namespace citlali::pipeline
