#pragma once

#include <stdexcept>
#include <string_view>

namespace citlali::cli::detail {
// Only for the in-memory configured POINT handoff. Standalone diagnostics,
// retained intermediates and SCIENCE use the original full-evidence defaults.
struct PointRtcOptions {
    bool reuse = false;
    std::string_view transient = "full";
    bool trace = false;
};

inline PointRtcOptions point_rtc_options(bool eligible, bool verbose,
                                         const char *screen, const char *events) {
    if (!eligible) return {};
    PointRtcOptions result{!verbose, verbose ? "full" : "compact", screen || events};
    if (screen) {
        const std::string_view mode(screen);
        if (mode != "continue-v1" && mode != "repeat-v1")
            throw std::invalid_argument("Unknown POINT stable screen trial");
        result.reuse = mode == "continue-v1";
    }
    if (events) {
        const std::string_view mode(events);
        if (mode == "full") result.transient = "full";
        else if (mode == "compact") result.transient = "compact";
        else if (mode == "no-yaml") result.transient = "no-yaml";
        else throw std::invalid_argument("Unknown POINT transient trial");
    }
    return result;
}
} // namespace citlali::cli::detail
