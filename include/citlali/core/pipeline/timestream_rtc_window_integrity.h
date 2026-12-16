#pragma once

#include <citlali/core/pipeline/timestream_rtc_jump_reassessment.h>
#include <stdexcept>

namespace citlali::pipeline {
// The event policy may widen its invalid interval when a background is
// unavailable. A numerical overflow must remain visible before that mask can
// be interpreted as insufficient physical sample support downstream.
inline void require_finite_window_background(const RtcEventCoordinateBackground &fit,
                                            const RtcEventRecovery &recovery) {
    if (fit.support_cause == RtcEventFitCause::nonfinite ||
        fit.pre_scale_fit.cause == RtcEventFitCause::nonfinite ||
        fit.cubic.cause == RtcEventFitCause::nonfinite ||
        fit.cubic_with_offset.cause == RtcEventFitCause::nonfinite ||
        recovery.cause == RtcEventRecoveryCause::nonfinite)
        throw std::overflow_error("RTC window support: nonfinite event background or recovery");
}

inline void require_finite_window_short_fit(const RtcJumpShortFit &fit) {
    if (fit.cause == RtcJumpShortFitCause::nonfinite ||
        fit.pre_scale_fit.cause == RtcEventFitCause::nonfinite ||
        fit.cubic_with_offset.cause == RtcEventFitCause::nonfinite)
        throw std::overflow_error("RTC window support: nonfinite short jump fit");
}
} // namespace citlali::pipeline
