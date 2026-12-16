#pragma once
#include <citlali/core/pipeline/timestream_rtc_transient_exclusion.h>
#include <array>
#include <vector>

namespace citlali::pipeline::point_bright {
// Opt-in horizontal POINT comparison, never an automatic target classification.
enum class Arm { standard, spatial, optical };
enum class Reason { outside, unknown, incomplete, spatial_only, optical, jump, unresolved };
inline constexpr std::array reasons{"outside","unknown","incomplete","spatial_only","optical","jump","unresolved"};
inline Reason eligible(Reason reason,bool jump,bool recovered,bool background) {
    if(jump)return Reason::jump;
    if(!recovered || !background)return Reason::unresolved;
    return reason;
}
inline bool retain(Arm arm, Reason reason) {
    return (arm==Arm::spatial && reason==Reason::spatial_only) ||
           (arm!=Arm::standard && reason==Reason::optical);
}

struct Plan {
    Arm arm;
    const RtcTransientExclusionPlan *parent;
    TimestreamNetworkId network;
    std::vector<Reason> decisions;
};


} // namespace citlali::pipeline::point_bright
