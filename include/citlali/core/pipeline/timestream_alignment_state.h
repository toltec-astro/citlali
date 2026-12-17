#pragma once

namespace independent_beam { struct BeamObservationTiming; }

#include <citlali/core/pipeline/native_observation_carriers.h>
#include <citlali/core/pipeline/timestream_clock_reconciliation.h>

#include <map>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Core>

namespace citlali::pipeline {

struct TimestreamAlignmentState {
    std::shared_ptr<const independent_beam::BeamObservationTiming> beam_observation_timing;
    std::shared_ptr<const NativeAlignmentPlan> native_alignment_plan;
    std::shared_ptr<const RawTelescopeTrajectory>
        raw_telescope_trajectory;
    std::shared_ptr<const NativePointingPlan> native_pointing_plan;
    std::shared_ptr<const NativeObservationCarriers> native_carriers;
    Eigen::VectorXd common_time;
    std::vector<Eigen::VectorXi> masks;
    std::map<Eigen::Index, Eigen::VectorXi> network_masks;
    std::vector<Eigen::VectorXd> network_times;
    std::map<std::string, int> gaps;
    std::vector<NativeClockEvidence> clock_evidence;
    std::vector<Eigen::Index> start_indices;
    std::vector<Eigen::Index> end_indices;
    Eigen::Index hwpr_start_index = 0;
    Eigen::Index hwpr_end_index = 0;
};

inline void clear_alignment_windows(TimestreamAlignmentState &state) {
    state.clock_evidence.clear();
    state.beam_observation_timing.reset();
    state.native_carriers.reset();
    state.native_pointing_plan.reset();
    state.raw_telescope_trajectory.reset();
    state.native_alignment_plan.reset();
    state.start_indices.clear();
    state.end_indices.clear();
}

inline void clear_gap_alignment_state(TimestreamAlignmentState &state) {
    clear_alignment_windows(state);
    state.network_masks.clear();
    state.gaps.clear();
}

}  // namespace citlali::pipeline
