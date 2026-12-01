#pragma once

#include <citlali/core/pipeline/ast_rtc_coordinates.h>
#include <citlali/core/pipeline/val_empirical_map_handoff.h>
#include <citlali/core/mapmaking/forward_map.h>
#include <optional>
#include <stdexcept>
#include <vector>

namespace citlali::cli::detail {
struct WeightedNativePointing {
    pipeline::AstRtcScheduleEvaluation source_offset;
    std::optional<pipeline::AstRtcScheduleEvaluation> celestial;
    auto map_coordinates(double x_arcsec,double y_arcsec) const {
        return (celestial ? *celestial : source_offset).detector_tangent_deg(x_arcsec,y_arcsec);
    }
};

// The CAL stage binds the native grid, network and detector occurrences.
// A scheduled slot retains its network phase in both the source mask and map.
inline WeightedNativePointing weighted_point_native_schedule(
        const std::vector<double>& native_times, std::size_t first, std::size_t factor,
        std::size_t count, const pipeline::RawTelescopeTrajectory& trajectory,
        const pipeline::NativePointingOffsetModel& offsets,
        const std::optional<pipeline::AstRtcFk5Center>& sky_center,
        std::vector<double>& assigned_times, bool science = false) {
    if (!count || !factor || first >= native_times.size() ||
        count - 1 > (native_times.size() - 1 - first) / factor)
        throw std::invalid_argument("weighted pointing schedule exceeds native occurrences");
    assigned_times.resize(count);
    Eigen::VectorXd times(count);
    for (std::size_t slot = 0; slot < count; ++slot)
        times[slot] = assigned_times[slot] = native_times[first + slot * factor];
    if (science && !sky_center)
        throw std::invalid_argument("celestial SCIENCE map requires a fixed sky center");
    WeightedNativePointing result{pipeline::evaluate_ast_source_offset_schedule(trajectory, offsets, times), {}};
    if (science)
        result.celestial = pipeline::evaluate_ast_rtc_schedule(
            trajectory, offsets, sky_center->ra_rad, sky_center->dec_rad, times, pipeline::AstRtcMapFrame::fk5_tan);
    return result;
}

inline WeightedNativePointing weighted_point_native_schedule(
        const std::vector<double>& native_times, std::size_t first, std::size_t factor,
        std::size_t count, const pipeline::RawTelescopeTrajectory& trajectory,
        const pipeline::NativePointingOffsetModel& offsets, double ra, double dec,
        std::vector<double>& assigned_times, bool science = false) {
    return weighted_point_native_schedule(native_times, first, factor, count, trajectory, offsets,
                                          pipeline::AstRtcFk5Center{ra, dec}, assigned_times, science);
}

// The publication binds a physical network and its segment-local rows to
// scheduled CAL slots. Both flags and pointing are indexed on that same slot.
// A missing occurrence contributes neither signal nor weight to the map.
inline std::optional<std::size_t> append_weighted_native_map_member(
        const pipeline::PtcMapPublication &q,const pipeline::PtcEmpiricalCoefficients &g,
        const pipeline::ValEmpiricalMapAdmission &admission,std::size_t t,std::size_t d,
        const std::vector<std::vector<std::uint16_t>> &cal_causes,
        const pipeline::PtcMatrix &coordinates,const pipeline::AstRtcTanGrid &wcs,
        const mapmaking::ForwardMapGrid &grid,bool require_in_grid,
        std::vector<double> &values,std::vector<mapmaking::ForwardMapMember> &members) {
    if (!q.member(t,d)) return std::nullopt;
    const auto slot=q.identity().slots[t];
    const auto decision=admission.at(t,d,cal_causes[d][slot]);
    if (!decision.pass()) return std::nullopt;
    const auto weight=g.value(decision.coefficient_qc,t,d);
    if (!weight) throw std::runtime_error("POINT admitted coefficient absent");
    const auto [x,y]=wcs.continuous_pixel(coordinates(slot,2*d),coordinates(slot,2*d+1));
    const auto pixel=mapmaking::containing_pixel(grid,x,y);
    if (!pixel && require_in_grid)
        throw std::runtime_error("bracket SCIENCE contributing sample outside requested grid");
    if (pixel) {
        members.push_back({values.size(),*pixel,*weight});
        values.push_back(q.values()(t,d));
    }
    return pixel;
}
} // namespace citlali::cli::detail
