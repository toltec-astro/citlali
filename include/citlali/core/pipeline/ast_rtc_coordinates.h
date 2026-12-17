#pragma once

#include <citlali/core/pipeline/timestream_rtc_output_grid.h>
#include <citlali/core/pipeline/timestream_native_pointing.h>
#include <cmath>
#include <optional>

namespace citlali::pipeline {

enum class AstRtcMapFrame { fk5_tan, delta_source_altaz };

struct AstRtcFk5Center {
    double ra_rad, dec_rad;
    bool operator==(const AstRtcFk5Center &) const = default;
};

enum class AstRtcCoordinateCause { available, missing_detector_geometry, outside_telescope_support };

// At the lookup epoch, a constant correction has no additional time bound.
// Callers may flag unsupported samples before scheduling the supported subset.
inline bool supports_ast_lookup(const RawTelescopeTrajectory &trajectory,
                                const NativePointingOffsetModel &offsets,
                                double unix_sec) {
    const auto &support = offsets.support_times_unix_sec();
    return std::isfinite(unix_sec) && unix_sec >= trajectory.support_start_unix_sec() &&
           unix_sec <= trajectory.support_end_unix_sec() &&
           (offsets.source_value_count() != 2 ||
            (unix_sec >= support[0] && unix_sec <= support[1]));
}

struct AstRtcDetectorGeometry {
    NativeReadoutDetectorBinding detector;
    std::string selected_apt_row;
    double x_t_arcsec, y_t_arcsec;
    int array;
};

// AST-owned numerical evaluation shared by live and verified saved RTC grids.
// The caller binds exact stable slots and parent identities before supplying
// their assigned UNIX times. This helper does not establish an identity join.
struct AstRtcScheduleEvaluation {
    AstRtcMapFrame frame = AstRtcMapFrame::fk5_tan;
    NativeTelescopeData telescope;
    NativePointingOffsetsArcsec offsets;
    Eigen::VectorXd elevation_deg;
    Eigen::Matrix<double,Eigen::Dynamic,2> detector_tangent_deg(double x_t_arcsec, double y_t_arcsec) const;
    // Source exclusion belongs to AST's corrected source-offset geometry.
    // Returns 1 only for finite positions strictly outside the requested circle;
    // missing geometry remains 0. Does not alter signal or map contribution.
    Eigen::Array<std::uint8_t,Eigen::Dynamic,1> outside_source_radius(
        double x_t_arcsec, double y_t_arcsec, double radius_arcsec) const;
};
AstRtcScheduleEvaluation evaluate_ast_rtc_schedule(const RawTelescopeTrajectory &,
    const NativePointingOffsetModel &, double center_ra_rad, double center_dec_rad,
    const Eigen::VectorXd &exact_assigned_times_unix_sec,
    AstRtcMapFrame frame = AstRtcMapFrame::fk5_tan);
// The horizontal origin is the recorded source Az/El at each network time.
AstRtcScheduleEvaluation evaluate_ast_source_offset_schedule(const RawTelescopeTrajectory &,
    const NativePointingOffsetModel &, const Eigen::VectorXd &exact_assigned_times_unix_sec);

// Explicit centered TAN grid request for already declared FK5/J2000 tangent
// coordinates. Axis1 runs toward decreasing RA; axis2 toward increasing Dec.
struct AstRtcTanGrid {
    std::size_t rows, columns;
    double crpix1, crpix2, cdelt1_deg, cdelt2_deg, crval1_deg, crval2_deg;
    static AstRtcTanGrid centered(double ra_rad,double dec_rad,double pixel_arcsec,
                                 double max_abs_lon_deg,double max_abs_lat_deg);
    static AstRtcTanGrid source_offset(double pixel_arcsec,double max_abs_az_deg,double max_abs_el_deg);
    std::pair<double,double> continuous_pixel(double lon_deg,double lat_deg) const;
};

// Detector tangent coordinates in the declared frame evaluated on each exact
// RTC network schedule. Coordinates are never processed by RTC filter taps.
class AstRtcCoordinates {
public:
    struct Direction {
        double tangent_lon_deg, tangent_lat_deg, telescope_elevation_deg;
    };
    static std::shared_ptr<const AstRtcCoordinates> realize_v2(
        std::shared_ptr<const RtcOutputGrid>, NativeObservationScope,
        std::string telescope_identity, std::shared_ptr<const RawTelescopeTrajectory>,
        double center_ra_rad, double center_dec_rad,
        std::string offset_identity, std::shared_ptr<const NativePointingOffsetModel>,
        std::vector<AstRtcDetectorGeometry>);
    static std::shared_ptr<const AstRtcCoordinates> realize_source_offset_altaz(
        std::shared_ptr<const RtcOutputGrid>, NativeObservationScope,
        std::string telescope_identity, std::shared_ptr<const RawTelescopeTrajectory>,
        std::string offset_identity, std::shared_ptr<const NativePointingOffsetModel>,
        std::vector<AstRtcDetectorGeometry>);
    AstRtcMapFrame map_frame() const noexcept {
        return fk5_center_ ? AstRtcMapFrame::fk5_tan : AstRtcMapFrame::delta_source_altaz;
    }
    const std::optional<AstRtcFk5Center> &fk5_center() const noexcept { return fk5_center_; }
    const auto &grid_handle() const noexcept { return grid_; }
    const auto &telescope_identity() const noexcept { return telescope_identity_; }
    const auto &offset_identity() const noexcept { return offset_identity_; }
    const auto &geometry() const noexcept { return geometry_; }
    const auto &trajectory_handle() const noexcept { return trajectory_; }
    std::optional<Direction> at(std::size_t detector, std::size_t slot) const;
    AstRtcCoordinateCause cause(std::size_t detector, std::size_t slot) const;
    std::optional<double> telescope_elevation_deg(std::size_t detector, std::size_t slot) const;
    std::size_t logical_owned_numeric_bytes() const noexcept {
        std::size_t n=0;for(const auto &d:directions_)n+=d.size()*sizeof(double);
        for(const auto &e:elevations_)n+=e.size()*sizeof(double);return n;
    }
    static constexpr std::string_view role = "SCI-AST:rtc_output_grid_coordinates@1";
    static constexpr std::string_view method = "bounded-v2-radec-gnomonic-detector-offset-v1";
    static constexpr std::string_view source_offset_method = "source-offset-altaz-detector-offset-v1";
private:
    static std::shared_ptr<const AstRtcCoordinates> realize(
        std::shared_ptr<const RtcOutputGrid>, NativeObservationScope,
        std::string telescope_identity, std::shared_ptr<const RawTelescopeTrajectory>,
        std::optional<AstRtcFk5Center>, std::string offset_identity,
        std::shared_ptr<const NativePointingOffsetModel>, std::vector<AstRtcDetectorGeometry>);
    std::shared_ptr<const RtcOutputGrid> grid_;
    std::string telescope_identity_, offset_identity_;
    std::shared_ptr<const RawTelescopeTrajectory> trajectory_;
    std::shared_ptr<const NativePointingOffsetModel> offsets_;
    std::optional<AstRtcFk5Center> fk5_center_;
    std::vector<AstRtcDetectorGeometry> geometry_;
    std::vector<Eigen::Matrix<double,Eigen::Dynamic,2>> directions_;
    std::vector<std::vector<double>> elevations_;
};

} // namespace citlali::pipeline
