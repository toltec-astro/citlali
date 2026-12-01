#pragma once

#include "configured_point_scope.h"
#include <citlali/core/pipeline/ast_rtc_coordinates.h>
#include <Eigen/Core>
#include <yaml-cpp/yaml.h>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>

namespace citlali::cli::detail {
// Radians in the declared J2000 source frame. An empty optional means the
// acquisition did not supply a single fixed celestial projection center.
using CalSkyCenter = pipeline::AstRtcFk5Center;

inline bool allows_horizontal_point_cal(const YAML::Node &request, int obs, int sub, int scan,
                                        const YAML::Node &effective) {
    if (!configured_point_scope(request, obs, sub, scan) || request["rtc_source_probe"])
        return false;
    const auto profile = effective["successor"];
    return profile && profile["schema"].as<std::string>("") == "citlali-point-v2" &&
           profile["map"] && profile["map"]["frame"].as<std::string>("") == "delta-source-AltAz";
}

inline std::optional<CalSkyCenter> cal_sky_center(const Eigen::VectorXd &ra, const Eigen::VectorXd &dec,
                                                  bool horizontal_point) {
    if (!ra.size() || !dec.size() || !ra.allFinite() || !dec.allFinite() ||
        (dec.array().abs() > std::numbers::pi / 2).any())
        throw std::invalid_argument("AST invalid J2000 source center header");
    if ((ra.array() == ra[0]).all() && (dec.array() == dec[0]).all())
        return CalSkyCenter{ra[0], dec[0]};
    if (!horizontal_point || ra.size() != dec.size())
        throw std::invalid_argument("AST bounded V2 adapter requires a fixed source center");
    return std::nullopt;
}

inline void write_cal_ast_frame(YAML::Node &record, const std::optional<CalSkyCenter> &center) {
    using pipeline::AstRtcCoordinates;
    record["AST_role"] = std::string(AstRtcCoordinates::role);
    record["AST_coordinate_unit"] = "degree";
    if (center) {
        record["AST_method"] = std::string(AstRtcCoordinates::method);
        record["AST_frame"] = "J2000-radec-gnomonic-tangent";
        record["AST_center_ra_rad"] = center->ra_rad;
        record["AST_center_dec_rad"] = center->dec_rad;
    } else {
        record["AST_method"] = std::string(AstRtcCoordinates::source_offset_method);
        record["AST_frame"] = "delta-source-AltAz";
        record["AST_center_status"] = "no-fixed-celestial-center-in-telescope-header";
    }
}

// Authenticate a saved CAL against the role available from the bound telescope
// and requested configuration. A receipt cannot select its own eligibility.
inline void require_cal_ast_frame(const YAML::Node &record, const std::optional<CalSkyCenter> &center) {
    YAML::Node expected;
    write_cal_ast_frame(expected, center);
    for (const auto *key : {"AST_role", "AST_method", "AST_frame", "AST_coordinate_unit"})
        if (record[key].as<std::string>("") != expected[key].as<std::string>())
            throw std::invalid_argument("MAP AST role, frame, method or unit differs from CAL");
    if (center) {
        if (record["AST_center_status"] || record["AST_center_ra_rad"].as<double>() != center->ra_rad ||
            record["AST_center_dec_rad"].as<double>() != center->dec_rad)
            throw std::invalid_argument("MAP AST celestial center differs from CAL");
    } else if (record["AST_center_ra_rad"] || record["AST_center_dec_rad"] ||
               record["AST_center_status"].as<std::string>("") != expected["AST_center_status"].as<std::string>()) {
        throw std::invalid_argument("horizontal POINT CAL asserted a celestial center or omitted its disposition");
    }
}
} // namespace citlali::cli::detail
