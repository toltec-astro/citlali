#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>

#include <Eigen/Core>

#include <citlali/core/config/mapmaking_config.h>
#include <citlali/core/utils/constants.h>

namespace engine_utils {

// Source-relative tangent AltAz, radians. Inputs have already been unwrapped
// on telescope support and interpolated to the requested occurrence times.
// TelAzCor is a tangent-angle correction (no additional cosine factor).
// Preserve the validated historical positive 2pi branch convention.
template<class TelescopeData>
void calc_source_offset_altaz(TelescopeData &tel_data) {
    // use loop to avoid annoying eigen aliasing issues with select
    for (Eigen::Index i=0; i<tel_data["TelAzAct"].size(); ++i) {
        if ((tel_data["TelAzAct"](i) - tel_data["SourceAz"](i)) > 0.9*2.0*pi) {
            tel_data["TelAzAct"](i) = tel_data["TelAzAct"](i) - 2.0*pi;
        }
    }

    // subtract source az
    auto az_diff = tel_data["TelAzAct"].array() - tel_data["SourceAz"].array();

    // tangent plane lat (alt)
    tel_data["alt_phys"] = (tel_data["TelElAct"].array() - tel_data["SourceEl"].array() - tel_data["TelElCor"].array()).matrix();

    // tangent plane lon (az)
    tel_data["az_phys"] = (cos(tel_data["TelElAct"].array() - tel_data["TelElCor"].array()) * az_diff - tel_data["TelAzCor"].array()).matrix();
}

// get a single detector's pointing
template <typename tel_data_t, typename pointing_offset_t, typename MapGroupingT>
auto calc_det_pointing(tel_data_t &tel_data, double az_off, double el_off,
                       const std::string pixel_axes, pointing_offset_t &pointing_offsets,
                       const MapGroupingT &map_grouping, bool apply_det_offsets = false) {

    // if making per detector maps, set offsets to zero
    if (citlali::config::is_detector_map_grouping(map_grouping) &&
        !apply_det_offsets) {
        az_off = 0;
        el_off = 0;
    }

    // rows, cols pointing vectors
    Eigen::VectorXd lat, lon;

    // elevation for rotation
    auto elev = tel_data["TelElAct"].array();

    // rotate altaz offsets by elevation angle and add pointing offsets
    Eigen::VectorXd rot_az_off = cos(elev)*az_off
                                 - sin(elev)*el_off + pointing_offsets["az"].array();
    Eigen::VectorXd rot_alt_off = cos(elev)*el_off
                                  + sin(elev)*az_off + pointing_offsets["alt"].array();

    // radec map
    if (citlali::config::is_radec_map_pixel_axes(pixel_axes)) {
        // get parallactic angle
        auto& par_ang = tel_data["ActParAng"];

        // dec
        lat = (rot_az_off.array()*sin(par_ang.array()) + rot_alt_off.array()*cos(par_ang.array()))*ASEC_TO_RAD
              + tel_data["dec_phys"].array();
        // ra
        // ra_phys is already the tangent-plane x coordinate.
        lon = (-rot_az_off.array()*cos(par_ang.array()) + rot_alt_off.array()*sin(par_ang.array()))*ASEC_TO_RAD
              + tel_data["ra_phys"].array();
    }

    // altaz map
    else if (citlali::config::is_altaz_map_pixel_axes(pixel_axes)) {
        // alt
        lat = (rot_alt_off.array()*ASEC_TO_RAD) + tel_data["alt_phys"].array();
        // az
        lon = (rot_az_off.array()*ASEC_TO_RAD) + tel_data["az_phys"].array();
    }

    else if (citlali::config::is_galactic_map_pixel_axes(pixel_axes)) {
        // get parallactic angle
        auto ang = tel_data["ActParAng"] + tel_data["ActGalAng"];

        // b
        lat = (rot_az_off.array()*sin(ang.array()) + rot_alt_off.array()*cos(ang.array()))*ASEC_TO_RAD
              + tel_data["b_phys"].array();
        // l
        lon = (-rot_az_off.array()*cos(ang.array()) + rot_alt_off.array()*sin(ang.array()))*ASEC_TO_RAD
              + tel_data["l_phys"].array();
    }

    return std::tuple<Eigen::VectorXd, Eigen::VectorXd>{lat,lon};
}

// A detector BEAM sample is a boresight position on its own network clock.
// Callers with historical chunks may supply a cropped telescope prefix.
template <typename Chunk, typename Apt, typename Group, typename Tel, typename Offsets>
auto detector_sample_pointing(Chunk &in, Apt &apt, Eigen::Index det,
                              const std::string &axes, const Group &grouping,
                              Tel &tel, Offsets &offsets) {
    if constexpr (requires { in.require_bound_beam_support(apt); })
        in.require_bound_beam_support(apt);
    if constexpr (requires { in.beam_native_support; }) {
        if (in.beam_native_support) {
            if (!citlali::config::is_detector_map_grouping(grouping) ||
                !citlali::config::is_altaz_map_pixel_axes(axes))
                throw std::logic_error("BEAM native pointing requires detector-grouped AltAz coordinates");
            return in.beam_native_support->detector_pointing(apt, det, in.flags.data.col(det));
        }
    }
    return calc_det_pointing(tel, apt["x_t"](det), apt["y_t"](det), axes, offsets, grouping);
}

template <typename Chunk, typename Apt, typename Group>
auto detector_sample_pointing(Chunk &in, Apt &apt, Eigen::Index det,
                              const std::string &axes, const Group &grouping) {
    return detector_sample_pointing(in, apt, det, axes, grouping,
                                   in.tel_data.data, in.pointing_offsets_arcsec.data);
}

template <typename tc_data_t, typename apt_t>
auto calc_map_center_source_mask(tc_data_t &in, apt_t &apt,
                                 const std::string &pixel_axes,
                                 const std::string &map_grouping,
                                 double radius_arcsec,
                                 Eigen::Index *n_detectors_with_source = nullptr) {
    const Eigen::Index n_pts = in.scans.data.rows();
    const Eigen::Index n_dets = in.scans.data.cols();
    Eigen::Matrix<bool, Eigen::Dynamic, Eigen::Dynamic> mask(n_pts, n_dets);
    mask.setZero();

    if (n_detectors_with_source != nullptr) {
        *n_detectors_with_source = 0;
    }
    if (!(radius_arcsec > 0.0) || n_pts <= 0 || n_dets <= 0) {
        return mask;
    }

    const double radius_rad = radius_arcsec * ASEC_TO_RAD;
    const double radius2 = radius_rad * radius_rad;
    Eigen::Index det_count = 0;

    for (Eigen::Index det = 0; det < n_dets; ++det) {
        if (apt["flag"](det) != 0) {
            continue;
        }
        auto [lat, lon] = detector_sample_pointing(in, apt, det, pixel_axes, map_grouping);
        const Eigen::Index n = std::min({n_pts, lat.size(), lon.size()});
        bool det_has_source = false;
        for (Eigen::Index i = 0; i < n; ++i) {
            const double y = lat(i);
            const double x = lon(i);
            if (!std::isfinite(x) || !std::isfinite(y)) {
                continue;
            }
            if (x * x + y * y <= radius2) {
                mask(i, det) = true;
                det_has_source = true;
            }
        }
        if (det_has_source) {
            ++det_count;
        }
    }

    if (n_detectors_with_source != nullptr) {
        *n_detectors_with_source = det_count;
    }
    return mask;
}

struct SourceProtectionMaskInfo {
    std::string mode = "none";
    double radius_arcsec = std::numeric_limits<double>::quiet_NaN();
    Eigen::Index protected_samples = 0;
    Eigen::Index total_samples = 0;
    Eigen::Index detectors_with_source = 0;
    bool valid = false;
};

template <typename tc_data_t, typename apt_t>
auto calc_source_protection_mask(tc_data_t &in, apt_t &apt,
                                 const std::string &pixel_axes,
                                 const std::string &map_grouping,
                                 const std::string &mode,
                                 double radius_arcsec) {
    SourceProtectionMaskInfo info;
    info.mode = mode;
    info.radius_arcsec = radius_arcsec;
    info.total_samples = in.scans.data.rows() * in.scans.data.cols();

    Eigen::Matrix<bool, Eigen::Dynamic, Eigen::Dynamic> mask(
        in.scans.data.rows(), in.scans.data.cols());
    mask.setZero();

    if (mode == "none" || mode.empty()) {
        info.valid = true;
        return std::tuple{mask, info};
    }

    if (mode == "map_center_radius" || mode == "pointing_center_radius") {
        Eigen::Index n_detectors_with_source = 0;
        mask = calc_map_center_source_mask(
            in, apt, pixel_axes, map_grouping, radius_arcsec,
            &n_detectors_with_source);
        info.protected_samples =
            static_cast<Eigen::Index>((mask.array() == true).count());
        info.detectors_with_source = n_detectors_with_source;
        info.valid = true;
        return std::tuple{mask, info};
    }

    info.mode = "unsupported:" + mode;
    return std::tuple{mask, info};
}

template <typename Derived>
auto calc_par_ang_from_coords(const double lat, const double lon, Eigen::DenseBase<Derived> &az, Eigen::DenseBase<Derived> &alt,
                              Eigen::DenseBase<Derived> &ra, Eigen::DenseBase<Derived> &dec) {

    auto cosha = (sin(alt.derived().array()) - sin(dec.derived().array())* sin(lat)) /
                 (cos(dec.derived().array())* cos(lat));

    auto sinha = (-sin(az.derived().array())* cos(alt.derived().array())/ cos(dec.derived().array()));

    Eigen::VectorXd par_ang(alt.size());

    for (Eigen::Index i=0; i<alt.size(); ++i) {
        par_ang(i) = atan2(sinha(i), (tan(lat)* cos(dec(i)) - sin(dec(i)) * cosha(i)));
    }

    return par_ang;
}

template <typename Derived>
auto tangent_to_abs(Eigen::DenseBase<Derived>& lat, Eigen::DenseBase<Derived>& lon, const double cra, const double cdec) {

    // number of samples
    Eigen::Index n_pts = lat.size();

    // lat/lon = dec/ra = y/x (map axes)
    Eigen::VectorXd abs_lat(n_pts), abs_lon(n_pts);
    for (Eigen::Index i=0; i<n_pts; ++i) {
        double rho = std::hypot(lat(i), lon(i));
        if (rho == 0.) {
            abs_lat(i) = cdec;
            abs_lon(i) = cra;
        }
        else {
            double c = atan(rho);
            double ccwhn0 = cos(c);
            double scwhn0 = sin(c);
            double ccdec = cos(cdec);
            double scdec = sin(cdec);
            double a1;
            a1 = ccwhn0*scdec + lat(i)*scwhn0*ccdec/rho;
            abs_lat(i) = asin(a1);
            abs_lon(i) = cra + atan2(lon(i)*scwhn0,
                                     (rho*ccdec*ccwhn0 - lat(i)*scdec*scwhn0));
        }
    }
    return std::tuple<Eigen::VectorXd, Eigen::VectorXd>{abs_lat,abs_lon};
}

// function to calculate the gnomonic projection for vectors
template <typename Derived>
void gnomonic_projection(const Eigen::DenseBase<Derived> &l, const Eigen::DenseBase<Derived> &b,
                         double l0, double b0, Eigen::DenseBase<Derived> &x, Eigen::DenseBase<Derived> &y) {

    // precompute cosines and sines
    Eigen::VectorXd cos_b = b.derived().array().cos();
    Eigen::VectorXd sin_b = b.derived().array().sin();
    double cos_b0 = std::cos(b0);
    double sin_b0 = std::sin(b0);

    // calculate angular distance c
    Eigen::VectorXd cos_c = sin_b.array() * sin_b0 + cos_b.array() * cos_b0 * (l.derived().array() - l0).cos();

    // avoid division by zero or near zero
    for (int i = 0; i < cos_c.size(); ++i) {
        if (std::abs(cos_c(i)) < std::numeric_limits<double>::epsilon()) {
            x(i) = 0;
            y(i) = 0;
        }
        else {
            x(i) = cos_b(i) * std::sin(l(i) - l0) / cos_c(i);
            y(i) = (cos_b0 * sin_b(i) - sin_b0 * cos_b(i) * std::cos(l(i) - l0)) / cos_c(i);
        }
    }
}

// function to convert equatorial coordinates (RA, Dec) to galactic coordinates (l, b)
static const void equatorial_to_galactic(const double ra, const double dec, double& l, double& b) {
    // Constants (all angles in radians)
    double ra_NGP = 192.859508*DEG_TO_RAD;   // Right Ascension of North Galactic Pole
    double dec_NGP = 27.128336*DEG_TO_RAD;   // Declination of North Galactic Pole
    double l_NCP = 122.931919*DEG_TO_RAD;    // Longitude of North Celestial Pole in Galactic coordinates

    // calculate b, the Galactic latitude
    double sin_b = std::sin(dec_NGP) * std::sin(dec) + std::cos(dec_NGP) * std::cos(dec) * std::cos(ra - ra_NGP);
    b = std::asin(sin_b);  // inverse sine to get the latitude

    // calculate l, the Galactic longitude
    double sin_l_ncp_minus_l = std::cos(dec) * std::sin(ra - ra_NGP) / std::cos(b);
    double cos_l_ncp_minus_l = (std::cos(dec_NGP) * std::sin(dec) - std::sin(dec_NGP) * std::cos(dec) * std::cos(ra - ra_NGP)) / std::cos(b);
    double l_ncp_minus_l = std::atan2(sin_l_ncp_minus_l, cos_l_ncp_minus_l);
    l = l_NCP - l_ncp_minus_l;

    // normalize l to be within the range [0, 2*pi)
    l = std::fmod(l, 2 * M_PI);
}


} // namespace engine_utils
