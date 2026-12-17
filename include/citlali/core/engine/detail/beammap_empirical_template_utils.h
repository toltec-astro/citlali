#pragma once

#include <stdexcept>

// Beammap empirical-template calibration utility helpers.

namespace beammap_empirical_template_utils {

inline double median_finite(std::vector<double> values) {
    values.erase(std::remove_if(values.begin(), values.end(),
                                [](double v) { return !std::isfinite(v); }),
                 values.end());
    if (values.empty()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    Eigen::Map<Eigen::VectorXd> vec(values.data(), static_cast<Eigen::Index>(values.size()));
    return tula::alg::median(vec);
}

inline double bilinear_sample(const Eigen::MatrixXd &map, double row, double col) {
    if (!std::isfinite(row) || !std::isfinite(col)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const Eigen::Index r0 = static_cast<Eigen::Index>(std::floor(row));
    const Eigen::Index c0 = static_cast<Eigen::Index>(std::floor(col));
    const Eigen::Index r1 = r0 + 1;
    const Eigen::Index c1 = c0 + 1;
    if (r0 < 0 || c0 < 0 || r1 >= map.rows() || c1 >= map.cols()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double v00 = map(r0, c0);
    const double v01 = map(r0, c1);
    const double v10 = map(r1, c0);
    const double v11 = map(r1, c1);
    if (!std::isfinite(v00) || !std::isfinite(v01) ||
        !std::isfinite(v10) || !std::isfinite(v11)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double fr = row - static_cast<double>(r0);
    const double fc = col - static_cast<double>(c0);
    const double v0 = (1.0 - fc) * v00 + fc * v01;
    const double v1 = (1.0 - fc) * v10 + fc * v11;
    return (1.0 - fr) * v0 + fr * v1;
}

// The signal and weight matrices describe the same detector, pointing and
// pixel grid. Zero signal is a measurement when its weight is positive.
// Divide by supported geometric area only. The statistical fit coefficient
// is still sampled from the original weight map in collect_*_fit_samples.
inline double supported_signal(const Eigen::MatrixXd &signal,
                               const Eigen::MatrixXd &weight,
                               double row, double col) {
    if (signal.rows() != weight.rows() || signal.cols() != weight.cols()) {
        throw std::invalid_argument("BEAM template signal and weight grids differ");
    }
    const double missing = std::numeric_limits<double>::quiet_NaN();
    if (!std::isfinite(row) || !std::isfinite(col) || row < 0. || col < 0. ||
        row >= signal.rows() - 1 || col >= signal.cols() - 1) {
        return missing;
    }
    const auto r = static_cast<Eigen::Index>(row);
    const auto c = static_cast<Eigen::Index>(col);
    const double fr = row - r;
    const double fc = col - c;
    const auto valid = [&](Eigen::Index i, Eigen::Index j) {
        return weight(i, j) > 0. && std::isfinite(weight(i, j)) && std::isfinite(signal(i, j));
    };
    const bool a = valid(r, c), b = valid(r, c + 1);
    const bool d = valid(r + 1, c), e = valid(r + 1, c + 1);
    if (a && b && d && e) {
        return bilinear_sample(signal, row, col);
    }
    const double top = (1. - fc) * (a ? signal(r, c) : 0.) +
                       fc * (b ? signal(r, c + 1) : 0.);
    const double bottom = (1. - fc) * (d ? signal(r + 1, c) : 0.) +
                          fc * (e ? signal(r + 1, c + 1) : 0.);
    const double support = (1. - fr) * ((1. - fc) * a + fc * b) +
                           fr * ((1. - fc) * d + fc * e);
    return support > 0. ? ((1. - fr) * top + fr * bottom) / support : missing;
}

inline double edge_baseline(
    const Eigen::MatrixXd &map, const Eigen::MatrixXd &weight,
    double row0, double col0,
    Eigen::Index template_radius_pix) {
    const Eigen::Index side = 2 * template_radius_pix + 1;
    std::vector<double> edge;
    edge.reserve(static_cast<std::size_t>(4 * side));
    for (Eigen::Index k = -template_radius_pix; k <= template_radius_pix; ++k) {
        edge.push_back(supported_signal(
            map, weight, row0 - template_radius_pix, col0 + k));
        edge.push_back(supported_signal(
            map, weight, row0 + template_radius_pix, col0 + k));
        edge.push_back(supported_signal(
            map, weight, row0 + k, col0 - template_radius_pix));
        edge.push_back(supported_signal(
            map, weight, row0 + k, col0 + template_radius_pix));
    }
    return median_finite(std::move(edge));
}

inline double local_peak(
    const Eigen::MatrixXd &map, const Eigen::MatrixXd &weight,
    double row0, double col0, double baseline,
    Eigen::Index peak_radius_pix) {
    double peak = -std::numeric_limits<double>::infinity();
    for (Eigen::Index dr = -peak_radius_pix; dr <= peak_radius_pix; ++dr) {
        for (Eigen::Index dc = -peak_radius_pix; dc <= peak_radius_pix; ++dc) {
            if (dr * dr + dc * dc > peak_radius_pix * peak_radius_pix) {
                continue;
            }
            const double value = supported_signal(map, weight, row0 + dr, col0 + dc);
            if (std::isfinite(value)) {
                peak = std::max(peak, value - baseline);
            }
        }
    }
    return std::isfinite(peak) ? peak : std::numeric_limits<double>::quiet_NaN();
}

inline bool extract_normalized_cut(
    const Eigen::MatrixXd &map, const Eigen::MatrixXd &weight,
    double row0, double col0,
    Eigen::Index template_radius_pix, Eigen::Index peak_radius_pix,
    Eigen::MatrixXd &cut, double &peak_amp) {
    const double baseline = edge_baseline(map, weight, row0, col0, template_radius_pix);
    if (!std::isfinite(baseline)) {
        return false;
    }
    peak_amp = local_peak(map, weight, row0, col0, baseline, peak_radius_pix);
    if (!std::isfinite(peak_amp) || peak_amp <= 0.0) {
        return false;
    }

    const Eigen::Index side = 2 * template_radius_pix + 1;
    const Eigen::Index center = template_radius_pix;
    cut.resize(side, side);
    cut.setConstant(std::numeric_limits<double>::quiet_NaN());
    for (Eigen::Index rr = 0; rr < side; ++rr) {
        const Eigen::Index dr = rr - center;
        for (Eigen::Index cc = 0; cc < side; ++cc) {
            const Eigen::Index dc = cc - center;
            const double value = supported_signal(map, weight, row0 + dr, col0 + dc);
            if (std::isfinite(value)) {
                cut(rr, cc) = (value - baseline) / peak_amp;
            }
        }
    }
    return true;
}

} // namespace beammap_empirical_template_utils
