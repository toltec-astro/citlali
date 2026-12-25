#pragma once

#include <array>
#include <cmath>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace citlali::pipeline {

// Reduction-owned, immutable realization of the exact approved node table.
// No runtime AM/profile choice, inferred airmass law, or alpha interpolation.
class CalAtmosphereSurface {
public:
    static constexpr double max_tau225 = 0.25, min_el_deg = 25., max_el_deg = 80.;
    struct Node { int array, alpha; double tau225, elevation_deg, los_tau, correction; };
    static std::shared_ptr<const CalAtmosphereSurface> frozen(int alpha = 0);
    std::optional<double> correction(int array, double tau225, double elevation_deg) const;
    const auto &nodes() const noexcept { return nodes_; }
    int alpha() const noexcept { return alpha_; }
    static constexpr std::string_view operator_id = "am12_fixed_djf25_piecewise_linear_los_tau_v1";
    static constexpr std::string_view contract_sha256 = "7a064ff768a3de4f427f1338d94ef6cb9026d248f3c3c816fc3dfc96d156e36a";
    static constexpr std::string_view nodes_sha256 = "fd688a4cd3f46585b08631bc63a562aed482feb9b24ec9ee0071b70db7eb8a5f";
    static constexpr std::string_view passband_sha256 = "5e6f38f14bcae93a29ffe8362c52b15209f51aee4e48373b23aaa5ec2f8a6433";
private:
    struct Curve { double tau; std::vector<double> elevation, ordinate, slope; };
    explicit CalAtmosphereSurface(int alpha);
    int alpha_;
    std::vector<Node> nodes_;
    std::array<std::vector<Curve>, 3> curves_;
};

// One decision for the entire native POINT observation. A partial crossing
// retains the ordinary support mask. No extrapolation or synthetic opacity.
enum class PointAtmosphere { standard, outside_domain, forced_control };
inline PointAtmosphere point_atmosphere_trial(double tau, double low_deg, double high_deg,
                                              bool force_control) {
    using S = CalAtmosphereSurface;
    if (!std::isfinite(tau) || tau < 0 || !std::isfinite(low_deg) || !std::isfinite(high_deg) ||
        low_deg <= 0 || low_deg > high_deg || high_deg > 90)
        throw std::invalid_argument("Invalid POINT atmosphere trial inputs");
    if (force_control) {
        if (tau > S::max_tau225 || low_deg < S::min_el_deg || high_deg > S::max_el_deg)
            throw std::invalid_argument("Expected fully supported POINT control");
        return PointAtmosphere::forced_control;
    }
    return tau > S::max_tau225 || high_deg < S::min_el_deg || low_deg > S::max_el_deg
        ? PointAtmosphere::outside_domain : PointAtmosphere::standard;
}

// Only replace the extinction multiplier. Missing WVR, missing pointing,
// detector factors, and native RTC masks retain their ordinary handling.
inline std::optional<double> point_atmosphere_multiplier(
        PointAtmosphere policy, double tau, double el, std::optional<double> correction) {
    if (policy == PointAtmosphere::standard) return correction;
    if (!std::isfinite(tau) || tau < 0 || !std::isfinite(el) || el <= 0 || el > 90) return {};
    const bool outside = point_atmosphere_trial(tau, el, el, false) == PointAtmosphere::outside_domain;
    if (outside != (policy == PointAtmosphere::outside_domain))
        throw std::logic_error("Native POINT sample contradicts the observation atmosphere decision");
    if (!outside && !correction) return {};
    return 1.;
}

} // namespace citlali::pipeline
