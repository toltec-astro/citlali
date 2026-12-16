#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace citlali::point {

// One final delta-source-AltAz map. Row-major [El, Az], FITS one-based
// reference pixels, signed increments in arcsec. Signal in mJy/nominal beam.
// Normalization describes coverage. Only supported pixels enter the fit.
struct Map {
    int cols{}, rows{};
    double ref_x{}, ref_y{}, step_x{}, step_y{}, beam{};
    std::vector<double> signal, normalization;
    std::vector<std::uint8_t> support;
};

// A, tangent Az, El, two sigmas (arcsec), angle (rad), background.
// Both A and background are in the signal units. Values are measurements.
using Gaussian = std::array<double, 7>;
enum class FitStatus { unavailable, failed, accepted };
struct Measurement {
    FitStatus status{FitStatus::unavailable};
    std::optional<Gaussian> seed, fitted;
    std::optional<double> sigma_amplitude, snr;
    int fit_pixels{}, evaluations{}, rank{}, core{};
    std::array<int, 4> quadrants{}, nominal{};
    std::string reason;
    bool accepted() const { return status == FitStatus::accepted; }
};

// Conditional final measurement only. Invalid input identity or numerical
// corruption raises. A scientific rejection returns a reason and no usable
// measurement. No feedback, table publication or calibration is implied.
Measurement measure_final(const Map &map);

// Map-level adapter only. A caller must separately verify observation and
// telescope provenance, applied offsets and all three bands before publishing.
// Conditional fit uncertainty cannot serve as any of the table error columns.
struct MeasuredRow {
    double amplitude, az_arcsec, el_arcsec;
};
std::optional<MeasuredRow> measured_row(const Measurement &fit);

} // namespace citlali::point
