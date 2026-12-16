#pragma once
#include "citlali/core/point/final_measurement.h"
namespace citlali::point::detail {
// Match the degree conversion at the reference FITS boundary, including
// rounding for pixels exactly on the fit disk.
inline double offset(double index, double step) {
    return index * (step / 3600.) * 3600.;
}
std::optional<double> noise(const Map &, const Gaussian &, const std::vector<double> &, int);
} // namespace citlali::point::detail
