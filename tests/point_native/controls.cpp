#include "citlali/core/point/final_measurement.h"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
using namespace citlali::point;
namespace {
void check(bool value, const char *msg) {
    if (!value)
        throw std::runtime_error(msg);
}
Map example() {
    Map m{111, 111, 56, 56, -2., 2., 8.};
    for (int y = -55; y <= 55; ++y)
        for (int x = -55; x <= 55; ++x) {
            double r2 = std::pow((-2. * x - 8.) / 3., 2) + std::pow((2. * y + 16.) / 4., 2);
            m.signal.push_back(3. + 100. * std::exp(-.5 * r2) + .01 * std::sin(37 * x + 14 * y));
            m.support.push_back(1);
            m.normalization.push_back(1);
        }
    return m;
}
} // namespace
int main() {
    auto m = example();
    auto a = measure_final(m);
    check(a.accepted() && a.fit_pixels == 1257, "full source");
    auto row = measured_row(a);
    check(row && row->az_arcsec > 0 && row->el_arcsec < 0, "measurements retain sign");
    check(std::abs((*a.fitted)[1] - 8.) < .002 && std::abs((*a.fitted)[2] + 16.) < .002,
          "orientation");
    check(std::abs((*a.fitted)[3] - 3.) < .002 && std::abs((*a.fitted)[4] - 4.) < .002, "widths");
    m.support[55 * 111 + 35] = m.support[55 * 111 + 75] = 0;
    m.signal[55 * 111 + 35] = std::numeric_limits<double>::quiet_NaN();
    auto b = measure_final(m);
    check(b.accepted() && b.fit_pixels == 1255, "two missing pixels");
    m.support[55 * 111 + 35] = 1;
    auto invalid = measure_final(m);
    check(invalid.status == FitStatus::unavailable && invalid.reason == "invalid_supported_pixel",
          "supported NaN");
    m = example();
    for (auto &s : m.support)
        s = 0;
    auto empty = measure_final(m);
    check(empty.status == FitStatus::failed && empty.reason == "insufficient_fit_support" &&
              !empty.evaluations,
          "empty support");
    m = example();
    m.ref_x = 2;
    check(measure_final(m).reason == "truncated_stamp", "truncated grid");
    m = example();
    for (auto &n : m.normalization)
        n = 0;
    check(measure_final(m).reason == "unavailable_covariance", "missing noise");
    m = example();
    for (int y = 0; y < 111; ++y)
        for (int x = 0; x < 111; ++x) {
            const double dx = -2. * (x - 55) - 8., dy = 2. * (y - 55) + 16.;
            if (std::hypot(dx, dy) < 5.)
                m.support[y * 111 + x] = 0;
        }
    check(measure_final(m).reason == "missing_core", "central hole");
    m = example();
    for (int y = 0; y < 111; ++y)
        for (int x = 0; x < 111; ++x) {
            const double dx = -2. * (x - 55) - 8., dy = 2. * (y - 55) + 16.;
            if (dx > 0 && dy > 0 && std::hypot(dx, dy) <= 9.)
                m.support[y * 111 + x] = 0;
        }
    check(measure_final(m).reason == "missing_quadrant", "one-sided coverage");
    m = example();
    for (int y = 0; y < 111; ++y)
        for (int x = 0; x < 111; ++x) {
            const double dx = -2. * (x - 55) - 8., dy = 2. * (y - 55) + 16.;
            m.signal[y * 111 + x] = 100. * std::exp(-.5 * (dx * dx / 9. + dy * dy / 16.));
            if (std::hypot(2. * (x - 55), 2. * (y - 55)) > 45.)
                m.signal[y * 111 + x] += 200. * std::cos(1.1 * x + .3 * y);
        }
    auto noisy = measure_final(m);
    check(noisy.status == FitStatus::failed && noisy.reason == "low_snr", "low S/N");
    check(!measured_row(noisy) && !measured_row(invalid), "no row on failure or unavailability");
    m = example();
    for (int y = 0; y < 111; ++y)
        for (int x = 0; x < 111; ++x) {
            const double dx = -2. * (x - 55) - 8., dy = 2. * (y - 55) + 16.;
            m.signal[y * 111 + x] = 100. * std::exp(-.5 * (dx * dx / 9. + dy * dy));
        }
    check(measure_final(m).reason == "width_floor", "unresolved axis");
    m = example();
    m.signal.pop_back();
    bool caught = false;
    try {
        measure_final(m);
    } catch (const std::invalid_argument &) {
        caught = true;
    }
    check(caught, "wrong dimensions");
    std::cout << "Native POINT synthetic controls passed\n";
}
