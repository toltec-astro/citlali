#include "citlali/core/point/final_measurement.h"
#include "citlali/core/point/feedback.h"
#include "citlali/core/point/fruit_loop.h"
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
void feedback_controls() {
    Feedback selector;
    auto m = example();
    FrameIdentity initial{"obs:123456_0_2", "a1400", "health", std::string(64, 'a'), 0};
    auto first = selector.select(initial, m);
    check(first.ready() && first.fit.accepted(), "M0 source");
    int peak = first.anchor_row * (2 * first.half + 1) + first.anchor_column;
    check(first.admitted.at(peak) && first.brightness[peak] > 0 && std::isnan(first.brightness[0]),
          "M0 pixel meanings");
    auto refuses = [&](FrameIdentity id, const Map &map) {
        try {
            selector.select(id, map);
        } catch (const std::invalid_argument &) {
            return true;
        }
        return false;
    };
    check(refuses(initial, m), "duplicate M0");
    auto next = initial;
    next.cycle = 1;
    next.map_sha256 = std::string(64, 'b');
    auto bad = next;
    bad.cycle = 2;
    check(refuses(bad, m), "cycle skip");
    bad = next;
    bad.observation = "obs:123457_0_2";
    check(refuses(bad, m), "observation swap");
    bad = next;
    bad.band = "a1100";
    check(refuses(bad, m), "array swap");
    bad = next;
    bad.frozen_health = "changed";
    check(refuses(bad, m), "health swap");
    auto altered = m;
    altered.step_x = -1.;
    check(refuses(next, altered), "grid swap");
    altered = m;
    altered.beam = 9.;
    check(refuses(next, altered), "beam swap");
    altered = m;
    altered.normalization[0] = 0.;
    check(refuses(next, altered), "bad normalization");
    // Normalization may change. Even a very different off-source background
    // must not trigger learning a new M0 or addition of the old candidate.
    for (int i = 0; i < int(m.signal.size()); ++i) {
        m.normalization[i] = 1. + i % 8;
        if (std::hypot(i % m.cols - 55, i / m.cols - 55) > 25)
            m.signal[i] += 1.e4 * std::sin(i);
    }
    auto second = selector.select(next, m);
    check(second.ready() && first.admitted == second.admitted && first.valid == second.valid &&
              first.fit.snr == second.fit.snr && first.brightness[peak] == second.brightness[peak],
          "frozen covariance and replacement source");
    auto final = measure_final(m);
    check(!final.accepted(), "independent final covariance");
    next.cycle++;
    // Remove the anchor but keep the surrounding source and its fitted core.
    int center = (55 - 8) * m.cols + 55 - 4;
    m.support[center] = 0;
    m.signal[center] = std::numeric_limits<double>::quiet_NaN();
    auto stop = selector.select(next, m);
    check(stop.fit.accepted() && stop.stop == "empty_candidate" && !stop.ready() &&
              stop.brightness.empty(),
          "missing anchor stops feedback");
    ++next.cycle;
    check(refuses(next, m), "terminal feedback decision");
}
void loop_controls() {
    auto maps = [](int cycle, const PointSources *before) {
        check((cycle == 0) == (before == nullptr), "M0 must be unseeded");
        PointMaps result;
        for (int k = 0; k < 3; ++k) {
            std::string band = std::array{"a1100", "a1400", "a2000"}[k];
            if (before) {
                auto &s = before->at(k);
                check(s.ready() && s.parent.cycle == cycle - 1 && s.parent.band == band,
                      "stale model or wrong band");
            }
            result[k] = {{"obs", band, "health", std::string(64, 'b'), cycle}, example()};
        }
        return result;
    };
    int seen = 0;
    auto note = [&](int cycle, const PointSources &) { check(cycle == seen++, "bad cycle order"); };
    auto zero = run_fruit("obs", "health", 0, maps, note);
    check(zero.reason == "feedback_disabled" && !seen, "disabled must not select");
    auto full = run_fruit("obs", "health", 3, maps, note);
    check(full.reason == "fixed_budget_completed" && seen == 3 && full.last == 3, "wrong budget");
    seen = 0;
    auto stopped = run_fruit(
        "obs", "health", 3,
        [&](int cycle, const PointSources *before) {
            check(cycle <= 1, "partial model set applied");
            auto all = maps(cycle, before);
            if (cycle) {
                auto &m = all[1].image;
                int i = 47 * m.cols + 51;
                m.signal[i] = NAN;
                m.support[i] = 0;
            }
            return all;
        },
        note);
    check(stopped.reason == "source_feedback_unavailable" && seen == 2 && stopped.last == 1 &&
              stopped.maps[2].id.cycle == 1,
          "retain last three maps");
    bool refused = false;
    seen = 0;
    try {
        run_fruit(
            "obs", "health", 1,
            [&](int i, const PointSources *before) {
                auto all = maps(i, before);
                if (i)
                    all[1].image.step_x = 2;
                return all;
            },
            note);
    } catch (const std::invalid_argument &) {
        refused = true;
    }
    check(refused, "grid changed on the final pass");
}
} // namespace
int main() {
    loop_controls();
    feedback_controls();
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
