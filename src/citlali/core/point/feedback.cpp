#include "citlali/core/point/feedback.h"
#include "final_noise.h"
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace citlali::point {
namespace {
auto grid(const Map &m) {
    return std::make_tuple(m.rows, m.cols, m.ref_x, m.ref_y, m.step_x, m.step_y, m.beam);
}
void check_planes(const Map &m) {
    if (m.signal.size() != m.normalization.size() || m.signal.size() != m.support.size())
        throw std::invalid_argument("feedback plane dimensions differ");
    for (size_t i = 0; i < m.signal.size(); ++i) {
        double n = m.normalization[i];
        if (!std::isfinite(n) || n < 0 ||
            (m.support[i] ? (!std::isfinite(m.signal[i]) || n <= 0) : !std::isnan(m.signal[i])))
            throw std::invalid_argument("feedback signal, support or normalization differs");
    }
}

void connected_source(Selection &result, const Map &m, const detail::NoiseModel &base) {
    const auto &p = *result.fit.fitted;
    int half = base.half, len = 2 * half + 1;
    result.half = half;
    int cx = int(std::nearbyint(m.ref_x)) - 1, cy = int(std::nearbyint(m.ref_y)) - 1;
    auto input = [&](int r, int c) { return (cy + r - half) * m.cols + cx + c - half; };
    auto x = [&](int c) { return detail::offset(c - half, m.step_x); };
    auto y = [&](int r) { return detail::offset(r - half, m.step_y); };
    auto inside = [&](int r, int c) {
        return r >= 0 && c >= 0 && r < len && c < len && std::hypot(x(c), y(r)) <= 40.;
    };
    auto &valid = result.valid;
    auto &admitted = result.admitted;
    valid.resize(len * len);
    admitted.resize(len * len);
    result.brightness.resize(len * len, std::numeric_limits<double>::quiet_NaN());
    std::vector<bool> eligible(len * len), neighbors(len * len);
    for (int r = 0; r < len; ++r)
        for (int c = 0; c < len; ++c) {
            int k = r * len + c, i = input(r, c);
            double scale = base.scale[i];
            if (inside(r, c) && m.support[i] && scale > 0 && std::isfinite(scale)) {
                valid[k] = 1;
                result.brightness[k] = 0.;
                eligible[k] = (m.signal[i] - p[6]) / scale >= 3.;
            }
        }
    // Tie at exactly half a pixel goes to the higher index on either axis.
    auto anchor = [&](double v, double step) {
        return int(std::floor((v / detail::offset(1, step) + (half + 1) - 1) + .5));
    };
    int r0 = result.anchor_row = anchor(p[2], m.step_y);
    int c0 = result.anchor_column = anchor(p[1], m.step_x);
    if (!inside(r0, c0) || !eligible[r0 * len + c0]) {
        result.stop = "empty_candidate";
        result.brightness.clear();
        result.valid.clear();
        result.admitted.clear();
        return;
    }
    std::vector<int> queue{r0 * len + c0};
    admitted[queue.front()] = 1;
    for (size_t head = 0; head < queue.size(); ++head) {
        int k = queue[head], r = k / len, c = k % len;
        result.brightness[k] = m.signal[input(r, c)] - p[6];
        for (int a = r - 1; a <= r + 1; ++a)
            for (int b = c - 1; b <= c + 1; ++b) {
                if (!inside(a, b)) {
                    result.boundary_contact = true;
                    continue;
                }
                int j = a * len + b;
                if (!valid[j])
                    neighbors[j] = true;
                if (eligible[j] && !admitted[j]) {
                    admitted[j] = 1;
                    queue.push_back(j);
                }
            }
    }
    for (int k = 0; k < len * len; ++k)
        if (neighbors[k])
            result.unsupported_neighbors_arcsec.push_back({x(k % len), y(k / len)});
}
} // namespace

struct Feedback::State {
    FrameIdentity first;
    decltype(grid(Map{})) geometry;
    int next{};
    bool stopped{};
    detail::SelectionNoise noise;
};
Feedback::Feedback() : state(std::make_unique<State>()) {
}
Feedback::~Feedback() = default;

Selection Feedback::select(const FrameIdentity &id, const Map &map) {
    auto &s = *state;
    if (s.stopped || id.cycle != s.next || id.observation.empty() || id.frozen_health.empty() ||
        (id.band != "a1100" && id.band != "a1400" && id.band != "a2000") ||
        id.map_sha256.size() != 64 ||
        id.map_sha256.find_first_not_of("0123456789abcdef") != std::string::npos)
        throw std::invalid_argument("invalid POINT feedback identity or cycle");
    if (!s.next) {
        s.first = id;
        s.geometry = grid(map);
    } else if (id.observation != s.first.observation || id.band != s.first.band ||
               id.frozen_health != s.first.frozen_health || s.geometry != grid(map))
        throw std::invalid_argument("feedback observation, health or geometry changed");
    check_planes(map);
    s.stopped = true; // Never resume partially learned state after an exception.
    Selection result;
    result.parent = id;
    result.fit = detail::measure(map, s.noise, true);
    if (!result.fit.accepted())
        result.stop = result.fit.reason;
    else
        connected_source(result, map, *s.noise.base);
    if (result.ready()) {
        s.stopped = false;
        ++s.next;
    }
    return result;
}
} // namespace citlali::point
