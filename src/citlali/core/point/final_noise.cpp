#include "final_noise.h"
#include <fftw3.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <memory>

namespace citlali::point::detail {
namespace {
constexpr int lag = 32;
// Use the same complex-transform lengths as the reference spectrum grid.
int fast_size(int n) {
    for (;; ++n) {
        int k = n;
        for (int p : {2, 3, 5, 7, 11})
            while (k % p == 0)
                k /= p;
        if (k == 1)
            return n;
    }
}

// This isolated final-map comparison constructs FFTW plans serially.
// Keep planning outside workers before sharing this code between bands.
struct Fourier {
    int rows, cols;
    std::unique_ptr<fftw_complex, decltype(&fftw_free)> data;
    Fourier(int r, int c) : rows(r), cols(c), data(fftw_alloc_complex(size_t(r) * c), fftw_free) {
        if (!data)
            throw std::bad_alloc();
        clear();
    }
    void clear() {
        for (size_t i = 0; i < size_t(rows) * cols; ++i)
            data.get()[i][0] = data.get()[i][1] = 0.;
    }
    double &at(int y, int x) {
        return data.get()[size_t((y + rows) % rows) * cols + (x + cols) % cols][0];
    }
    void transform(int sign) {
        auto plan = fftw_plan_dft_2d(rows, cols, data.get(), data.get(), sign, FFTW_ESTIMATE);
        if (!plan)
            throw std::runtime_error("cannot plan POINT covariance transform");
        fftw_execute(plan);
        fftw_destroy_plan(plan);
    }
    double power(size_t i) const {
        const auto &z = data.get()[i];
        return z[0] * z[0] + z[1] * z[1];
    }
    void correlate() {
        transform(FFTW_FORWARD);
        for (size_t i = 0; i < size_t(rows) * cols; ++i) {
            data.get()[i][0] = power(i) / (double(rows) * cols);
            data.get()[i][1] = 0.;
        }
        transform(FFTW_BACKWARD);
    }
};
} // namespace

// C0 supplies spatial correlations. BASE needs only the amplitude scale.
static std::optional<NoiseModel> learn(const Map &m, const Gaussian &p, int half, bool base) {
    if (!base && std::min(m.cols, m.rows) <= lag)
        return {};
    double mask = (base ? 3. : 4.) * std::sqrt(8. * std::log(2.)) * std::max(p[3], p[4]);
    std::vector<double> coverage;
    std::vector<int> background;
    double mean = 0.;
    for (int i = 0; i < int(m.signal.size()); ++i) {
        bool good = m.support[i] && std::isfinite(m.signal[i]) &&
                    std::isfinite(m.normalization[i]) && m.normalization[i] > 0;
        if (!good)
            continue;
        double x = offset(i % m.cols + 1. - m.ref_x, m.step_x);
        double y = offset(i / m.cols + 1. - m.ref_y, m.step_y);
        if (std::hypot(x - p[1], y - p[2]) <= mask)
            continue;
        coverage.push_back(m.normalization[i]);
        background.push_back(i);
        mean += m.signal[i];
    }
    if (coverage.size() < 200)
        return {};
    mean /= coverage.size();
    std::sort(coverage.begin(), coverage.end());
    std::vector<double> edges;
    for (int k = 0; k <= 5; ++k) {
        double t = (coverage.size() - 1) * (k * .2);
        size_t i = size_t(t);
        double a = coverage[i], b = coverage[std::min(i + 1, coverage.size() - 1)];
        double e = t - i < .5 ? a + (b - a) * (t - i) : b - (b - a) * (1. - (t - i));
        if (edges.empty() || edges.back() != e)
            edges.push_back(e);
    }
    if (edges.size() == 1)
        edges.push_back(edges.front());
    auto bin = [&](int i) {
        auto it = std::upper_bound(edges.begin() + 1, edges.end() - 1, m.normalization[i]);
        return size_t(it - edges.begin() - 1);
    };
    std::vector<double> scale(edges.size() - 1);
    std::vector<int> counts(scale.size());
    for (int i : background) {
        auto b = bin(i);
        double r = m.signal[i] - mean;
        scale[b] += r * r;
        ++counts[b];
    }
    for (size_t b = 0; b < scale.size(); ++b) {
        if (!counts[b])
            continue;
        if (counts[b] < 100 || !(scale[b] > 0))
            return {};
        scale[b] = std::sqrt(scale[b] / (counts[b] - 1.));
    }

    NoiseModel model;
    model.scale.resize(m.signal.size());
    model.half = half;
    for (size_t i = 0; i < m.signal.size(); ++i) {
        double c = m.normalization[i];
        if (m.support[i] && std::isfinite(m.signal[i]) && std::isfinite(c) && c > 0 &&
            (!base || c >= edges.front()))
            model.scale[i] = scale[bin(int(i))];
    }
    if (base) {
        double mean_square = 0.;
        for (int i : background) {
            double value = (m.signal[i] - mean) / model.scale[i];
            mean_square += value * value;
        }
        double rms = std::sqrt(mean_square / background.size());
        if (!(rms > 0 && std::isfinite(rms)))
            return {};
        for (auto &s : model.scale)
            s *= rms;
        return model;
    }
    // Both transforms are zero-padded far enough that retained lags have
    // no wraparound. Normalize each lag by its own observed pair count.
    int rows = fast_size(m.rows + lag), cols = fast_size(m.cols + lag);
    Fourier pairs(rows, cols), z(rows, cols);
    for (int i : background) {
        pairs.at(i / m.cols, i % m.cols) = 1.;
        z.at(i / m.cols, i % m.cols) = (m.signal[i] - mean) / scale[bin(i)];
    }
    pairs.correlate();
    z.correlate();
    double c0 = z.at(0, 0) / background.size();
    if (!(c0 > 0) || !std::isfinite(c0))
        return {};
    int grid = fast_size(2 * std::max(49, 2 * half + 1) + 2);
    Fourier psd(grid, grid);
    auto taper = [](int d) { return .5 * (1. + std::cos(std::acos(-1.) * d / (lag + 1.))); };
    for (int y = -lag; y <= lag; ++y)
        for (int x = -lag; x <= lag; ++x) {
            double n = std::round(pairs.at(y, x));
            if (n >= 200)
                psd.at(y, x) = z.at(y, x) * taper(x) * taper(y) / (n * c0);
        }
    psd.transform(FFTW_FORWARD);

    model.grid = grid;
    model.power.resize(size_t(grid) * grid);
    for (size_t i = 0; i < model.power.size(); ++i)
        model.power[i] = std::max(0., psd.data.get()[i][0]);
    for (auto &s : model.scale)
        s *= std::sqrt(c0);
    return model;
}

std::optional<double> noise(const Map &m, const Gaussian &p, const std::vector<double> &q, int half,
                            SelectionNoise &models, bool feedback) {
    if (!models.c0) {
        models.c0 = learn(m, p, half, false);
        if (!models.c0)
            return {};
        if (feedback) {
            models.base = learn(m, p, half, true);
            if (!models.base)
                return {};
        }
    }
    const auto &c0 = *models.c0;
    if (c0.half != half || c0.scale.size() != q.size())
        throw std::logic_error("C0 shape mismatch");
    int grid = c0.grid;
    Fourier weights(grid, grid);
    int cx = int(std::nearbyint(m.ref_x)) - 1, cy = int(std::nearbyint(m.ref_y)) - 1;
    for (int i = 0; i < int(q.size()); ++i)
        if (q[i] != 0) {
            double s = c0.scale[i];
            if (!(s > 0))
                return {};
            weights.at(i / m.cols - cy + half, i % m.cols - cx + half) = q[i] * s;
        }
    weights.transform(FFTW_FORWARD);
    double mass = 0., weighted = 0.;
    for (size_t i = 0; i < size_t(grid) * grid; ++i) {
        double positive = c0.power[i];
        mass += positive;
        weighted += positive * weights.power(i);
    }
    if (!(mass > 0 && weighted > 0 && std::isfinite(weighted)))
        return {};
    return std::sqrt(weighted / mass);
}
} // namespace citlali::point::detail
