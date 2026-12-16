#include "citlali/core/point/final_measurement.h"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include "final_noise.h"

namespace citlali::point {
namespace {
using V = Eigen::VectorXd;
using M = Eigen::MatrixXd;
constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double eps = std::numeric_limits<double>::epsilon();
constexpr double tol = 1.e-12;
constexpr double pi = 3.14159265358979323846;
constexpr double floor_sigma = 1.5;
constexpr double search = 30.;
constexpr double disk = 40.;
const V lower = (V(7) << 0., -search, -search, floor_sigma, floor_sigma, -inf, -inf).finished();
const V upper = (V(7) << inf, search, search, 20., 20., inf, inf).finished();

struct Pixel {
    int index;
    double x, y, value;
};
struct Evaluation {
    V residual;
    M jac;
    double cost;
    Evaluation(const std::vector<Pixel> &pixels, const V &p)
        : residual(pixels.size()), jac(pixels.size(), 7) {
        const double c = std::cos(p[5]), s = std::sin(p[5]), a = p[3], b = p[4];
        int i = 0;
        for (auto &z : pixels) {
            double u = c * (z.x - p[1]) + s * (z.y - p[2]),
                   v = -s * (z.x - p[1]) + c * (z.y - p[2]);
            double g = std::exp(-0.5 * ((u / a) * (u / a) + (v / b) * (v / b))), ag = p[0] * g;
            residual[i] = p[6] + ag - z.value;
            jac.row(i++) << g, ag * (c * u / (a * a) - s * v / (b * b)),
                ag * (s * u / (a * a) + c * v / (b * b)), ag * u * u / (a * a * a),
                ag * v * v / (b * b * b), ag * u * v * (1 / (b * b) - 1 / (a * a)), 1.;
        }
        cost = 0.5 * residual.squaredNorm();
        if (!std::isfinite(cost) || !jac.allFinite())
            throw std::runtime_error("nonfinite Gaussian calculation");
    }
};

Gaussian parameters(const V &p) {
    Gaussian out;
    std::copy_n(p.data(), 7, out.begin());
    return out;
}

// Coleman-Li scaling. For a gradient pointing towards a finite bound,
// use distance in Jacobian-scaled coordinates and add diagonal curvature.
struct Region {
    V scale, gradient;
    M augmented;
    double optimality;
    Region(const V &p, const Evaluation &e, const V &norms)
        : scale(7), gradient(7), augmented(M::Zero(e.jac.rows() + 7, 7)), optimality(0.) {
        const V g = e.jac.transpose() * e.residual;
        for (int i = 0; i < 7; ++i) {
            double dist = g[i] < 0 ? upper[i] - p[i] : p[i] - lower[i];
            bool bound = g[i] != 0 && std::isfinite(dist);
            optimality = std::max(optimality, std::abs(g[i]) * (bound ? dist : 1.));
            scale[i] = bound ? std::sqrt(dist / norms[i]) : 1. / norms[i];
            if (bound)
                augmented(e.jac.rows() + i, i) = std::sqrt(std::abs(g[i]) / norms[i]);
        }
        gradient = g.cwiseProduct(scale);
        augmented.topRows(e.jac.rows()) = e.jac * scale.asDiagonal();
    }
    double value(const V &step) const {
        return gradient.dot(step) + .5 * (augmented * step).squaredNorm();
    }
    V minimum(const V &base, const V &direction, double lo, double hi) const {
        V d = augmented * direction;
        double slope = gradient.dot(direction) + d.dot(augmented * base);
        double t = d.squaredNorm() > 0 ? -slope / d.squaredNorm() : (slope < 0 ? hi : lo);
        return base + std::clamp(t, lo, hi) * direction;
    }
    // Intersect a ray with the parameter box in scaled coordinates.
    V hits(const V &p, const V &dir) const {
        V result(7);
        for (int i = 0; i < 7; ++i) {
            double d = dir[i] * scale[i];
            result[i] = d == 0 ? inf : ((d > 0 ? upper[i] : lower[i]) - p[i]) / d;
        }
        return result;
    }
    V feasible(const V &p, const V &step, double radius) const {
        const V distances = hits(p, step);
        double t = distances.minCoeff();
        if (t >= 1.)
            return step;
        double fraction = std::max(.995, 1. - optimality);
        V boundary = t * step, reflected = step;
        for (int i = 0; i < 7; ++i)
            if (distances[i] == t)
                reflected[i] *= -1;
        V best = fraction * boundary;
        double b = boundary.dot(reflected), a = reflected.squaredNorm();
        double edge =
            (std::sqrt(std::max(0., b * b + a * (radius * radius - boundary.squaredNorm()))) - b) /
            a;
        double box = hits(p + scale.cwiseProduct(boundary), reflected).minCoeff();
        double lo = (1. - fraction) * t / std::min(edge, box),
               hi = box <= edge ? fraction * box : edge;
        if (lo <= hi && lo >= 0) {
            V candidate = minimum(boundary, reflected, lo, hi);
            if (value(candidate) < value(best))
                best = candidate;
        }
        double limit = radius / gradient.norm(), maxbox = hits(p, -gradient).minCoeff();
        V steep = minimum(V::Zero(7), -gradient, 0., maxbox < limit ? fraction * maxbox : limit);
        return value(steep) < value(best) ? steep : best;
    }
};

// Solve the seven-dimensional trust-region subproblem by shifting the
// squared singular values. Reuse one decomposition across rejected steps.
struct Subproblem {
    Eigen::JacobiSVD<M> svd;
    V rhs;
    bool full;
    Subproblem(const Region &region, const Evaluation &e)
        : svd(region.augmented, Eigen::ComputeThinU | Eigen::ComputeThinV),
          rhs(svd.matrixU().topRows(e.residual.size()).transpose() * e.residual),
          full(svd.singularValues()[6] > eps * e.residual.size() * svd.singularValues()[0]) {}
    V step(double radius, double &lambda) const {
        const V &s = svd.singularValues();
        V w = s.cwiseProduct(rhs);
        double hi = w.norm() / radius, lo = 0;
        if (full) {
            V gauss = rhs.cwiseQuotient(s);
            if (gauss.norm() <= radius) {
                lambda = 0.;
                return -(svd.matrixV() * gauss);
            }
            lo = (gauss.norm() - radius) * gauss.norm() / gauss.cwiseQuotient(s).squaredNorm();
        }
        const V ss = s.cwiseProduct(s);
        for (int attempt = 0; attempt < 10; ++attempt) {
            if (lambda < lo || lambda > hi || lambda == 0.)
                lambda = std::max(.001 * hi, std::sqrt(lo * hi));
            V den = ss.array() + lambda, y = w.cwiseQuotient(den);
            double n = y.norm(), diff = n - radius;
            if (diff < 0)
                hi = lambda;
            double delta = diff * n / y.cwiseQuotient(den).dot(y);
            lo = std::max(lo, lambda + delta);
            lambda += n / radius * delta;
            if (std::abs(diff) < .01 * radius)
                break;
        }
        V y = w.array() / (ss.array() + lambda);
        return -(svd.matrixV() * y) * (radius / y.norm());
    }
};

bool solve(const std::vector<Pixel> &pixels, V &p, Measurement &out) {
    for (int i = 0; i < 5; ++i) {
        if (p[i] < lower[i] || p[i] > upper[i])
            throw std::invalid_argument("infeasible Gaussian initialization");
        double margin = 1.e-10 * std::max(1., std::abs(lower[i]));
        if (p[i] - lower[i] <= margin)
            p[i] = lower[i] + margin;
        if (std::isfinite(upper[i]) && upper[i] - p[i] <= 1.e-10 * upper[i])
            p[i] = upper[i] * (1. - 1.e-10);
    }
    Evaluation e(pixels, p);
    out.evaluations = 1;
    V norms = e.jac.colwise().norm().transpose();
    for (int i = 0; i < 7; ++i)
        if (norms[i] == 0)
            norms[i] = 1.;
    double radius = 0., lambda = 0.;
    while (out.evaluations < 3000) {
        Region region(p, e, norms);
        if (region.optimality < tol)
            return true;
        if (out.evaluations == 1)
            radius = p.cwiseQuotient(region.scale).norm();
        Subproblem sub(region, e);
        while (out.evaluations < 3000) {
            V h = region.feasible(p, sub.step(radius, lambda), radius);
            if (!h.allFinite())
                throw std::runtime_error("invalid trust region step");
            V trial = p + region.scale.cwiseProduct(h);
            for (int i = 0; i < 5; ++i) {
                if (trial[i] <= lower[i])
                    trial[i] = std::nextafter(lower[i], upper[i]);
                if (trial[i] >= upper[i])
                    trial[i] = std::nextafter(upper[i], lower[i]);
            }
            Evaluation next(pixels, trial);
            ++out.evaluations;
            double actual = e.cost - next.cost, predicted = -region.value(h);
            double ratio =
                predicted > 0 ? actual / predicted : (actual == 0 && predicted == 0 ? 1. : 0.);
            bool done = (actual < tol * e.cost && ratio > .25) ||
                        (trial - p).norm() < tol * (tol + p.norm());
            double old = radius;
            if (ratio < .25)
                radius = .25 * h.norm();
            else if (ratio > .75 && h.norm() > .95 * radius)
                radius *= 2.;
            if (actual > 0) {
                p = trial;
                e = std::move(next);
                norms = norms.cwiseMax(e.jac.colwise().norm().transpose());
            }
            if (done)
                return true;
            if (!(radius > 0))
                return false;
            lambda *= old / radius;
            if (actual > 0)
                break;
        }
    }
    return false;
}

// The amplitude is identifiable even if a circular source has no unique
// rotation. Test the amplitude direction against the retained right subspace.
V sensitivity(const M &jac, int &rank) {
    Eigen::JacobiSVD<M> svd(jac, Eigen::ComputeThinU | Eigen::ComputeThinV);
    const auto &s = svd.singularValues();
    const double tolerance = eps * jac.rows();
    rank = (s.array() > tolerance * s[0]).count();
    auto basis = svd.matrixV().leftCols(rank);
    V amplitude = basis.row(0).transpose();
    if ((V::Unit(7, 0) - basis * amplitude).norm() > 100 * tolerance)
        return {};
    return svd.matrixU().leftCols(rank) * amplitude.cwiseQuotient(s.head(rank));
}

void count_coverage(const Map &m, const std::vector<Pixel> &pixels, const V &p, Measurement &out) {
    auto quadrant = [](double dx, double dy) { return int(dx >= 0) + 2 * int(dy >= 0); };
    for (auto &z : pixels) {
        double dx = z.x - p[1], dy = z.y - p[2], distance = std::hypot(dx, dy);
        if (distance <= m.beam / 2)
            ++out.core;
        if (distance <= m.beam)
            ++out.quadrants[quadrant(dx, dy)];
    }
    // Count even the nominal pixel centers outside the fit stamp.
    int half = int(std::ceil(m.beam / std::abs(m.step_x))) + 1;
    int cx = int(std::nearbyint(p[1] / m.step_x)), cy = int(std::nearbyint(p[2] / m.step_y));
    for (int y = cy - half; y <= cy + half; ++y)
        for (int x = cx - half; x <= cx + half; ++x) {
            double dx = detail::offset(x, m.step_x) - p[1], dy = detail::offset(y, m.step_y) - p[2];
            if (std::hypot(dx, dy) <= m.beam)
                ++out.nominal[quadrant(dx, dy)];
        }
}
} // namespace

Measurement measure_final(const Map &m) {
    detail::SelectionNoise fresh;
    return detail::measure(m, fresh, false);
}

Measurement detail::measure(const Map &m, SelectionNoise &models, bool feedback) {
    Measurement out;
    auto reject = [&](std::string reason, FitStatus status = FitStatus::failed) {
        out.status = status;
        out.reason = std::move(reason);
        return out;
    };
    if (m.cols <= 0 || m.rows <= 0 || m.signal.size() != size_t(m.cols) * m.rows ||
        m.signal.size() > size_t(std::numeric_limits<int>::max()) ||
        m.normalization.size() != m.signal.size() || m.support.size() != m.signal.size())
        throw std::invalid_argument("inconsistent POINT planes");
    if (!(m.step_x < 0 && m.step_y > 0 && std::abs(m.step_x + m.step_y) <= 1e-10 && m.beam > 0 &&
          m.beam <= 20 * std::sqrt(8 * std::log(2.)) && m.ref_x >= 1 && m.ref_x <= m.cols &&
          m.ref_y >= 1 && m.ref_y <= m.rows &&
          std::abs(m.ref_x - std::nearbyint(m.ref_x)) <= 1e-8 &&
          std::abs(m.ref_y - std::nearbyint(m.ref_y)) <= 1e-8))
        throw std::invalid_argument("invalid POINT grid or nominal beam");
    int cx = int(std::nearbyint(m.ref_x)) - 1, cy = int(std::nearbyint(m.ref_y)) - 1;
    if (std::ceil(disk / std::abs(detail::offset(1, m.step_x))) >
        std::min({cx, cy, m.cols - 1 - cx, m.rows - 1 - cy}))
        return reject("truncated_stamp", FitStatus::unavailable);
    if (std::any_of(m.support.begin(), m.support.end(), [](auto bit) { return bit > 1; }))
        throw std::invalid_argument("nonbinary support");
    int half = int(std::ceil(disk / std::abs(detail::offset(1, m.step_x))));
    std::vector<Pixel> pixels;
    std::vector<double> values;
    int total = 0, central = 0;
    Pixel peak{0, 0., 0., -inf};
    for (int y = -half; y <= half; ++y)
        for (int x = -half; x <= half; ++x) {
            int i = (cy + y) * m.cols + cx + x;
            Pixel z{i, detail::offset(x, m.step_x), detail::offset(y, m.step_y), m.signal[i]};
            double r = std::hypot(z.x, z.y);
            if (r > disk)
                continue;
            ++total;
            if (!m.support[i])
                continue;
            if (!std::isfinite(z.value))
                return reject("invalid_supported_pixel", FitStatus::unavailable);
            pixels.push_back(z);
            values.push_back(z.value);
            if (r <= search) {
                ++central;
                if (z.value > peak.value)
                    peak = z;
            }
        }
    out.fit_pixels = int(pixels.size());
    if (5LL * out.fit_pixels < 4LL * total || out.fit_pixels < 30 || central < 10)
        return reject("insufficient_fit_support");
    std::sort(values.begin(), values.end());
    double background = .5 * (values[(values.size() - 1) / 2] + values[values.size() / 2]);
    double width = std::max(floor_sigma, m.beam / std::sqrt(8. * std::log(2.)));
    V p(7);
    p << std::max(0., peak.value - background), peak.x, peak.y, width, width, 0., background;
    out.seed = parameters(p);
    bool ok = solve(pixels, p, out);
    p[5] -= pi * std::floor(p[5] / pi + .5);
    out.fitted = parameters(p);
    if (!ok)
        return reject("nonconvergence");
    if (p[0] <= 0)
        return reject("nonpositive_peak");
    if (std::hypot(p[1], p[2]) > search)
        return reject("outside_search");
    if (std::min(p[3], p[4]) - floor_sigma <= tol * floor_sigma)
        return reject("width_floor");
    count_coverage(m, pixels, p, out);
    if (!out.core)
        return reject("missing_core");
    for (int k = 0; k < 4; ++k)
        if (!out.nominal[k] || 2 * out.quadrants[k] < out.nominal[k])
            return reject("missing_quadrant");

    const V q = sensitivity(Evaluation(pixels, p).jac, out.rank);
    if (!q.size())
        return reject("unidentifiable_amplitude", FitStatus::unavailable);
    std::vector<double> weights(m.signal.size());
    for (int i = 0; i < q.size(); ++i)
        weights[pixels[i].index] = q[i];
    out.sigma_amplitude = detail::noise(m, *out.fitted, weights, half, models, feedback);
    if (!out.sigma_amplitude)
        return reject("unavailable_covariance", FitStatus::unavailable);
    for (auto &z : pixels)
        if (!(models.c0->scale[z.index] > 0 && std::isfinite(models.c0->scale[z.index])))
            return reject("unavailable_covariance", FitStatus::unavailable);
    out.snr = p[0] / *out.sigma_amplitude;
    if (!std::isfinite(*out.snr))
        throw std::runtime_error("nonfinite S/N");
    if (*out.snr <= 10.)
        return reject("low_snr");
    out.status = FitStatus::accepted;
    return out;
}

std::optional<MeasuredRow> measured_row(const Measurement &fit) {
    if (!fit.accepted())
        return {};
    if (!fit.fitted || !std::all_of(fit.fitted->begin(), fit.fitted->end(),
                                    [](double v) { return std::isfinite(v); }))
        throw std::invalid_argument("inconsistent accepted POINT measurement");
    const auto &p = *fit.fitted;
    return MeasuredRow{p[0], p[1], p[2]};
}
} // namespace citlali::point
