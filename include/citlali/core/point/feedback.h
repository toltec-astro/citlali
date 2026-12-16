#pragma once
#include "citlali/core/point/final_measurement.h"
#include <memory>

namespace citlali::point {

struct FrameIdentity {
    std::string observation, band, frozen_health, map_sha256;
    int cycle{};
};

// The image is a square crop centered at the AST reference pixel, in
// mJy per nominal beam. Indices are row-major in the input map orientation.
// Unsupported pixels are NaN. Supported pixels outside the component are zero.
struct Selection {
    FrameIdentity parent;
    Measurement fit;
    int half{}, anchor_row{}, anchor_column{};
    std::vector<std::uint8_t> valid, admitted;
    std::vector<double> brightness;
    std::vector<std::array<double, 2>> unsupported_neighbors_arcsec;
    bool boundary_contact{};
    std::string stop;
    bool ready() const { return stop.empty() && !brightness.empty(); }
};

// Serial per-array, per-observation state. Only M0 learns the two noise
// models. Each subsequent total image replaces the entire selected source.
// A stopped selection is terminal. The observation owner coordinates bands.
class Feedback {
  public:
    Feedback();
    ~Feedback();
    Feedback(const Feedback &) = delete;
    Feedback &operator=(const Feedback &) = delete;
    Selection select(const FrameIdentity &, const Map &);

  private:
    struct State;
    std::unique_ptr<State> state;
};
} // namespace citlali::point
