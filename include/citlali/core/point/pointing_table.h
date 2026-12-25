#pragma once
#include "citlali/core/point/final_measurement.h"
#include <array>
#include <optional>
#include <string>
#include <vector>

namespace citlali::point {
// Resolved telescope metadata. Preserve native User/Paddle header values.
// Applied offsets are arcsec. A missing field cannot default to a zero correction.
struct TableMetadata {
    int observation{};
    std::string source, date, telescope_path, telescope_sha256;
    double mjd{};
    std::array<std::optional<double>, 4> user_paddle{}; // AzUser, AzPaddle, ElUser, ElPaddle
    std::vector<double> az, alt;
};

struct BandProduct {
    int observation{}, cycle{};
    std::string band, filename, digest, identity;
    Measurement measurement;
};

// Render the complete pair before publication by the owning observation.
// On scientific withholding, publish only the decision. Integrity failures throw.
struct TableProducts {
    std::string decision_json, filename, ecsv;
};
TableProducts pointing_table(int observation, const std::optional<TableMetadata> &,
                             const std::vector<BandProduct> &, bool extinction_omitted = false);
} // namespace citlali::point
