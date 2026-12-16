#include "citlali/core/point/pointing_table.h"
#include <limits>
#include <stdexcept>
using namespace citlali::point;
namespace {
void check(bool ok) {
    if (!ok)
        throw std::runtime_error("table control failed");
}
void withheld(const TableProducts &t, const std::string &reason) {
    check(t.ecsv.empty() && t.filename.empty() &&
          t.decision_json.find("\"pointing_eligible\":false") != std::string::npos &&
          t.decision_json.find(reason) != std::string::npos);
}
} // namespace
int main() {
    TableMetadata m{123456, "Neptune",        "2026-01-01", "tel.nc", std::string(64, 'a'),
                    60000., {0., 0., 0., 0.}, {0., 0.},     {0.}};
    std::vector<BandProduct> v;
    for (std::string band : {"a2000", "a1400", "a1100"}) {
        Measurement ok;
        ok.status = FitStatus::accepted;
        ok.fitted = Gaussian{100., 8., -16., 3., 4., 0., 2.};
        v.push_back({123456, 9, band, "toltec_point_123456_" + band + "_successor.fits",
                     std::string(64, 'c'), "product-" + band, ok});
    }
    auto test = [&](const TableMetadata &x) { return pointing_table(123456, x, v); };
    auto t = test(m);
    check(!t.ecsv.empty() && t.ecsv.find("a1100") < t.ecsv.find("a2000"));
    withheld(pointing_table(123456, std::nullopt, v), "not supplied");
    auto invalid = m;
    invalid.az[1] = .001;
    withheld(test(invalid), "nonzero applied corrections");
    invalid = m;
    invalid.alt.clear();
    withheld(test(invalid), "correction context");
    invalid = m;
    invalid.user_paddle[2].reset();
    withheld(test(invalid), "User/Paddle");
    invalid = m;
    invalid.telescope_sha256 = "bad";
    withheld(test(invalid), "telescope input");
    invalid = m;
    invalid.observation++;
    withheld(test(invalid), "observation differs");
    invalid = m;
    invalid.mjd = std::numeric_limits<double>::infinity();
    withheld(test(invalid), "MJD");
    for (auto status : {FitStatus::unavailable, FitStatus::failed}) {
        v[1].measurement.status = status;
        withheld(test(m), "not qualified for a1400");
    }
    v[1].measurement.status = FitStatus::accepted;
    auto throws = [&]() {
        try {
            test(m);
        } catch (const std::invalid_argument &) {
            return true;
        }
        return false;
    };
    v[0].cycle = 8;
    check(throws());
    v[0].cycle = 9;
    v.push_back(v[0]);
    check(throws());
    v.pop_back();
    v.back().measurement.fitted.reset();
    check(throws());
    v.pop_back();
    withheld(test(m), "all three arrays");
}
