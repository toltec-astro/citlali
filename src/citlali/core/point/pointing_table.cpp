#include "citlali/core/point/pointing_table.h"
#include "citlali/core/utils/sha256.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace citlali::point {
namespace {
const char *const bands[] = {"a1100", "a1400", "a2000"};
const char *const keys[] = {"AzUserOff", "AzPaddleOff", "ElUserOff", "ElPaddleOff"};
constexpr auto scope = "conditional source-selection sigma_A is not a calibration uncertainty";

bool digest_ok(const std::string &s) {
    return s.size() == 64 && s.find_first_not_of("0123456789abcdef") == std::string::npos;
}
bool blank(const std::string &s) {
    return s.find_first_not_of(" \t\n\r") == std::string::npos;
}
std::string quote(const std::string &value) {
    // JSON string scalars are also valid in ECSV's YAML metadata.
    std::ostringstream os;
    os << '"';
    for (unsigned char c : value) {
        if (c == '"' || c == '\\')
            os << '\\' << c;
        else if (c < 32)
            os << "\\u00" << std::hex << std::setw(2) << std::setfill('0') << int(c);
        else
            os << c;
    }
    os << '"';
    return os.str();
}
std::string metadata_problem(int obs, const std::optional<TableMetadata> &context) {
    if (!context)
        return "POINT observation metadata was not supplied";
    auto &m = *context;
    if (m.observation != obs)
        return "POINT metadata observation differs from the published maps";
    if (blank(m.source) || blank(m.date))
        return "POINT source or observation date is unavailable";
    if (!(std::isfinite(m.mjd) && m.mjd > 0))
        return "POINT mean observation MJD is unavailable";
    for (auto x : m.user_paddle)
        if (!x || !std::isfinite(*x))
            return "POINT User/Paddle metadata is unavailable";
    if (blank(m.telescope_path) || !digest_ok(m.telescope_sha256))
        return "POINT telescope input identity is unavailable";
    for (auto axis : {&m.az, &m.alt}) {
        if (axis->empty() || axis->size() > 2 ||
            std::any_of(axis->begin(), axis->end(), [](double x) { return !std::isfinite(x); }))
            return "POINT applied correction context is unavailable";
        for (double x : *axis)
            if (x != 0)
                return "POINT table withheld: nonzero applied corrections require a qualified "
                       "residual-to-measurement adapter";
    }
    return {};
}

std::string render(const TableMetadata &m, const std::array<MeasuredRow, 3> &rows,
                   const std::string &sources, bool extinction_omitted) {
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << std::setprecision(17) << std::showpoint;
    os << "# %ECSV 1.0\n# ---\n# datatype:\n# - {name: array, datatype: int64}\n";
    for (auto name : {"amp", "amp_err", "x_t", "x_t_err", "y_t", "y_t_err"})
        os << "# - {name: " << name << ", unit: " << (name[0] == 'a' ? "mJy / beam" : "arcsec")
           << ", datatype: float64}\n";
    os << "# meta: !!omap\n# - {obsnum: " << m.observation << "}\n# - {source: " << quote(m.source)
       << "}\n# - {date: " << quote(m.date) << "}\n# - {mjd: " << m.mjd << "}\n";
    for (int i = 0; i < 4; ++i)
        os << "# - {Header.PointModel." << keys[i] << ": " << *m.user_paddle[i] << "}\n";
    if (extinction_omitted)
        os << "# - {extinction_applied: false}\n# - {amplitude_scope: attenuated-astrometry-only}\n";
    os << "# - {schema: citlali-configured-point-astrometry-table-v1}\n"
          "# - {Radesys: altaz}\n# - array_order: ['0: a1100', '1: a1400', '2: a2000']\n"
          "# - {pointing_eligible: true}\n# - {calibration_eligible: false}\n"
          "# - {uncertainty_status: unavailable}\n# - {uncertainty_scope: "
       << quote(scope)
       << "}\n"
          "# - {signal_meaning: 'mJy per nominal beam; not a measured beam or full response'}\n"
          "# - {measurements_are_corrections: false}\n"
          "# - applied_pointing_offsets:\n#     alt: "
       << (m.alt.size() == 1 ? "[0]" : "[0, 0]")
       << "\n"
          "#     az: "
       << (m.az.size() == 1 ? "[0]" : "[0, 0]")
       << "\n"
          "# - telescope_input: {path: "
       << quote(m.telescope_path) << ", sha256: " << quote(m.telescope_sha256)
       << "}\n"
          "# - source_products: "
       << sources
       << "\n# schema: astropy-2.0\n"
          "array amp amp_err x_t x_t_err y_t y_t_err\n";
    for (int i = 0; i < 3; ++i)
        os << i << " " << rows[i].amplitude << " nan " << rows[i].az_arcsec << " nan "
           << rows[i].el_arcsec << " nan\n";
    return os.str();
}
} // namespace

TableProducts pointing_table(int obs, const std::optional<TableMetadata> &context,
                             const std::vector<BandProduct> &products, bool extinction_omitted) {
    if (obs <= 0)
        throw std::invalid_argument("invalid POINT observation");
    std::array<const BandProduct *, 3> ordered{};
    for (auto &b : products) {
        auto it = std::find(std::begin(bands), std::end(bands), b.band);
        if (b.observation != obs || b.cycle < 0 || b.cycle != products.front().cycle ||
            it == std::end(bands) || !digest_ok(b.digest) || blank(b.identity) ||
            b.filename != "toltec_point_" + std::to_string(obs) + "_" + b.band + "_successor.fits")
            throw std::invalid_argument("POINT product identity mismatch");
        auto &slot = ordered[it - std::begin(bands)];
        if (slot)
            throw std::invalid_argument("duplicate POINT band");
        slot = &b;
    }
    std::string cause = metadata_problem(obs, context);
    std::array<MeasuredRow, 3> rows{};
    std::string sources = "[";
    for (int i = 0; i < 3; ++i) {
        if (!ordered[i]) {
            if (cause.empty())
                cause = "POINT table requires final fit measurements for all three arrays";
            continue;
        }
        const auto &b = *ordered[i];
        if (sources.size() > 1)
            sources += ",";
        sources += "{\"array\":" + quote(b.band) + ",\"map\":" + quote(b.filename) +
                   ",\"sha256\":" + quote(b.digest) +
                   ",\"native_product_identity\":" + quote(b.identity) + "}";
        if (auto row = measured_row(b.measurement))
            rows[i] = *row;
        else if (cause.empty())
            cause = "POINT fit is not qualified for " + b.band + ": " + b.measurement.reason;
    }
    sources += "]";
    TableProducts result;
    bool publish = cause.empty();
    if (publish) {
        result.filename = "ppt_successor_pointing_" + std::to_string(obs) + "_citlali.ecsv";
        result.ecsv = render(*context, rows, sources, extinction_omitted);
    }
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << "{\"schema\":\"citlali-configured-point-table-v1\",\"observation\":" << obs
       << (extinction_omitted ? ",\"extinction_applied\":false" : "")
       << ",\"status\":" << quote(publish ? "published" : "withheld")
       << ",\"cause\":" << (publish ? "null" : quote(cause))
       << ",\"table\":" << (publish ? quote(result.filename) : "null")
       << ",\"sha256\":" << (publish ? quote(utils::sha256(result.ecsv)) : "null")
       << ",\"pointing_eligible\":" << std::boolalpha << publish
       << ",\"calibration_eligible\":false,\"uncertainty_status\":\"unavailable\",\"uncertainty_"
          "scope\":"
       << quote(scope)
       << ",\"frame\":\"delta-source-AltAz\",\"measurement_axes\":[\"tangent_azimuth\","
          "\"elevation\"],"
          "\"measurement_units\":\"arcsec\",\"measurements_are_corrections\":false,\"source_"
          "products\":"
       << sources << "}\n";
    result.decision_json = os.str();
    return result;
}
} // namespace citlali::point
