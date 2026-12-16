// Read fixed map bundles only. The Python reference products stay outside
// this executable. Output is a local diagnostic stream, never a model input.
#include "map_reader.h"
#include "citlali/core/point/feedback.h"
#include "citlali/core/utils/sha256.h"
#include <yaml-cpp/yaml.h>
#include <filesystem>

namespace {
template <class T> void emit(const std::vector<T> &v) {
    if (!v.empty())
        std::cout.write(reinterpret_cast<const char *>(v.data()), v.size() * sizeof(T));
}
void run(const std::filesystem::path &dir, Feedback &selector) {
    auto bundle = YAML::LoadFile((dir / "bundle.yaml").string());
    auto path = dir / "map.fits";
    FrameIdentity id{bundle["observation"].as<std::string>(), bundle["array"].as<std::string>(),
                     bundle["frozen_health_identity"].as<std::string>(),
                     citlali::utils::sha256_file(path), bundle["cycle_index"].as<int>()};
    require(bundle["schema"].as<std::string>() == "citlali-forward-map-bundle-v1" &&
                bundle["outcome"].as<std::string>() == "success" &&
                bundle["files"]["map.fits"].as<std::string>() == id.map_sha256,
            "map binding mismatch");
    Reader reader(path.c_str());
    require(reader.label("ARRAY") == id.band &&
                reader.number("NOMBFWHM") == bundle["nominal_beam_fwhm_arcsec"].as<double>(),
            "array or beam differs");
    auto wcs = bundle["WCS"];
    for (auto k : {"ASTFRAME", "CTYPE1", "CTYPE2", "CUNIT1", "CUNIT2"})
        require(wcs[k].as<std::string>() == reader.label(k), "frame mismatch");
    for (auto k : {"CRPIX1", "CRPIX2", "CDELT1", "CDELT2", "CRVAL1", "CRVAL2"})
        require(wcs[k].as<double>() == reader.number(k), "grid mismatch");
    auto m = reader.load();
    require(wcs["rows"].as<int>() == m.rows && wcs["columns"].as<int>() == m.cols,
            "grid shape mismatch");
    auto r = selector.select(id, m);
    std::cout << id.cycle << " " << (r.ready() ? "ready" : r.stop) << " " << r.half << " "
              << r.anchor_row << " " << r.anchor_column << " " << r.boundary_contact << " "
              << r.unsupported_neighbors_arcsec.size() << " " << r.fit.snr.value_or(NAN);
    if (r.fit.fitted)
        for (double v : *r.fit.fitted)
            std::cout << " " << v;
    std::cout << "\n";
    if (r.ready()) {
        emit(r.valid);
        emit(r.admitted);
        emit(r.brightness);
        for (auto &xy : r.unsupported_neighbors_arcsec)
            std::cout.write(reinterpret_cast<const char *>(xy.data()), 2 * sizeof(double));
    }
}
} // namespace

int main(int argc, char **argv) try {
    require(argc >= 2, "usage: point_saved_feedback M0_BAND_DIR [M1_BAND_DIR ...]");
    std::cout.exceptions(std::ios::badbit | std::ios::failbit);
    std::cout << std::setprecision(17);
    Feedback selector;
    for (int i = 1; i < argc; ++i)
        run(argv[i], selector);
    std::cout.flush();
} catch (const std::exception &e) {
    std::cerr << argv[1] << ": " << e.what() << '\n';
    return 1;
}
