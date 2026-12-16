// Test-only input adapter. Never opens the reference fits, table or eligibility decisions.
#include "map_reader.h"
#include "citlali/core/point/pointing_table.h"
#include "citlali/core/utils/sha256.h"
#include <yaml-cpp/yaml.h>
#include <filesystem>
#include <fstream>
namespace fs = std::filesystem;

namespace {
TableMetadata metadata(const fs::path &dir, const YAML::Node &recipe) {
    TableMetadata m;
    auto info = YAML::LoadFile((dir / "run-summary.json").string())["inputs"];
    m.observation = info["obsnum"].as<int>();
    m.source = info["source"].as<std::string>();
    m.date = info["date"].as<std::string>();
    m.mjd = info["mjd"].as<double>();
    int i = 0;
    for (auto k : {"AzUserOff", "AzPaddleOff", "ElUserOff", "ElPaddleOff"}) {
        auto val = info[std::string("Header.PointModel.") + k];
        if (val)
            m.user_paddle[i] = val.as<double>();
        ++i;
    }
    auto inputs = YAML::LoadFile((dir / "point.yaml").string())["inputs"];
    require(inputs.size() == 1, "expected one POINT observation");
    for (auto item : inputs[0]["data_items"])
        if (item["meta"]["interface"].as<std::string>() == "lmt") {
            require(m.telescope_path.empty(), "duplicate LMT");
            m.telescope_path = item["filepath"].as<std::string>();
        }
    m.telescope_sha256 =
        recipe[recipe["derived_sha256"] ? "derived_sha256" : "telescope_sha256"].as<std::string>();
    for (auto cal : inputs[0]["cal_items"])
        if (cal["type"].as<std::string>() == "astrometry") {
            for (auto axis : cal["pointing_offsets"]) {
                auto key = axis["axes_name"].as<std::string>();
                require(key == "az" || key == "alt", "unknown pointing axis");
                auto &v = key == "az" ? m.az : m.alt;
                require(v.empty(), "duplicate axis");
                v = axis["value_arcsec"].as<std::vector<double>>();
            }
        }
    return m;
}
void write(const fs::path &path, const std::string &data) {
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(path, std::ios::binary);
    out << data;
    out.close();
}
void publish(const fs::path &dir, const fs::path &root) {
    const auto recipe = YAML::LoadFile((dir / "recipe.json").string());
    int obs = recipe["observation"].as<int>();
    auto m = metadata(dir, recipe);
    std::vector<BandProduct> products;
    for (std::string band : {"a1100", "a1400", "a2000"}) {
        auto f = dir / ("point-product-" + band + ".json");
        if (!fs::exists(f))
            continue;
        auto record = YAML::LoadFile(f.string());
        auto name = "toltec_point_" + std::to_string(obs) + "_" + band + "_successor.fits";
        auto path = dir / name;
        auto hash = citlali::utils::sha256_file(path);
        require(record["array"].as<std::string>() == band &&
                    record["map"].as<std::string>() == name &&
                    record["observation"].as<int>() == obs &&
                    record["sha256"].as<std::string>() == hash,
                "map differs from its immutable product");
        Reader reader(path.c_str());
        require(reader.label("ARRAY") == band, "wrong array");
        auto fit = measure_final(reader.load());
        products.push_back({obs, record["native_cycle_index"].as<int>(), band, name, hash,
                            record["native_product_identity"].as<std::string>(), std::move(fit)});
    }
    auto result = pointing_table(obs, m, products);
    auto stage = root / ("." + std::to_string(obs)), dest = root / std::to_string(obs);
    require(!fs::exists(dest) && fs::create_directory(stage), "destination exists");
    if (!result.filename.empty())
        write(stage / result.filename, result.ecsv);
    write(stage / "point-table.json", result.decision_json);
    fs::rename(stage, dest);
}
} // namespace
int main(int argc, char **argv) try {
    require(argc >= 3, "usage: point_saved_table NEW_OUTPUT REVIEW [...]");
    require(fs::create_directory(argv[1]), "fresh output directory required");
    for (int i = 2; i < argc; ++i)
        publish(argv[i], argv[1]);
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
