// Test-only transport for the existing live POINT child. The C++ owner
// runs M0 through the terminal pass, without a Python callback per pass.
#include "map_reader.h"
#include "citlali/core/point/fruit_loop.h"
#include "citlali/core/utils/sha256.h"
#include <yaml-cpp/yaml.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace {
using namespace std::filesystem;
using citlali::utils::sha256_file;
const std::array<std::string, 3> names{"a1100", "a1400", "a2000"};
constexpr auto family = "OWNER-PTC:empirical-inverse-noise@2026-10-29-v1";

std::string stage(int n) {
    std::ostringstream s;
    s << "weighted-" << std::setfill('0') << std::setw(2) << n;
    return s.str();
}

YAML::Node load(const path &p) {
    return YAML::LoadFile(p.string());
}
YAML::Node bind_file(const path &p) {
    YAML::Node b;
    b["path"] = p.string();
    b["sha256"] = sha256_file(p);
    return b;
}

void save(const path &p, const std::string &s) {
    require(!exists(p), "existing control file");
    std::ofstream file;
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.open(p);
    file << s << "\n";
    file.close();
}

void write_candidate(const path &dest, const Selection &sel, const Map &m) {
    long n = 2 * sel.half + 1, axes[2] = {n, n};
    require(sel.ready() && size_t(n * n) == sel.brightness.size() &&
                sel.valid.size() == sel.brightness.size() &&
                sel.admitted.size() == sel.valid.size(),
            "invalid candidate");
    int status = 0;
    fitsfile *file = nullptr;
    fits_create_diskfile(&file, dest.c_str(), &status);
    check(status);
    std::unique_ptr<fitsfile, decltype(&close_file)> owned(file, close_file);
    auto key = [&](const char *k, const std::string &v) {
        fits_write_key_str(file, k, v.c_str(), nullptr, &status);
    };
    auto number = [&](const char *k, double v) {
        fits_write_key_dbl(file, k, v, 16, nullptr, &status);
    };
    for (int i = 0; i < 3; ++i) {
        fits_create_img(file, i ? BYTE_IMG : DOUBLE_IMG, 2, axes, &status);
        key("EXTNAME", i == 0 ? "CANDIDATE" : i == 1 ? "VALID" : "ADMITTED");
        key("ARRAY", sel.parent.band);
        key("ASTFRAME", "delta-source-AltAz");
        key("BUNIT", i ? "1" : "mJy/beam");
        key("CTYPE1", "AZOFFSET");
        key("CTYPE2", "ELOFFSET");
        key("CUNIT1", "arcsec");
        key("CUNIT2", "arcsec");
        number("CRPIX1", sel.half + 1);
        number("CRPIX2", sel.half + 1);
        number("CRVAL1", 0);
        number("CRVAL2", 0);
        number("CDELT1", m.step_x);
        number("CDELT2", m.step_y);
        number("NOMBFWHM", m.beam);
        if (!i)
            fits_write_img(file, TDOUBLE, 1, n * n, const_cast<double *>(sel.brightness.data()),
                           &status);
        else
            fits_write_img(file, TBYTE, 1, n * n,
                           const_cast<uint8_t *>((i == 1 ? sel.valid : sel.admitted).data()),
                           &status);
        fits_write_chksum(file, &status);
        check(status);
    }
    fits_close_file(owned.release(), &status);
    check(status);
}

YAML::Node publish(const path &dir, const Selection &sel, const Map &m,
                   const std::string &initial) {
    const auto &id = sel.parent;
    auto target = dir / ("feedback-" + id.band);
    require(create_directory(target), "feedback already exists");
    auto bundle = dir / "products" / id.band / "bundle.yaml";
    auto candidate = target / "candidate.fits";
    auto feedback = target / "feedback.json";
    YAML::Node handles;
    if (sel.ready()) {
        write_candidate(candidate, sel, m);
        handles["candidate"] = bind_file(candidate);
    }
    handles["bundle"] = bind_file(bundle);
    using namespace YAML;
    Emitter e;
    e << Flow << DoubleQuoted << BeginMap;
    auto field = [&](const char *k, const auto &v) { e << Key << k << Value << v; };
    field("schema", "configured-point-base-feedback-v1");
    field("producer", "local-native-loop-v1");
    field("status", sel.ready() ? "ready" : "unavailable");
    field("stop", sel.stop);
    field("map_sha256", id.map_sha256);
    field("initial_map_sha256", initial);
    field("input_bundle_sha256", handles["bundle"]["sha256"].Scalar());
    if (sel.ready())
        field("model_sha256", handles["candidate"]["sha256"].Scalar());
    field("observation", id.observation);
    field("array", id.band);
    field("cycle_index", id.cycle);
    field("frozen_health_identity", id.frozen_health);
    field("frame", "delta-source-AltAz");
    field("coordinate_units", "arcsec");
    field("signal_units", "mJy/nominal beam");
    field("replacement", true);
    field("threshold", 3);
    field("gain", 1);
    field("feedback_domain_radius_arcsec", 40);
    e << Key << "candidate_summary" << Value << BeginMap;
    field("boundary_contact", sel.boundary_contact);
    e << Key << "anchor_row_column" << Value << BeginSeq << sel.anchor_row << sel.anchor_column
      << EndSeq << EndMap;
    e << Key << "unsupported_neighbor_offsets_arcsec" << Value << BeginSeq;
    for (auto xy : sel.unsupported_neighbors_arcsec)
        e << BeginSeq << xy[0] << xy[1] << EndSeq;
    e << EndSeq << EndMap;
    require(e.good(), "candidate binding failed");
    save(feedback, e.c_str());
    handles["feedback"] = bind_file(feedback);
    return handles;
}

void send(const path &descriptor) {
    auto sha = sha256_file(descriptor);
    std::cout << sha << std::endl;
    std::string reply;
    require(std::getline(std::cin, reply) && reply == sha && sha256_file(descriptor) == sha,
            "native map pass did not acknowledge descriptor");
}

// The native reader accepts YAML scalars, but the saved request also has
// JSON consumers. Emit the booleans, cycle and all string bindings with
// their original wire types even after parsing the initial request as YAML.
std::string next_request(const YAML::Node &base, int cycle, const YAML::Node &models) {
    using namespace YAML;
    Emitter out;
    out << Flow << DoubleQuoted << BeginMap;
    for (auto k : {"schema", "effective_config", "networks", "stage", "health"})
        out << Key << k << Value << base[k];
    out << Key << "verbose" << Value << false << Key << "cycle_index" << Value << cycle << Key
        << "models" << Value << models << EndMap;
    require(out.good(), "pass request encoding failed");
    return out.c_str();
}

BandMap read_map(const path &dir, const YAML::Node &expected) {
    auto meta = load(dir / "bundle.yaml");
    require(YAML::Dump(meta) == YAML::Dump(expected) &&
                meta["schema"].Scalar() == "citlali-forward-map-bundle-v1" &&
                meta["outcome"].Scalar() == "success" &&
                meta["signal_unit"].Scalar() == "mJy/beam" &&
                meta["coefficient_family"].Scalar() == family,
            "cycle bundle differs");
    auto file = dir / "map.fits";
    FrameIdentity id{meta["observation"].Scalar(), meta["array"].Scalar(),
                     meta["frozen_health_identity"].Scalar(), sha256_file(file),
                     meta["cycle_index"].as<int>()};
    require(meta["files"]["map.fits"].Scalar() == id.map_sha256, "map identity differs");
    Reader reader(file.c_str());
    require(reader.label("ARRAY") == id.band &&
                reader.number("NOMBFWHM") == meta["nominal_beam_fwhm_arcsec"].as<double>(),
            "array or beam differs");
    auto grid = meta["WCS"];
    for (auto k : {"ASTFRAME", "CTYPE1", "CTYPE2", "CUNIT1", "CUNIT2"})
        require(grid[k].Scalar() == reader.label(k), "wrong frame");
    for (auto k : {"CRPIX1", "CRPIX2", "CDELT1", "CDELT2", "CRVAL1", "CRVAL2"})
        require(grid[k].as<double>() == reader.number(k), "wrong grid");
    auto m = reader.load();
    require(grid["rows"].as<int>() == m.rows && grid["columns"].as<int>() == m.cols &&
                sha256_file(file) == id.map_sha256,
            "wrong map shape or changed input");
    return {std::move(id), std::move(m)};
}
} // namespace

int main(int argc, char **argv) try {
    require(argc == 5, "usage: loop WORK OBSERVATION BUDGET WORKERS");
    path work = absolute(argv[1]);
    std::string obs = argv[2];
    int budget = std::stoi(argv[3]), workers = std::stoi(argv[4]);
    auto request = load(work / "weighted-00-request.json");
    auto cfg = request["effective_config"];
    const auto health = request["health"]["sha256"].Scalar();
    require(request["schema"].Scalar() == "citlali-configured-weighted-point-v1" &&
                request["stage"].Scalar() == "cycle" && !request["verbose"].as<bool>() &&
                request["health"]["transport"].Scalar() == "observation-memory" &&
                request["cycle_index"].as<int>() == 0 && request["models"].size() == 0 &&
                !request["weighting_control"] && !request["recovery"] &&
                sha256_file(cfg["path"].Scalar()) == cfg["sha256"].Scalar(),
            "wrong initial POINT request");
    auto settings = load(cfg["path"].Scalar())["successor"]["feedback"];
    require(budget == (settings["enabled"].as<bool>() ? settings["max_iters"].as<int>() : 0) &&
                workers > 0 && budget <= 99,
            "different pass budget");
    YAML::Node report;
    std::array<Map, 3> geometry;
    std::array<std::string, 3> initial;
    YAML::Node models;
    auto pass = [&](int cycle, const PointSources *sources) {
        auto name = stage(cycle);
        auto dir = work / name;
        require(create_directory(dir), "pass directory already exists");
        auto input = work / (name + "-request.json");
        if (cycle) {
            require(sources && models.size() == 3, "incomplete feedback");
            for (const auto &sel : *sources)
                require(
                    sel.ready() && sel.parent.cycle == cycle - 1 &&
                        sel.parent.map_sha256 ==
                            load(models[sel.parent.band]["feedback"]["path"].Scalar())["map_sha256"]
                                .Scalar(),
                    "different preceding map");
            save(input, next_request(request, cycle, models));
        }
        YAML::Node descriptor;
        descriptor["schema"] = "citlali-development-v1";
        descriptor["input"] = bind_file(input);
        descriptor["output"] = (dir / "products").string();
        descriptor["terminal"] = "map";
        descriptor["network_workers"] = workers;
        save(dir / "development.yaml", YAML::Dump(descriptor));
        auto begin = std::chrono::steady_clock::now();
        send(dir / "development.yaml");
        auto seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        auto product = dir / "products";
        auto receipt = load(product / "cycle.yaml");
        auto execution = load(product / "execution.yaml");
        require(receipt["schema"].Scalar() == "citlali-weighted-point-cycle-v1" &&
                    receipt["cycle_index"].as<int>() == cycle && receipt["arrays"].size() == 3 &&
                    receipt["request_sha256"].Scalar() == sha256_file(input) &&
                    receipt["frozen_health_identity"].Scalar() == "sha256:" + health &&
                    receipt["coefficient_family"].Scalar() == family &&
                    execution["health_generation_sha256"].Scalar() == health &&
                    execution["effective_workers"].as<int>() == workers &&
                    execution["cal_channel_transport"].Scalar() == "observation-memory",
                "different pass identity");
        PointMaps maps;
        for (size_t k = 0; k < 3; ++k) {
            maps[k] = read_map(product / names[k], receipt["arrays"][names[k]]);
            if (!cycle) {
                initial[k] = maps[k].id.map_sha256;
                const auto &m = maps[k].image;
                geometry[k].step_x = m.step_x;
                geometry[k].step_y = m.step_y;
                geometry[k].beam = m.beam;
            }
        }
        report["pass_seconds"].push_back(seconds);
        return maps;
    };
    auto observe = [&](int cycle, const PointSources &sources) {
        YAML::Node bindings;
        for (size_t k = 0; k < 3; ++k)
            bindings[names[k]] = publish(work / stage(cycle), sources[k], geometry[k], initial[k]);
        models.reset(bindings);
    };
    auto result = run_fruit(obs, "sha256:" + health, budget, pass, observe);
    report["last"] = result.last;
    report["reason"] = result.reason;
    save(work / "loop.yaml", YAML::Dump(report));
} catch (const std::exception &e) {
    std::cerr << "POINT native feedback: " << e.what() << "\n";
    return 1;
}
