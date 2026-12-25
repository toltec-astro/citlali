// One configured POINT observation. No interpreter or external coordinator.
#include "point_native.h"
#include "point_a1400_policy.h"
#include <algorithm>
#include <boost/json/src.hpp>
#include <chrono>
#include <citlali/core/point/pointing_table.h>
#include <citlali/core/utils/sha256.h>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <map>
#include <numbers>
#include <netcdf.h>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <vector>
#include <yaml-cpp/yaml.h>

namespace citlali::cli::native_point {
namespace {
namespace json = boost::json;
using fs::path;
using json::array;
using json::object;
using utils::sha256_file;
using Time = std::chrono::steady_clock;
constexpr std::array<const char *, 3> bands{"a1100", "a1400", "a2000"};

void need(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error("POINT: " + message);
}
void write_text(const path &file, const std::string &data) {
  need(!fs::exists(file), "existing product " + file.string());
  std::ofstream stream;
  stream.exceptions(std::ios::badbit | std::ios::failbit);
  stream.open(file, std::ios::binary);
  stream << data;
  stream.close();
}
void save(const path &file, const object &record) {
  write_text(file, json::serialize(record) + "\n");
}
object binding(const path &file) {
  need(file.is_absolute() && fs::is_regular_file(file),
       "expected a resolved input " + file.string());
  return {{"path", file.string()}, {"sha256", sha256_file(file)}};
}
double elapsed(Time::time_point start) {
  return std::chrono::duration<double>(Time::now() - start).count();
}
void nc_ok(int status, const std::string &what) {
  if (status != NC_NOERR)
    throw std::runtime_error(what + ": " + nc_strerror(status));
}
class File {
  int id{};
  int variable(const std::string &name) const {
    int var;
    nc_ok(nc_inq_varid(id, name.c_str(), &var), name);
    return var;
  }

public:
  explicit File(const path &file) {
    nc_ok(nc_open(file.c_str(), NC_NOWRITE, &id), file.string());
  }
  File(const File &) = delete;
  File &operator=(const File &) = delete;
  ~File() { nc_close(id); }
  std::vector<size_t> shape(const std::string &name) const {
    int var = variable(name), count = 0;
    nc_ok(nc_inq_varndims(id, var, &count), name);
    std::vector<int> dims(count);
    if (count)
      nc_ok(nc_inq_vardimid(id, var, dims.data()), name);
    std::vector<size_t> sizes(count);
    for (int i = 0; i < count; i++)
      nc_ok(nc_inq_dimlen(id, dims[i], &sizes[i]), name);
    return sizes;
  }
  double scalar(const std::string &name) const {
    for (auto d : shape(name))
      need(d == 1, "expected scalar " + name);
    double val;
    nc_ok(nc_get_var_double(id, variable(name), &val), name);
    need(std::isfinite(val) && std::abs(val) < 1e30, "invalid scalar " + name);
    return val;
  }
  int number(const std::string &name) const {
    auto x = scalar(name);
    need(x >= 0 && x <= 2147483647 && std::trunc(x) == x,
         "invalid integer " + name);
    return static_cast<int>(x);
  }
  std::string text(const std::string &name) const {
    size_t n = 1;
    for (auto d : shape(name)) {
      need(d > 0 && d <= 65536 / n, "invalid text size " + name);
      n *= d;
    }
    std::string value(n, '\0');
    nc_ok(nc_get_var_text(id, variable(name), value.data()), name);
    const std::string padding(" \0", 2);
    value.erase(value.find_last_not_of(padding) + 1);
    value.erase(0, value.find_first_not_of(padding));
    return value;
  }
  bool present(const std::string &name) const {
    int var;
    int status = nc_inq_varid(id, name.c_str(), &var);
    if (status == NC_ENOTVAR)
      return false;
    nc_ok(status, name);
    return true;
  }
  pipeline::PointAtmosphere atmosphere(bool force) const {
    const auto tau = scalar("Header.Radiometer.Tau");
    const std::string prefix = "Data.TelescopeBackend.";
    auto dims = shape(prefix + "TelTime");
    need(dims.size() == 1 && dims[0] > 0, "invalid telescope length");
    auto series = [&](const std::string &key) {
      need(shape(prefix + key) == dims, "wrong telescope series length");
      std::vector<double> v(dims[0]);
      nc_ok(nc_get_var_double(id, variable(prefix + key), v.data()), key);
      return v;
    };
    auto el = series("TelElAct"), cor = series("TelElCor");
    for (size_t i = 0; i < el.size(); ++i) {
      el[i] = (el[i] - cor[i]) * 180. / std::numbers::pi;
      need(std::isfinite(el[i]), "invalid corrected elevation");
    }
    const auto [lo, hi] = std::minmax_element(el.begin(), el.end());
    return pipeline::point_atmosphere_trial(tau, *lo, *hi, force);
  }
  std::vector<double> times() const {
    const std::string key = "Data.TelescopeBackend.TelTime";
    auto size = shape(key);
    need(size.size() == 1 && size[0] > 0, "no telescope time");
    std::vector<double> times(size[0]);
    nc_ok(nc_get_var_double(id, variable(key), times.data()), key);
    for (double t : times)
      need(std::isfinite(t) && t > 0 && t < 1e11, "invalid telescope time");
    return times;
  }
};

// Match the pairwise mean used for the archived UTC/MJD table metadata.
// This value is never used to assign a detector sample to a pointing.
double sum_time(const double *p, size_t n) {
  if (n < 8) {
    double v = 0;
    for (size_t i = 0; i < n; ++i)
      v += p[i];
    return v;
  }
  if (n > 128) {
    auto half = n / 2 / 8 * 8;
    return sum_time(p, half) + sum_time(p + half, n - half);
  }
  double a[8];
  std::copy_n(p, 8, a);
  size_t i = 8;
  for (; i + 8 <= n; i += 8)
    for (size_t j = 0; j < 8; j++)
      a[j] += p[i + j];
  double v = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
  for (; i < n; i++)
    v += p[i];
  return v;
}
void scope(const File &file, const std::string &prefix, int obs) {
  need(file.number(prefix + "ObsNum") == obs &&
           file.number(prefix + "SubObsNum") == 0 &&
           file.number(prefix + "ScanNum") == 2,
       "acquisition differs at " + prefix);
}
point::TableMetadata metadata(int obs, const path &tel,
                              const YAML::Node &calibration) {
  File file(tel);
  scope(file, "Header.Dcs.", obs);
  need(file.text("Header.Dcs.ObsGoal") == "Pointing" ||
           file.text("Header.Dcs.ObsPgm") == "Pointing",
       "expected a pointing");
  point::TableMetadata meta;
  meta.observation = obs;
  meta.telescope_path = tel.string();
  meta.telescope_sha256 = sha256_file(tel);
  meta.source = file.text("Header.Source.SourceName");
  auto times = file.times();
  double mean = sum_time(times.data(), times.size()) / times.size();
  meta.mjd = mean / 86400. + 40587.;
  auto micros = std::llround(mean * 1e6);
  std::time_t epoch = micros / 1000000;
  std::tm utc{};
  need(gmtime_r(&epoch, &utc) != nullptr, "invalid telescope UTC date");
  std::ostringstream date;
  date << std::put_time(&utc, "%Y-%m-%dT%H:%M:%S");
  if (micros % 1000000)
    date << "." << std::setfill('0') << std::setw(6) << micros % 1000000;
  meta.date = date.str() + "+00:00";
  size_t i = 0;
  for (auto suffix : {"AzUserOff", "AzPaddleOff", "ElUserOff", "ElPaddleOff"}) {
    std::string name = std::string("Header.PointModel.") + suffix;
    if (file.present(name))
      meta.user_paddle[i] = file.scalar(name);
    ++i;
  }
  bool astrometry = false;
  for (auto item : calibration)
    if (item["type"].Scalar() == "astrometry") {
      need(!astrometry, "duplicate astrometry");
      astrometry = true;
      for (auto axis : item["pointing_offsets"]) {
        if (!axis["axes_name"])
          continue;
        auto key = axis["axes_name"].Scalar();
        need(key == "az" || key == "alt", "unknown pointing axis");
        auto &values = key == "az" ? meta.az : meta.alt;
        need(values.empty(), "duplicate pointing axis");
        values = axis["value_arcsec"].as<std::vector<double>>();
      }
    }
  return meta;
}

struct Setup {
  pipeline::PointAtmosphere atmosphere = pipeline::PointAtmosphere::standard;
  std::string trial;
  std::string a1400_trial;
  std::string a1400_policy;
  int obs{}, budget{};
  unsigned workers{};
  path output, tel, manifest, reports;
  std::map<int, path> raw;
  point::TableMetadata meta;
};
Setup resolve(const YAML::Node &config) {
  Setup s;
  auto rt = config["runtime"], spec = config["successor"];
  need(rt["reduction_type"].Scalar() == "pointing" &&
           spec["schema"].Scalar() == "citlali-point-v2" &&
           spec["migration"].Scalar() == "replace-legacy-point-controls-v2",
       "expected configured POINT v2");
  s.output = rt["output_dir"].as<std::string>();
  s.workers = rt["n_threads"].as<unsigned>();
  need(s.workers > 0 && s.workers <= 12 && s.output.is_absolute() &&
           rt["use_subdir"].as<bool>(),
       "expected absolute output, subdirectories and 1–12 workers");
  auto products = spec["products"], rtc = spec["rtc"];
  need(!rt["verbose"].as<bool>() &&
           !products["retain_intermediates"].as<bool>() &&
           products["fits"].as<bool>() &&
           products["fit_diagnostics"].as<bool>(),
       "ordinary POINT requires FITS and fit diagnostics without verbose "
       "intermediates");
  need(rtc["profile"].Scalar() == "existing-array-lowpass-v1" &&
           rtc["window_support"].Scalar() == "per-band-33-percent-v1" &&
           rtc["disturbance_exclusion"].Scalar() ==
               "repeated-level-shifts-unassessable-remainder-v1",
       "unknown POINT RTC policy");
  need(spec["arrays"].as<std::vector<std::string>>() ==
               std::vector<std::string>(bands.begin(), bands.end()) &&
           spec["cleaning"]["method"].Scalar() ==
               "noise-weighted-observed-als-v1" &&
           spec["map"]["method"].Scalar() == "containing-pixel" &&
           spec["map"]["frame"].Scalar() == "delta-source-AltAz",
       "unsupported map contract");
  auto feedback = spec["feedback"];
  s.budget =
      feedback["enabled"].as<bool>() ? feedback["max_iters"].as<int>() : 0;
  need(s.budget >= 0 && s.budget <= 99, "invalid feedback budget");
  auto inputs = config["inputs"];
  need(inputs.IsSequence() && inputs.size() == 1,
       "expected one configured acquisition");
  auto acquisition = inputs[0];
  auto name = acquisition["meta"]["name"].as<std::string>();
  s.obs = std::stoi(name);
  need(s.obs > 0 && name == std::to_string(s.obs) + "_0_2",
       "invalid observation name");
  s.reports = config["kids"]["solver"]["fitreportdir"].as<std::string>();
  need(s.reports.is_absolute() && fs::is_directory(s.reports),
       "missing resolved KMP directory");
  for (auto item : acquisition["data_items"]) {
    auto id = item["meta"]["interface"].as<std::string>();
    path file = item["filepath"].as<std::string>();
    need(file.is_absolute() && fs::is_regular_file(file),
         "missing input " + file.string());
    if (id == "lmt") {
      need(s.tel.empty(), "duplicate telescope");
      s.tel = file;
      continue;
    }
    need(std::regex_match(id, std::regex("toltec([0-9]|1[0-2])")) &&
             s.raw.emplace(std::stoi(id.substr(6)), file).second,
         "unknown or duplicate stream " + id);
  }
  std::set<int> arrays;
  for (auto &[nw, file] : s.raw)
    arrays.insert(nw < 7 ? 0 : nw < 11 ? 1 : 2);
  need(!s.tel.empty() && arrays.size() == 3, "missing telescope or array");
  for (auto item : acquisition["cal_items"])
    if (item["type"].Scalar() == "array_prop_table") {
      need(s.manifest.empty(), "duplicate APT");
      s.manifest = item["filepath"].as<std::string>();
    }
  need(s.manifest.is_absolute() && fs::is_regular_file(s.manifest),
       "missing resolved matched APT");
  s.meta = metadata(s.obs, s.tel, acquisition["cal_items"]);
  need(!spec["point_a1400_policy"], "POINT a1400 policy is resolved internally");
  if (spec["point_a1400_trial"]) {
    s.a1400_trial = spec["point_a1400_trial"].as<std::string>();
    need(s.a1400_trial == "short-rank" || s.a1400_trial == "peer",
         "Select exactly one POINT a1400 trial");
  }
  s.a1400_policy = citlali::cli::detail::PointA1400Policy::standalone(s.a1400_trial);
  if (spec["point_atmosphere_trial"]) {
    s.trial = spec["point_atmosphere_trial"].as<std::string>();
    need(s.trial == "auto" || s.trial == "force-control", "unknown atmosphere trial");
    s.atmosphere = File(s.tel).atmosphere(s.trial == "force-control");
    if (s.atmosphere != pipeline::PointAtmosphere::standard)
      std::cerr << "POINT astrometry only. Extinction omitted for " << s.trial
                << ". Amplitudes are attenuated and ineligible for calibration.\n";
  }
  return s;
}

path tune_for(const File &file, int nw, const path &reports) {
  std::ostringstream pattern;
  pattern << "toltec" << nw << "_" << std::setfill('0');
  for (auto [suffix, width] :
       {std::pair{"ObsNum", 6}, {"SubObsNum", 3}, {"ScanNum", 4}})
    pattern << std::setw(width)
            << file.number(std::string("Header.Toltec.TargSweep") + suffix)
            << "_";
  path result;
  for (const auto &entry : fs::directory_iterator(reports)) {
    std::string name = entry.path().filename().string();
    if (name.starts_with(pattern.str()) && name.ends_with("_tune.txt")) {
      need(result.empty(), "ambiguous KMP for " + pattern.str());
      result = fs::canonical(entry.path());
    }
  }
  need(!result.empty(), "missing KMP for " + pattern.str());
  return result;
}
object prepare(const Setup &s, const path &profiles, const path &dir,
               const std::string &config) {
  need(fs::create_directory(dir), "existing inputs");
  const auto effective = dir / "effective-point.yaml";
  write_text(effective, config);
  const auto cfg = binding(effective), tel = binding(s.tel),
             apt = binding(s.manifest);
  need(sha256_file(s.tel) == s.meta.telescope_sha256, "telescope changed");
  const auto ast = dir / "ast-source-binding.json";
  save(ast, {{"schema", "citlali-ast-motion-source-binding-v1"},
             {"authority_policy_id", "wp7-ast-scan-motion-v2"},
             {"observation", s.obs},
             {"subobservation", 0},
             {"scan", 2},
             {"telescope", tel}});
  array timing, requests;
  std::map<int, object> raw;
  for (auto &[nw, file] : s.raw) {
    raw[nw] = binding(file);
    auto item = raw.at(nw);
    item["network"] = nw;
    timing.emplace_back(item);
  }
  const auto processing = dir / "processing-request.json";
  save(processing, {{"schema", "citlali-native-processing-request-v1"},
                    {"observation", s.obs},
                    {"subobservation", 0},
                    {"scan", 2},
                    {"realized", false},
                    {"method", "preserved-gap-grid-forced-10s-context32"},
                    {"effective_config_sha256", cfg.at("sha256")},
                    {"timing_inputs", timing},
                    {"manifest", apt},
                    {"telescope", tel}});
  const object decision{
      {"policy", "existing-authorities-with-unavailable-isolated-admission-v1"},
      {"timing_inputs", timing},
      {"processing_request", binding(processing)}};
  const object selection{
      {"intent", "retain-development-candidate"},
      {"authority", "owner-configurable-POINT-2026-10-28"},
      {"purpose", "configured local POINT forward execution"},
      {"positive_rationale", "explicit current acquisition; existing native "
                             "treatment; no feedback or spatial mask"}};
  constexpr const char *hashes[] = {
      "f8d5003f1b905e128ffc90a06737f2f73c00f946e4141b9086ab10aa8bbc730f",
      "bff74e3656d2cbd95888d1fa0ca621b81e56adb6e7e028fe0d5e1368f807d66b",
      "d1e9dbefaaaa8832b4876ac34f23a604270b3bf35bc5d79125c37cddd3a32cab"};
  for (auto &[nw, file] : s.raw) {
    File input(file);
    scope(input, "Header.Toltec.", s.obs);
    need(input.number("Header.Toltec.RoachIndex") == nw, "wrong network");
    auto shape = input.shape("Data.Toltec.Is");
    need(shape.size() == 2 && shape[0] && shape[1] &&
             shape == input.shape("Data.Toltec.Qs"),
         "bad I/Q shape");
    const int band = nw < 7 ? 0 : nw < 11 ? 1 : 2;
    auto profile = profiles / (std::string(bands[band]) + "-rtc.json");
    need(sha256_file(profile) == hashes[band],
         "unexpected RTC profile " + profile.string());
    const auto request = dir / ("network" + std::to_string(nw) + "-input.json");
    array detectors;
    for (size_t i = 0; i < shape[1]; i++)
      detectors.emplace_back(object{{"channel", i}, {"filter", "lowpass"}});
    save(request, {{"schema", "rtc-multidetector-experiment-v1"},
                   {"development_reference", "configurable-point-v1"},
                   {"mode", "POINT"},
                   {"observation", s.obs},
                   {"subobservation", 0},
                   {"scan", 2},
                   {"network", nw},
                   {"raw", raw.at(nw)},
                   {"tune", binding(tune_for(input, nw, s.reports))},
                   {"manifest", apt},
                   {"telescope", tel},
                   {"effective_config", cfg},
                   {"ast_acceptance", binding(ast)},
                   {"native_source", "exact-raw-kids-v1"},
                   {"terminal_request", "rtc-only"},
                   {"prepare_output_grid", true},
                   {"speed_support_comparison", "both"},
                   {"source_protection_authority",
                    "owner-configurable-POINT-no-spatial-mask-2026-10-28"},
                   {"reassessment_selection", selection},
                   {"decision_apply", decision},
                   {"filter_plan", binding(profile)},
                   {"detectors", std::move(detectors)},
                   {"window_support", "per-band-33-percent-v1"},
                   {"disturbance_exclusion",
                    "repeated-level-shifts-unassessable-remainder-v1"}});
    requests.emplace_back(object{{"network", nw}, {"input", binding(request)}});
  }
  save(dir / "observation.json",
       {{"schema", "citlali-observation-networks-v1"},
        {"development_reference", "configurable-point-v1"},
        {"mode", "POINT"},
        {"observation", s.obs},
        {"subobservation", 0},
        {"scan", 2},
        {"networks", requests}});
  return cfg;
}
YAML::Node load(const path &p) { return YAML::LoadFile(p.string()); }
std::string cycle_name(int i) {
  return std::string("weighted-") + (i < 10 ? "0" : "") + std::to_string(i);
}

point::LoopResult reduce(const Setup &s, const path &work, const object &cfg,
                         array &stages) {
  auto mark = Time::now();
  auto record = [&](const std::string &stage, double seconds) {
    stages.emplace_back(object{{"terminal", stage},
                               {"seconds", seconds},
                               {"return_code", 0},
                               {"unexpected_error_lines", array{}}});
  };
  auto sha = sha256_file(work / "inputs/observation.json");
  auto apply_maps = [&](const Apply &apply) {
    record("cal", elapsed(mark));
    const auto root = work / "upstream/products";
    const auto upstream = load(root / "observation-receipt.yaml");
    need(upstream["observation"].as<int>() == s.obs &&
             upstream["networks"].size() == s.raw.size(),
         "incomplete calibration");
    array networks;
    auto expected = s.raw.begin();
    for (auto row : upstream["networks"]) {
      int nw = expected++->first;
      need(row["point_extinction_omitted"].as<bool>(false) ==
               (s.atmosphere != pipeline::PointAtmosphere::standard),
           "inconsistent network atmosphere decision");
      auto handoff = row["point_handoff"];
      auto input =
          work / "inputs" / ("network" + std::to_string(nw) + "-input.json");
      auto product = root / ("network" + std::to_string(nw));
      need(row["network"].as<int>() == nw && row["exit_code"].as<int>() == 0 &&
               handoff["transport"].Scalar() == "observation-memory" &&
               handoff["root"].Scalar() == product.string() &&
               handoff["input"]["path"].Scalar() == input.string() &&
               handoff["input"]["sha256"].Scalar() == sha256_file(input),
           "network handoff differs");
      networks.emplace_back(
          object{{"root", product.string()},
                 {"input", binding(input)},
                 {"transport", "observation-memory"},
                 {"handoff_sha256", handoff["handoff_sha256"].Scalar()}});
    }
    object request{{"schema", "citlali-configured-weighted-point-v1"},
                   {"effective_config", cfg},
                   {"networks", networks},
                   {"verbose", false},
                   {"stage", "health"}};
    auto health = work / "health-request.json", dest = work / "health/products";
    save(health, request);
    need(fs::create_directory(work / "health"), "existing health stage");
    mark = Time::now();
    apply(0, health, dest, sha256_file(health));
    record("map", elapsed(mark));
    auto result = load(dest / "execution.yaml");
    need(result["detector_decisions_sha256"].Scalar() ==
             sha256_file(dest / "detector-decisions.yaml"),
         "health decision identity differs");
    request["stage"] = "cycle";
    request["health"] =
        object{{"transport", "observation-memory"},
               {"sha256", result["health_generation_sha256"].Scalar()}};
    request["cycle_index"] = 0;
    request["models"] = object{};
    save(work / "weighted-00-request.json", request);
    auto pass = [&](int index, const path &input, const path &out,
                    const std::string &digest) {
      auto begin = Time::now();
      apply(index, input, out, digest);
      record("map", elapsed(begin));
    };
    return drive(work, "obs:" + std::to_string(s.obs) + "_0_2", s.budget,
                 s.workers, pass);
  };
  return execute(work, s.workers, sha, apply_maps,
                 s.trial.empty() ? std::nullopt : std::optional{s.atmosphere});
}

json::value json_tree(const YAML::Node &v) {
  if (v.IsNull())
    return nullptr;
  if (v.IsSequence()) {
    array a;
    for (auto child : v)
      a.emplace_back(json_tree(child));
    return a;
  }
  if (v.IsMap()) {
    object obj;
    for (auto item : v)
      obj[item.first.Scalar()] = json_tree(item.second);
    return obj;
  }
  auto text = v.Scalar();
  if (v.Tag() == "?" && !text.empty() &&
      std::string("-0123456789tf").find(text.front()) != std::string::npos) {
    boost::system::error_code ec;
    auto parsed = json::parse(text, ec);
    // The fast JSON parser can round the final bit of a YAML double.
    // Preserve detector health values exactly in the publication summary.
    if (!ec && parsed.is_double()) {
      std::istringstream input(text);
      input.imbue(std::locale::classic());
      double value{};
      need((input >> value) && input.eof() && std::isfinite(value),
           "invalid numeric diagnostic");
      return json::value(value);
    }
    if (!ec && (parsed.is_bool() || parsed.is_number()))
      return parsed;
  }
  return json::value(text);
}
void summaries(const Setup &s, const path &work) {
  auto root = work.parent_path();
  auto source = load(work / "health/products/detector-decisions.yaml");
  need(source["schema"].Scalar() == "citlali-point-optical-decisions-v1" &&
           source["bootstrap_seed_policy"].Scalar() ==
               "point-optical-learning-input-seed-v1" &&
           std::regex_match(source["bootstrap_seed_identity"].Scalar(),
                            std::regex("sha256:[a-f0-9]{64}")),
       "invalid detector bootstrap identity");
  object health{{"schema", "citlali-point-detector-health-summary-v1"}}, totals;
  for (auto k : {"min_relative_response", "method", "bootstrap_seed_policy",
                 "bootstrap_seed_identity", "uncertainty_limitations"})
    health[k] = json_tree(source[k]);
  std::set<int> seen;
  std::set<std::string> detectors;
  array exceptions, networks;
  object counts, drop_counts;
  for (auto name : bands)
    counts[name] = object{{"retained", 0},
                          {"prior_unavailable", 0},
                          {"weak_response", 0},
                          {"sign_mismatch", 0},
                          {"unresolved", 0}};
  for (auto row : source["networks"]) {
    int nw = row["network"].as<int>();
    int index = row["array"].as<int>();
    need(s.raw.contains(nw) && seen.insert(nw).second &&
             index == (nw < 7    ? 0
                       : nw < 11 ? 1
                                 : 2),
         "health roster differs");
    auto name = bands[index];
    for (auto d : row["detectors"]) {
      need(!d["detector_id"].Scalar().empty() &&
               detectors.insert(d["detector_id"].Scalar()).second,
           "duplicate or empty detector identity");
      auto state = d["state"].Scalar();
      ++counts.at(name).as_object().at(state).as_int64();
      if (state == "prior_unavailable" || state == "retained")
        continue;
      auto item = json_tree(d).as_object();
      item["array"] = name;
      item["network"] = nw;
      exceptions.emplace_back(std::move(item));
    }
    auto drop_path = work / "upstream/products" /
                     ("network" + std::to_string(nw)) / "detector-drops.yaml";
    auto drops = load(drop_path);
    need(drops["network"].as<int>() == nw &&
             drops["observation"].as<int>() == s.obs &&
             drops["array"].as<int>() == index &&
             drops["schema"].Scalar() == "citlali-detector-drops-network-v1" &&
             drops["policy"].Scalar() ==
                 "repeated-level-shifts-unassessable-remainder-v1" &&
             drops["evaluation_state"].Scalar() == "complete",
         "unverified drop accounting");
    object report{{"network", nw},
                  {"source", binding(drop_path)},
                  {"array", name},
                  {"detectors", json_tree(drops["detectors"])},
                  {"evaluation_state", "complete"},
                  {"application_state", drops["application_state"].Scalar()}};
    for (auto key : {"schema", "policy", "observation", "initial_attempt",
                     "final_attempt", "jump_evidence_sha256"})
      report[key] = json_tree(drops[key]);
    if (!drop_counts.contains(name))
      drop_counts[name] = object{};
    auto &subtotal = drop_counts.at(name).as_object();
    for (auto key : {"input_detectors", "previously_unavailable",
                     "evaluated_detectors", "selected_for_exclusion",
                     "newly_dropped", "retained_after_decision"}) {
      int value = drops[key].as<int>();
      report[key] = value;
      need(value >= 0, "negative exclusion count");
      if (!subtotal.contains(key))
        subtotal[key] = 0;
      subtotal.at(key).as_int64() += value;
      if (!totals.contains(key))
        totals[key] = 0;
      totals.at(key).as_int64() += value;
    }
    networks.emplace_back(std::move(report));
  }
  need(seen.size() == s.raw.size(), "missing health networks");
  health["arrays"] = std::move(counts);
  health["exceptions"] = std::move(exceptions);
  save(root / "detector-health.json", health);
  save(root / "detector-drops.json",
       {{"schema", "citlali-detector-drops-observation-v1"},
        {"observation", s.obs},
        {"policy", "repeated-level-shifts-unassessable-remainder-v1"},
        {"evaluation_state", "complete"},
        {"networks", std::move(networks)},
        {"arrays", drop_counts},
        {"totals", totals},
        {"final_map_contributors", nullptr},
        {"final_map_contributors_status", "not_measured_by_RTC_diagnostic"}});
}

object fit_guard(const point::Measurement &fit) {
  object guard{{"method", "POINT-EXPECTED-masked-support-v1"},
               {"accepted", fit.accepted()},
               {"complete", fit.fitted.has_value()},
               {"fit_pixels", fit.fit_pixels},
               {"pointing_correction", nullptr},
               {"status", fit.accepted() ? "accepted"
                          : fit.status == point::FitStatus::failed
                              ? "failed"
                              : "unavailable"},
               {"cause", nullptr},
               {"accepted_parameters", nullptr},
               {"accepted_centroid_tangent_arcsec", nullptr},
               {"sigma_A", nullptr},
               {"SNR_A", nullptr},
               {"search_radius_arcsec", 30},
               {"expected_origin_tangent_arcsec", array{0, 0}}};
  if (!fit.accepted())
    guard["cause"] = fit.reason;
  if (fit.accepted()) {
    const auto &p = fit.fitted.value();
    guard["accepted_parameters"] = json::value_from(p);
    guard["accepted_centroid_tangent_arcsec"] = array{p[1], p[2]};
  }
  if (fit.snr)
    guard["SNR_A"] = *fit.snr;
  if (fit.sigma_amplitude)
    guard["sigma_A"] = *fit.sigma_amplitude;
  object diag{{"rank", fit.rank},
              {"evaluations", fit.evaluations},
              {"core", fit.core},
              {"quadrants", json::value_from(fit.quadrants)},
              {"nominal", json::value_from(fit.nominal)}};
  if (fit.seed)
    diag["initial"] = json::value_from(*fit.seed);
  if (fit.fitted)
    diag["parameters"] = json::value_from(*fit.fitted);
  guard["diagnostic"] = diag;
  guard["message"] =
      fit.accepted() ? "Expected POINT source accepted." : fit.reason;
  guard["support_check"] =
      object{{"supported_pixels", fit.fit_pixels},
             {"quadrant_pixels", json::value_from(fit.nominal)},
             {"quadrant_supported", json::value_from(fit.quadrants)},
             {"core_supported", fit.core}};
  guard["amplitude_sensitivity"] = object{{"rank", fit.rank}};
  return guard;
}

object publish(const Setup &s, const path &work,
               const point::LoopResult &result) {
  const auto obs = std::to_string(s.obs);
  auto stage = work.parent_path() / ("." + obs), raw = stage / "raw";
  need(fs::create_directory(stage) && fs::create_directory(raw),
       "existing staging directory");
  auto dir = work / cycle_name(result.last) / "products";
  std::vector<point::BandProduct> products;
  array facts;
  std::vector<object> reports;
  const array parameters{"amplitude", "cx",    "cy",      "sigma_x",
                         "sigma_y",   "angle", "constant"};
  const array units{"mJy/nominal beam", "arcsec", "arcsec",          "arcsec",
                    "arcsec",           "rad",    "mJy/nominal beam"};
  const array axes{"tangent_azimuth", "elevation"};
  for (auto &map : result.maps) {
    auto &id = map.id;
    const std::string &band = id.band;
    auto name = "toltec_point_" + obs + "_" + band + "_successor.fits";
    auto diagnostic = "point-fit-" + band + ".json";
    auto bundle = dir / band / "bundle.yaml";
    auto meta = load(bundle);
    auto identity = meta["product_identity"].as<std::string>();
    fs::copy_file(dir / band / "map.fits", raw / name);
    auto plan = sha256_file(dir / band / "plan.yaml");
    need(sha256_file(raw / name) == id.map_sha256 &&
             meta["files"]["plan.yaml"].Scalar() == plan &&
             meta["files"]["map.fits"].Scalar() == id.map_sha256 &&
             meta["frozen_health_identity"].Scalar() == id.frozen_health,
         "final map or plan changed");
    products.push_back({s.obs, result.last, band, name, id.map_sha256, identity,
                        point::measure_final(map.image)});
    auto guard = fit_guard(products.back().measurement);
    save(raw / diagnostic,
         {{"schema", "citlali-configured-point-fit-diagnostic-v1"},
          {"observation", s.obs},
          {"array", band},
          {"map", name},
          {"map_sha256", id.map_sha256},
          {"frame", "delta-source-AltAz"},
          {"centroid_axes", array{"azimuth_offset", "elevation_offset"}},
          {"parameter_names", parameters},
          {"parameter_units", units},
          {"sigma_A_units", "mJy/nominal beam"},
          {"calibration_eligible", false},
          {"uncertainty_scope",
           "conditional full frozen C0 reference-scale sigma_A"},
          {"pointing_correction", nullptr},
          {"guard", guard}});
    object product{{"map", name},
                   {"sha256", id.map_sha256},
                   {"native_bundle_sha256", sha256_file(bundle)},
                   {"native_product_identity", identity},
                   {"nominal_beam_fwhm_arcsec", map.image.beam},
                   {"coefficient_family", meta["coefficient_family"].Scalar()},
                   {"native_cycle_index", result.last},
                   {"frozen_health_identity", id.frozen_health},
                   {"native_plan_sha256", plan}};
    facts.emplace_back(object{{"array", band},
                              {"map_status", "published"},
                              {"source", product},
                              {"fit_status", guard.at("status")},
                              {"fit_diagnostic", diagnostic},
                              {"fit_guard", guard}});
    product["schema"] = "citlali-configured-point-product-v1";
    product["observation"] = s.obs;
    product["array"] = band;
    product["fit"] = diagnostic;
    product["fit_status"] = guard.at("status");
    product["frame"] = "delta-source-AltAz";
    product["axis_units"] = "arcsec";
    product["signal_units"] = "mJy/nominal beam";
    product["coefficient_interpretation"] =
        meta["normalization_interpretation"].Scalar();
    product["calibration_eligible"] = false;
    product["legacy_analysis_compatible"] = false;
    product["planes"] = array{"PRIMARY", "NUMERATOR",    "NORMALIZATION",
                              "HITS",    "NORM_SUPPORT", "SCI_SUPPORT"};
    product["plane_units"] =
        object{{"PRIMARY", "mJy/beam"},         {"NUMERATOR", "beam/mJy"},
               {"NORMALIZATION", "beam2/mJy2"}, {"HITS", "count"},
               {"NORM_SUPPORT", "1"},           {"SCI_SUPPORT", "1"}};
    product["normalization"] =
        "sum of empirical inverse-noise analysis coefficients in beam2/mJy2; "
        "not map precision or significance";
    reports.emplace_back(std::move(product));
  }
  const bool omitted = s.atmosphere != pipeline::PointAtmosphere::standard;
  auto table = point::pointing_table(s.obs, s.meta, products, omitted);
  if (!table.filename.empty())
    write_text(raw / table.filename, table.ecsv);
  write_text(raw / "point-table.json", table.decision_json);
  auto decision = json::parse(table.decision_json).as_object();
  const auto assessment = raw / "point-assessment.json";
  save(assessment,
       {{"schema", "citlali-configured-point-assessment-v1"},
        {"observation", s.obs},
        {"frame", "delta-source-AltAz"},
        {"measurement_axes", axes},
        {"measurement_units", "arcsec"},
        {"parameter_names", parameters},
        {"parameter_units", units},
        {"measurements_are_corrections", false},
        {"positional_uncertainty_status", "unavailable"},
        {"arrays", std::move(facts)},
        {"conditional_amplitude_uncertainty_scope",
         "full frozen C0 reference-scale sigma_A"},
        {"rule_evaluation", object{{"status", "not_evaluated"},
                                   {"cause", "rule implementation pending"},
                                   {"policy_identity", nullptr},
                                   {"selected_arrays", array{}},
                                   {"adopted_displacement_arcsec", nullptr}}},
        {"existing_table", decision},
        {"calibration_eligible", false}});
  for (size_t i = 0; i < reports.size(); ++i) {
    auto &r = reports[i];
    if (omitted) r["extinction_applied"] = false;
    r["assessment"] =
        object{{"file", "point-assessment.json"},
               {"schema", "citlali-configured-point-assessment-v1"},
               {"sha256", sha256_file(assessment)}};
    r["pointing_table_diagnostic"] = "point-table.json";
    r["pointing_table"] = decision.at("table");
    r["pointing_eligible"] = decision.at("pointing_eligible");
    save(raw / ("point-product-" + products[i].band + ".json"), r);
  }
  fs::rename(stage, work.parent_path() / obs);
  return decision;
}

// Only the selected successor policy crosses into the compatibility reader.
// Legacy JINC, masks and iteration controls are inactive for this route.
std::string effective_config(const YAML::Node &config, const Setup &s) {
  auto effective = YAML::Load(R"yaml(
runtime: {reduction_type: pointing, verbose: false, interp_over_gaps: true}
timestream:
  enabled: true
  type: xs
  polarimetry: {enabled: false}
  fruit_loops: {enabled: false}
  chunking: {chunk_mode: duration, value: 10, force_chunking: true}
  raw_time_chunk: {IIR_filter: {enabled: false}, filter: {enabled: true, n_terms: 32}}
  processed_time_chunk:
    clean:
      enabled: true
      grouping: [nw]
      mask_radius_arcsec: 0.0
      tau: 0.0
      standard_pca: {enabled: true, stddev_limit: 0.0}
mapmaking: {enabled: true, method: containing-pixel, pixel_axes: altaz, cunit: mJy/beam}
noise_maps: {enabled: false}
coadd: {enabled: false}
successor_effective:
  schema: citlali-point-v2-effective-semantics-v1
  optical_eligibility: observation-local preclean CAL decision, frozen before all cleaner passes; no APT mutation or response-gain rescaling
  cleaning_weight: 1 / source-protected empirical reference residual variance
  map_weight: 1 / max(reference residual variance, remaining cleaned residual variance)
  variance_units: (mJy/nominal-beam)^2
  coefficient_units: (mJy/nominal-beam)^-2
  normalization: sum of empirical analysis coefficients; not map precision or significance
  missing_estimate: unavailable; no unity coefficient or arbitrary high-weight cap
  feedback_owner: configured successor cycle; legacy timestream.fruit_loops disabled in upstream compatibility adapter
  feedback_budget: fixed number of fresh immutable-CAL feedback applications after the weighted forward map; not convergence
  source_selection: existing POINT-EXPECTED and BASE, conditional on initial-map selection covariance; not full adaptive or endpoint uncertainty
  limitations:
  - Empirical residual variance is not an independently calibrated detector or map covariance.
  - The response threshold is an owner-selected policy, not a calibrated observation-wide false-rejection rate.
  - Corrected-frame feedback and weighting require owner-run all-array validation; no production qualification is inferred.
)yaml");
  std::set<std::string> interfaces;
  for (auto row : config["interface_sync_offset"]) {
    need(row.IsMap() && row.size() == 1, "invalid timing offset");
    auto item = *row.begin();
    auto name = item.first.Scalar();
    need(interfaces.insert(name).second && item.second.as<double>() == 0.,
         "duplicate or nonzero interface offset");
  }
  for (auto &[nw, file] : s.raw)
    need(interfaces.contains("toltec" + std::to_string(nw)),
         "missing interface timing offset");
  auto spec = config["successor"];
  need(!spec["weight_comparison"].as<bool>(false) &&
           config["kids"]["fitter"]["modelspec"].Scalar() == "gainlintrend",
       "unsupported solver or weight control");
  for (auto key : {"inputs", "kids", "interface_sync_offset", "successor"})
    effective[key] = YAML::Clone(config[key]);
  effective["successor"]["point_a1400_policy"] = s.a1400_policy;
  effective["inputs"][0]["meta"]["name"].SetTag("tag:yaml.org,2002:str");
  effective["kids"]["solver"] =
      YAML::Load("{parallel_policy: seq, extra_output: false}");
  effective["kids"]["solver"]["fitreportdir"] = s.reports.string();
  effective["runtime"]["n_threads"] = s.workers;
  effective["runtime"]["output_dir"] = s.output.string();
  for (auto key : {"pixel_size_arcsec", "coverage_cut"})
    effective["mapmaking"][key] = spec["map"][key];
  for (auto name : bands) {
    int rank = spec["cleaning"]["ranks"][name].as<int>();
    need(rank > 0, "invalid network rank");
    effective["timestream"]["processed_time_chunk"]["clean"]["standard_pca"]
             ["n_eig_to_cut"][name]
                 .push_back(rank);
  }
  return YAML::Dump(effective) + "\n";
}

void configure(const Setup &s) {
  // Select the survey recipe once, before the first worker starts.
  // The existing native consumers read these settings during initialization.
  for (auto name :
       {"CITLALI_POINT_STABLE_SCREEN", "CITLALI_POINT_TRANSIENT_TRIAL",
        "CITLALI_POINT_BRIGHT_TRIAL", "CITLALI_POINT_BRIGHT_OBS",
        "CITLALI_POINT_REENTRY", "POINT_A2000_TRIAL", "POINT_CROSS_BAND_AUDIT",
        "POINT_WINDOW_AUDIT", "CITLALI_POINT_REPLY_FD"})
    need(!std::getenv(name), std::string("unexpected trial override ") + name);
  auto set = [](const char *name, const std::string &value) {
    need(::setenv(name, value.c_str(), 1) == 0,
         "cannot select native POINT recipe");
  };
  set("POINT_A2000_TRIAL", "combined");
  set("POINT_CROSS_BAND_AUDIT",
      citlali::cli::detail::PointA1400Policy::resolve(s.a1400_policy, true).peer_advisory ? "1" : "0");
  set("CITLALI_POINT_REENTRY", "paired-v1");
  std::string source = s.meta.source;
  std::transform(source.begin(), source.end(), source.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  if (source == "neptune" || source == "uranus") {
    set("CITLALI_POINT_BRIGHT_TRIAL", "optical");
    set("CITLALI_POINT_BRIGHT_OBS", std::to_string(s.obs));
  }
}
object metadata_record(const point::TableMetadata &m) {
  object meta{{"obsnum", m.observation},
              {"source", m.source},
              {"date", m.date},
              {"mjd", m.mjd}};
  int i = 0;
  for (auto suffix : {"AzUserOff", "AzPaddleOff", "ElUserOff", "ElPaddleOff"}) {
    const auto &field = m.user_paddle[i++];
    if (field)
      meta[std::string("Header.PointModel.") + suffix] = *field;
  }
  return {
      {"status", meta.size() == 8 ? "available" : "unavailable"},
      {"meta", meta},
      {"telescope",
       object{{"path", m.telescope_path}, {"sha256", m.telescope_sha256}}},
      {"applied_pointing_offsets", object{{"az", json::value_from(m.az)},
                                          {"alt", json::value_from(m.alt)}}}};
}
path reserve(const path &root) {
  fs::create_directories(root);
  for (int i = 0; i < 10000; i++) {
    std::ostringstream name;
    name << "redu" << std::setw(2) << std::setfill('0') << i;
    if (fs::create_directory(root / name.str()))
      return root / name.str();
  }
  throw std::runtime_error("POINT no available reduction directory");
}
} // namespace

int run(const fs::path &config, const fs::path &profiles) {
  auto source = fs::canonical(config);
  std::ifstream stream(source);
  std::string contents((std::istreambuf_iterator<char>(stream)), {});
  need(!contents.empty() && !stream.bad() &&
           utils::sha256(contents) == sha256_file(source),
       "unreadable input");
  auto documents = YAML::LoadAll(contents);
  need(documents.size() == 1, "expected one resolved configuration");
  auto s = resolve(documents.front());
  configure(s);
  auto dest = reserve(s.output), work = dest / ".point-work";
  need(fs::create_directory(work) && fs::create_directory(work / "upstream"),
       "cannot reserve workspace");
  std::cout << "Native POINT " << s.obs << " workers=" << s.workers
            << " output=" << dest << std::endl;
  auto cfg = prepare(s, fs::canonical(profiles), work / "inputs",
                     effective_config(documents.front(), s));
  array stages;
  auto result = reduce(s, work, cfg, stages);
  need(sha256_file(source) == utils::sha256(contents) &&
           sha256_file(s.tel) == s.meta.telescope_sha256,
       "original configuration or telescope changed");
  summaries(s, work);
  auto decision = publish(s, work, result);
  auto receipt = load(work / "upstream/products/observation-receipt.yaml");
  object record{
      {"schema", "citlali-native-point-run-v1"},
      {"status", "completed"},
      {"observation", s.obs},
      {"source_revision", receipt["source_revision"].Scalar()},
      {"received_config", binding(source)},
      {"inputs", object{{"pointing_metadata", metadata_record(s.meta)}}},
      {"recipe", "combined-paired-v1"},
      {"planet_protection",
       std::getenv("CITLALI_POINT_BRIGHT_TRIAL") != nullptr},
      {"stages", std::move(stages)},
      {"final_cycle", result.last},
      {"feedback", object{{"stopping_reason", result.reason},
                          {"requested_feedback_applications", s.budget},
                          {"applied_feedback_applications", result.last},
                          {"convergence_claim", false}}},
      {"detector_health", binding(dest / "detector-health.json")},
      {"detector_drops", binding(dest / "detector-drops.json")},
      {"pointing_table", decision}};
  record["point_a1400_policy"] = s.a1400_policy;
  if (!s.a1400_trial.empty())
    record["point_a1400_trial"] = s.a1400_trial;
  if (!s.trial.empty()) {
    record["point_atmosphere_trial"] = s.trial;
    record["extinction_applied"] = s.atmosphere == pipeline::PointAtmosphere::standard;
  }
  save(dest / "RUN.json.tmp", record);
  fs::rename(dest / "RUN.json.tmp", dest / "RUN.json");
  std::cout << "Native POINT complete M" << result.last
            << " table=" << decision.at("status") << std::endl;
  return 0;
}
} // namespace citlali::cli::native_point
