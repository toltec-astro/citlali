#pragma once
#include <yaml-cpp/yaml.h>
#include <string>
#include <stdexcept>

// Application-boundary scope, not a scientific acceptance decision.
namespace citlali::cli::detail {
inline bool configured_point_request(const YAML::Node &n) {
  return n["development_reference"] &&
      n["development_reference"].as<std::string>() == "configurable-point-v1";
}
inline bool configured_point_scope(const YAML::Node &n, int obs, int sub, int scan) {
  return configured_point_request(n) && obs > 0 && sub == 0 && scan == 2 &&
      n["mode"] && n["mode"].as<std::string>() == "POINT" &&
      n["observation"] && n["observation"].as<int>() == obs &&
      n["subobservation"] && n["subobservation"].as<int>() == sub &&
      n["scan"] && n["scan"].as<int>() == scan;
}
inline bool configured_bracket_request(const YAML::Node &n) {
  return n["development_reference"] &&
      n["development_reference"].as<std::string>() == "configurable-science-bracket-m0-v1";
}
inline void require_bracket_cal_route(const YAML::Node &n, bool cal_handoff) {
  if (configured_bracket_request(n) && !cal_handoff)
    throw std::invalid_argument("bracket SCIENCE requires CAL handoff to the weighted celestial M0 route");
}
inline constexpr const char *bracket_schema = "citlali-science-bracket-m0-v1";
inline constexpr const char *bracket_migration = "replace-legacy-science-controls-bracket-m0-v1";
inline bool configured_science_request(const YAML::Node &n) {
  return configured_bracket_request(n) || (n["development_reference"] &&
      n["development_reference"].as<std::string>() == "configurable-science-compact-v1");
}
inline bool configured_science_scope(const YAML::Node &n, int obs, int sub, int scan) {
  const bool admitted = configured_bracket_request(n) ? (obs == 152390 || obs == 152392) : obs == 152389;
  return configured_science_request(n) && admitted && sub == 0 && scan == 2 &&
      n["mode"] && n["mode"].as<std::string>() == "SCIENCE" &&
      n["observation"] && n["observation"].as<int>() == obs &&
      n["subobservation"] && n["subobservation"].as<int>() == sub &&
      n["scan"] && n["scan"].as<int>() == scan;
}
inline bool configured_map_request(const YAML::Node &n) {
  return configured_point_request(n) || configured_science_request(n);
}
inline bool configured_map_scope(const YAML::Node &n, int obs, int sub, int scan) {
  return configured_point_scope(n,obs,sub,scan) || configured_science_scope(n,obs,sub,scan);
}

// Saved/replay execution publishes both assessments. For resident CAL the
// observation resolves the intermediate diagnostic once, before workers start.
enum class PostNotchAssessment { skip, assess, publish };

inline PostNotchAssessment resident_post_notch_assessment(bool science, const YAML::Node &products) {
  const auto diagnostic = products["post_notch_diagnostics"];
  if (!science) {
    if (diagnostic) throw std::invalid_argument("post_notch_diagnostics requires configured SCIENCE");
    return PostNotchAssessment::assess;
  }
  return diagnostic && diagnostic.as<bool>() ? PostNotchAssessment::publish : PostNotchAssessment::skip;
}
}
