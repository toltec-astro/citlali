#pragma once
#include <citlali/core/engine/calib.h>
#include <citlali/core/timestream/kids.h>
#include <kids/timestream/solver.h>
#include <set>

namespace engine {
struct KidsProjection {
  Eigen::MatrixXd data;
  Eigen::Matrix<bool, Eigen::Dynamic, Eigen::Dynamic> mask;
  timestream::KidsDiagnostics diagnostics;
};

inline YAML::Node readout_network(const Calib &calib, int nw) {
  if (!calib.kids_readout.IsMap())
    return {};
  for (const auto &network : calib.kids_readout["networks"])
    if (network["nw"].as<int>() == nw)
      return network;
  return {};
}

/// Reject stale APT bindings even when a different calibration reused local
/// labels.
inline void check_joint_calibration(const YAML::Node &saved,
                                    const kids::reduce::JointCalibration &cal) {
  auto vector_equal = [](const YAML::Node &a, const auto &b) {
    if (!a.IsSequence() || a.size() != static_cast<std::size_t>(b.size()))
      return false;
    for (Eigen::Index i = 0; i < b.size(); ++i)
      if (a[i].template as<double>() != b(i))
        return false;
    return true;
  };
  auto matrix_equal = [](const YAML::Node &a, const auto &b) {
    if (!a.IsSequence() || a.size() != static_cast<std::size_t>(b.rows()))
      return false;
    for (Eigen::Index i = 0; i < b.rows(); ++i) {
      if (a[i].size() != static_cast<std::size_t>(b.cols()))
        return false;
      for (Eigen::Index j = 0; j < b.cols(); ++j)
        if (a[i][j].template as<double>() != b(i, j))
          return false;
    }
    return true;
  };
  const auto &m = cal.model;
  if (saved["group_id"].as<std::string>() != cal.group_id ||
      saved["gain_family"].as<std::string>() != cal.gain_family ||
      saved["channels"].as<std::vector<kids::reduce::Index>>() !=
          cal.channels ||
      saved["resonator_ids"].as<std::vector<std::string>>() !=
          cal.resonator_ids ||
      saved["fit_flag"].as<std::uint32_t>() != cal.fit_flag ||
      saved["rank_rtol"].as<double>() != cal.rank_rtol ||
      (saved["condition_max"].IsNull()
           ? std::numeric_limits<double>::infinity()
           : saved["condition_max"].as<double>()) != cal.condition_max ||
      saved["noise_source"].as<std::string>() != cal.noise_source ||
      !vector_equal(saved["probes"], m.probes) ||
      !vector_equal(saved["fr"], m.fr) || !vector_equal(saved["r"], m.r) ||
      !vector_equal(saved["gain_re"], m.gain.real()) ||
      !vector_equal(saved["gain_im"], m.gain.imag()) ||
      !matrix_equal(saved["coupling_re"], m.coupling.real()) ||
      !matrix_equal(saved["coupling_im"], m.coupling.imag()) ||
      !matrix_equal(saved["iq_covariance"], m.iq_covariance))
    throw std::runtime_error(
        "APT joint calibration differs from the selected model");
}

/// Project to APT rows by explicit UID/component bindings, never proximity or
/// order.
inline KidsProjection project_kids(const kids::TimeStreamSolverResult &result,
                                   const kids::toltec::RawTimeStream &raw,
                                   const Calib &calib, int nw,
                                   const std::string &type, kids::reduce::SampleAcceptance acceptance=kids::reduce::SampleAcceptance::physical) {
  const auto [start, end] = calib.nw_limits.at(nw);
  const auto count = end - start, samples = result.data_out.rs.data.rows();
  KidsProjection out;
  out.data.resize(samples, count);
  out.mask.setZero(samples, count);
  out.diagnostics.allocate(samples, count);
  auto network = readout_network(calib, nw);
  out.diagnostics.metadata = YAML::Clone(network);
  const bool joint = network.IsMap();
  if (!joint && count != result.data_out.rs.data.cols())
    throw std::runtime_error(
        "APT channel count differs without an explicit readout binding");
  if (joint && type != "rs" && type != "xs")
    throw std::runtime_error(
        "Joint detector APT requires rs or xs; raw IQ is channel-indexed");
  std::map<std::int64_t, YAML::Node> rows;
  if (joint) {
    for (const auto &row : network["rows"])
      if (!rows.emplace(row["uid"].as<std::int64_t>(), row).second)
        throw std::runtime_error(
            "Duplicate detector UID in joint readout binding");
    if (rows.size() != static_cast<std::size_t>(count))
      throw std::runtime_error("Joint readout UID coverage differs from APT");
  }
  std::set<std::pair<std::string, std::string>> seen;
  for (Eigen::Index i = 0; i < count; ++i) {
    auto &flags = out.diagnostics.samples.at("kids_sample_flag");
    if (!joint) {
      if (type == "rs")
        out.data.col(i) = result.data_out.rs.data.col(i);
      else if (type == "xs")
        out.data.col(i) = result.data_out.xs.data.col(i);
      else if (type == "is")
        out.data.col(i) = raw.is().col(i);
      else if (type == "qs")
        out.data.col(i) = raw.qs().col(i);
      else
        throw std::runtime_error("Unknown KIDs timestream quantity");
      if (type == "rs" || type == "xs")
        flags.col(i) = result.flags.col(i).cast<double>();
    } else {
      auto row = rows.at(calib.detector_uids.at(start + i));
      const auto gid = row["group_id"].as<std::string>(),
                 rid = row["resonator_id"].as<std::string>();
      if (!seen.emplace(gid, rid).second)
        throw std::runtime_error(
            "Joint component assigned to multiple APT detectors");
      auto it = std::find_if(
          result.joint.begin(), result.joint.end(),
          [&](const auto &g) { return g.calibration.group_id == gid; });
      if (it == result.joint.end())
        throw std::runtime_error("APT component group absent from solver");
      const auto &g = *it;
      const auto &cal = g.calibration;
      YAML::Node expected;
      for (const auto &item : network["groups"])
        if (item["group_id"].as<std::string>() == gid)
          expected = YAML::Node(item);
      check_joint_calibration(expected, cal);
      auto res =
          std::find(cal.resonator_ids.begin(), cal.resonator_ids.end(), rid);
      auto channel = row["channel"].as<kids::reduce::Index>();
      auto probe = std::find(cal.channels.begin(), cal.channels.end(), channel);
      if (res == cal.resonator_ids.end() || probe == cal.channels.end())
        throw std::runtime_error(
            "APT resonator or coordinate probe absent from group");
      const auto j = res - cal.resonator_ids.begin(),
                 k = probe - cal.channels.begin();
      if (calib.apt.at("tone_freq")(start + i) != cal.model.probes(k))
        throw std::runtime_error(
            "APT coordinate frequency differs from selected probe");
      if (type == "rs")
        out.data.col(i) = g.r.col(j);
      else
        out.data.col(i) = g.x.col(k * cal.resonator_ids.size() + j);
      flags.col(i) = g.flags.cast<double>();
      out.diagnostics.samples.at("kids_rank").col(i) =
          g.sample_rank.cast<double>();
      out.diagnostics.samples.at("kids_condition").col(i) = g.sample_condition;
      out.diagnostics.samples.at("kids_residual_norm").col(i) = g.residual_norm;
      auto diag = out.diagnostics.metadata["recovery"][gid];
      diag["branch_selection"] = "sweep_continuity";
      diag["state_step_max"] = g.state_step_max;
      diag["rank"] = g.rank;
      diag["condition"] = g.condition;
      diag["fit_flag"] = cal.fit_flag;
      diag["calibration_flags"] = static_cast<int>(g.calibration_flags);
      diag["shared_calibration_uncertainty_included"] = false;
      diag["state_coordinates"] =
          "alternating dr/r_ref, dfr/(2*r_ref*fr_ref) in resonator order";
      diag["map_weighting"] = "per-detector weights; cross-detector covariance "
                              "is retained but not used by the map accumulator";
      for (Eigen::Index a = 0; a < g.covariance.rows(); ++a) {
        diag["noise_amplification"][a] = g.noise_amplification(a);
        for (Eigen::Index b = 0; b < g.covariance.cols(); ++b)
          diag["state_covariance"][a][b] = g.covariance(a, b);
      }
    }
    for (Eigen::Index s = 0; s < samples; ++s) {
      // Diagnostics remain intact; acceptance changes only finite policy violations.
      if (!std::isfinite(out.data(s, i)) &&
          !(static_cast<int>(flags(s, i)) & kids::reduce::sample_exclusion_mask(acceptance)))
        flags(s, i) = static_cast<int>(flags(s, i)) | 4;
      out.mask(s, i) = !std::isfinite(out.data(s,i)) || (static_cast<int>(flags(s, i)) & kids::reduce::sample_exclusion_mask(acceptance)) != 0 ||
                       calib.apt.at("flag")(start + i) != 0;
      if (out.mask(s, i))
        out.data(s, i) = 0.;
    }
  }
  return out;
}
} // namespace engine
