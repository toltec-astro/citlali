#pragma once
#include <Eigen/Core>
#include <map>
#include <netcdf>
#include <yaml-cpp/yaml.h>

namespace timestream {
/// Solver diagnostics in APT detector order; flags are independent of map
/// masks.
struct KidsDiagnostics {
  std::map<std::string, Eigen::MatrixXd> samples;
  YAML::Node metadata;

  void allocate(Eigen::Index rows, Eigen::Index cols) {
    for (const auto *name : {"kids_sample_flag", "kids_rank", "kids_condition",
                             "kids_residual_norm"})
      samples[name] = Eigen::MatrixXd::Zero(rows, cols);
  }
  /// Select the same samples as RTC trimming and decimation (no averaging).
  KidsDiagnostics select(Eigen::Index start, Eigen::Index size,
                         int stride) const {
    KidsDiagnostics out;
    out.metadata = metadata;
    for (const auto &[name, values] : samples) {
      auto &dest = out.samples[name];
      dest.resize((size + stride - 1) / stride, values.cols());
      for (Eigen::Index i = 0; i < dest.rows(); ++i)
        dest.row(i) = values.row(start + i * stride);
    }
    return out;
  }
  /// Append diagnostics beside signal/flags, retaining exact UID/model
  /// bindings.
  void append(netCDF::NcFile &file, std::size_t offset) const {
    if (samples.empty())
      return;
    auto readout = YAML::Clone(metadata);
    readout.remove("input_slices");
    file.putAtt("kids_readout", YAML::Dump(readout));
    for (const auto &[name, values] : samples) {
      auto var = file.getVar(name);
      if (var.isNull())
        var = file.addVar(name, netCDF::ncDouble,
                          {file.getDim("n_pts"), file.getDim("n_dets")});
      if (name == "kids_sample_flag") {
        var.putAtt("flag_masks", "1 2 4 8 16 32 256 2048");
        var.putAtt("flag_meanings",
                   "nonfinite_input singular_response nonfinite_output "
                   "invalid_model recovery_failed condition_high outside_domain unstable_response");
        var.putAtt("map_exclusion_mask", metadata["map_exclusion_mask"]
            ? std::to_string(metadata["map_exclusion_mask"].as<unsigned>()) : "65503");
        var.putAtt("sample_acceptance", metadata["sample_acceptance"]
            ? metadata["sample_acceptance"].as<std::string>() : "physical");
      }
      for (Eigen::Index i = 0; i < values.rows(); ++i) {
        Eigen::VectorXd row = values.row(i);
        var.putVar({offset + static_cast<std::size_t>(i), 0},
                   {1, static_cast<std::size_t>(values.cols())}, row.data());
      }
    }
  }
};
} // namespace timestream
