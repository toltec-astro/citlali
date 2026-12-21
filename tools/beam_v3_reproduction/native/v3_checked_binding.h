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

