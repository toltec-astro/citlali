#include <citlali/core/engine/kidsproc.h>
#include <cmath>
#include <cstdlib>
#include <gtest/gtest.h>
#include <netcdf.h>
#include <spdlog/sinks/stdout_color_sinks.h>

TEST(KidsModelStubs, StandaloneAndCitlaliUseIdenticalCalibration) {
  const char *manifest = std::getenv("TOLTECA_KIDS_MODEL_MANIFEST");
  if (!manifest)
    GTEST_SKIP()
        << "Set TOLTECA_KIDS_MODEL_MANIFEST to real three-model evidence";
  if (!spdlog::get("citlali_logger"))
    spdlog::stdout_color_mt("citlali_logger");
  for (const auto &entry : YAML::LoadFile(manifest)["cases"]) {
    SCOPED_TRACE(entry["family"].as<std::string>());
    YAML::Node config;
    config["meta"]["interface"] = "toltec0";
    config["filepath"] = entry["source"];
    config["stubs"][0]["filepath"] = entry["stub"];
    config["stubs"][0]["mode"] = "override";
    const auto item = RawObs::DataItem::from_config(
        tula::config::YamlConfig::from_str(YAML::Dump(config)));
    auto processor =
        KidsDataProc::from_config(tula::config::YamlConfig::from_str(
            "solver:\n  parallel_policy: seq\n  extra_output: false\n"));
    const int count = entry["samples"].as<int>();
    auto result = processor.reduce_data_item(item, {0, count, 1});
    int file;
    ASSERT_EQ(nc_open(entry["standalone"].as<std::string>().c_str(), NC_NOWRITE,
                      &file),
              NC_NOERR);
    for (const auto &name : {"r", "x"}) {
      int variable;
      ASSERT_EQ(nc_inq_varid(file, name, &variable), NC_NOERR);
      const auto &actual = std::string(name) == "r" ? result.data_out.rs.data
                                                    : result.data_out.xs.data;
      std::vector<double> expected(actual.size());
      ASSERT_EQ(nc_get_var_double(file, variable, expected.data()), NC_NOERR);
      for (Eigen::Index s = 0; s < actual.rows(); ++s)
        for (Eigen::Index c = 0; c < actual.cols(); ++c) {
          const auto value = expected[s * actual.cols() + c];
          if (std::isnan(value))
            EXPECT_TRUE(std::isnan(actual(s, c)));
          else
            EXPECT_EQ(value, actual(s, c));
        }
    }
    int variable;
    ASSERT_EQ(nc_inq_varid(file, "flags", &variable), NC_NOERR);
    std::vector<unsigned short> flags(result.flags.size());
    ASSERT_EQ(nc_get_var_ushort(file, variable, flags.data()), NC_NOERR);
    for (Eigen::Index s = 0; s < result.flags.rows(); ++s)
      for (Eigen::Index c = 0; c < result.flags.cols(); ++c)
        EXPECT_EQ(flags[s * result.flags.cols() + c], result.flags(s, c));
    ASSERT_EQ(nc_inq_varid(file, "fit_flag", &variable), NC_NOERR);
    std::vector<unsigned int> source_flags(result.calibration.fit_flags.size());
    ASSERT_EQ(nc_get_var_uint(file, variable, source_flags.data()), NC_NOERR);
    EXPECT_EQ(source_flags, result.calibration.fit_flags);
    ASSERT_EQ(nc_inq_varid(file, "calibration_flags", &variable), NC_NOERR);
    std::vector<unsigned char> calibration_flags(
        result.calibration_flags.size());
    ASSERT_EQ(nc_get_var_uchar(file, variable, calibration_flags.data()),
              NC_NOERR);
    for (Eigen::Index c = 0; c < result.calibration_flags.size(); ++c)
      EXPECT_EQ(calibration_flags[c], result.calibration_flags(c));
    if (entry["joint"] && entry["joint"].as<bool>()) {
      ASSERT_EQ(result.joint.size(), 1);
      const auto &joint = result.joint.front();
      EXPECT_EQ(joint.calibration.group_id, "197");
      EXPECT_EQ(joint.calibration.channels,
                (std::vector<kids::reduce::Index>{494, 495}));
      EXPECT_EQ(joint.calibration.resonator_ids,
                (std::vector<std::string>{"221", "222"}));
      auto compare = [&](const char *name, const auto &actual) {
        int id;
        ASSERT_EQ(nc_inq_varid(file, name, &id), NC_NOERR);
        std::vector<double> expected(actual.size());
        ASSERT_EQ(nc_get_var_double(file, id, expected.data()), NC_NOERR);
        for (Eigen::Index row = 0; row < actual.rows(); ++row)
          for (Eigen::Index col = 0; col < actual.cols(); ++col) {
            auto value = expected[row * actual.cols() + col];
            if (std::isnan(value))
              EXPECT_TRUE(std::isnan(actual(row, col)));
            else
              EXPECT_EQ(value, actual(row, col));
          }
      };
      compare("joint_r", joint.r);
      compare("joint_fr", joint.fr);
      compare("joint_x", joint.x);
      compare("joint_flags", joint.flags);
      compare("joint_residual_norm", joint.residual_norm);
      compare("joint_sample_rank", joint.sample_rank);
      compare("joint_sample_condition", joint.sample_condition);
      auto scalar = [&](const char *name) {
        int id;
        if (nc_inq_varid(file, name, &id) != NC_NOERR)
          throw std::runtime_error(name);
        double value;
        if (nc_get_var_double(file, id, &value) != NC_NOERR)
          throw std::runtime_error(name);
        return value;
      };
      EXPECT_EQ(scalar("joint_rank"), joint.rank);
      EXPECT_EQ(scalar("joint_condition"), joint.condition);
      EXPECT_EQ(scalar("joint_fit_flag"), joint.calibration.fit_flag);
      EXPECT_EQ(scalar("joint_calibration_flags"), joint.calibration_flags);
      std::size_t size;
      ASSERT_EQ(nc_inq_attlen(file, NC_GLOBAL, "joint_groups", &size),
                NC_NOERR);
      std::string metadata(size, '\0');
      ASSERT_EQ(
          nc_get_att_text(file, NC_GLOBAL, "joint_groups", metadata.data()),
          NC_NOERR);
      auto saved = YAML::Load(metadata)[0];
      for (Eigen::Index r = 0; r < joint.covariance.rows(); ++r) {
        double amplification = saved["noise_amplification"][r].as<double>();
        if (std::isnan(amplification))
          EXPECT_TRUE(std::isnan(joint.noise_amplification(r)));
        else
          EXPECT_EQ(amplification, joint.noise_amplification(r));
        for (Eigen::Index c = 0; c < joint.covariance.cols(); ++c) {
          double value = saved["state_covariance"][r][c].as<double>();
          if (std::isnan(value))
            EXPECT_TRUE(std::isnan(joint.covariance(r, c)));
          else
            EXPECT_EQ(value, joint.covariance(r, c));
        }
      }
      if (entry["citlali_output"]) {
        result.save(entry["citlali_output"].as<std::string>());
        int exported;
        ASSERT_EQ(nc_open(entry["citlali_output"].as<std::string>().c_str(),
                          NC_NOWRITE, &exported),
                  NC_NOERR);
        std::size_t n;
        ASSERT_EQ(nc_inq_attlen(exported, NC_GLOBAL, "joint_groups", &n),
                  NC_NOERR);
        std::string other(n, '\0');
        ASSERT_EQ(
            nc_get_att_text(exported, NC_GLOBAL, "joint_groups", other.data()),
            NC_NOERR);
        EXPECT_EQ(other, metadata);
        int original = file;
        file = exported;
        compare("joint_r", joint.r);
        compare("joint_fr", joint.fr);
        compare("joint_x", joint.x);
        compare("joint_flags", joint.flags);
        compare("joint_sample_condition", joint.sample_condition);
        EXPECT_EQ(nc_close(exported), NC_NOERR);
        file = original;
      }
    }
    EXPECT_EQ(nc_close(file), NC_NOERR);
  }
}

namespace {
void expect_same_report(const YAML::Node &actual, const YAML::Node &expected) {
  ASSERT_EQ(actual.Type(),expected.Type());
  if (expected.IsMap()) {
    ASSERT_EQ(actual.size(),expected.size());
    for (const auto &item:expected) {
      const auto key=item.first.as<std::string>();
      SCOPED_TRACE(key); expect_same_report(actual[key],item.second);
    }
  } else if (expected.IsSequence()) {
    ASSERT_EQ(actual.size(),expected.size());
    for (std::size_t k=0;k<expected.size();++k) expect_same_report(actual[k],expected[k]);
  } else if (expected.IsScalar()) {
    double a,b;
    if (YAML::convert<double>::decode(actual,a) && YAML::convert<double>::decode(expected,b)) EXPECT_EQ(a,b);
    else EXPECT_EQ(actual.as<std::string>(),expected.as<std::string>());
  }
}
}

TEST(KidsModelStubs, CommonNonlinearReportUsesNativeSolvingWithoutLoss) {
  const char *manifest = std::getenv("TOLTECA_COMMON_MODEL_MANIFEST");
  if (!manifest) GTEST_SKIP() << "Set TOLTECA_COMMON_MODEL_MANIFEST to nonlinear report evidence";
  if (!spdlog::get("citlali_logger")) spdlog::stdout_color_mt("citlali_logger");
  for (const auto &entry:YAML::LoadFile(manifest)["cases"]) {
    YAML::Node config;
    config["meta"]["interface"]="toltec0";
    config["filepath"]=entry["source"];
    config["stubs"][0]["filepath"]=entry["stub"];
    config["stubs"][0]["mode"]="override";
    auto item=RawObs::DataItem::from_config(tula::config::YamlConfig::from_str(YAML::Dump(config)));
    auto processor=KidsDataProc::from_config(tula::config::YamlConfig::from_str("solver:\n  parallel_policy: seq\n"));
    auto count=entry["samples"].as<int>();
    auto actual=processor.reduce_data_item(item,{0,count,1});
    ASSERT_EQ(actual.joint.size(),1);
    const auto &group=actual.joint.front();
    EXPECT_EQ(group.state_step_max,.25);
    EXPECT_EQ(actual.data_out.meta.get_str("joint_branch_selection"),"sweep_continuity");
    // A stricter declared motion limit must reach the production native solver.
    auto restricted=KidsDataProc::from_config(tula::config::YamlConfig::from_str(
        "solver:\n  parallel_policy: seq\n  joint_state_step_max: 0.1\n"));
    auto rejected=restricted.reduce_data_item(item,{0,1,1});
    EXPECT_EQ(rejected.joint.front().flags(0),kids::reduce::outside_domain);
    EXPECT_TRUE(rejected.joint.front().r.array().isNaN().all());
    expect_same_report(YAML::Load(group.calibration.report_model),entry["model_report"]);
    EXPECT_TRUE((group.calibration.model.b.array()>0).any());
    auto raw=kids::toltec::read_raw_timestream_slice(entry["source"].as<std::string>(),{0,count,1});
    auto expected=processor.solver()(raw,kids::TimeStreamSolver::Config{
       {"model_params_nc",entry["source"].as<std::string>()},
       {"stubs",item.stubs_yaml()}});
    ASSERT_EQ(expected.joint.size(),1);
    auto builtin_raw=kids::toltec::read_raw_timestream_slice(entry["builtin"].as<std::string>(),{0,count,1});
    const auto builtin=processor.solver()(builtin_raw);
    ASSERT_EQ(builtin.joint.size(),1);
    expect_same_report(YAML::Load(builtin.joint[0].calibration.report_model),entry["model_report"]);
    for (Eigen::Index s=0;s<group.r.rows();++s) {
      EXPECT_EQ(group.flags(s),builtin.joint[0].flags(s));
      EXPECT_EQ(group.flags(s),expected.joint[0].flags(s));
      // The measured application may reject a calibration. Preserve failure,
      // with no independent-row or zero-nonlinearity substitution.
      const auto py_flag=entry["flags"][s].as<int>();
      EXPECT_EQ(group.flags(s),py_flag);
      for (Eigen::Index j=0;j<group.r.cols();++j) {
        if (std::isnan(expected.joint[0].r(s,j))) EXPECT_TRUE(std::isnan(group.r(s,j)));
        else EXPECT_EQ(group.r(s,j),expected.joint[0].r(s,j));
        if (py_flag==0) {
          EXPECT_NEAR(group.fr(s,j),entry["fr"][s][j].as<double>(),.02);
          EXPECT_NEAR(group.r(s,j),entry["r"][s][j].as<double>(),1e-10);
        } else EXPECT_TRUE(std::isnan(group.r(s,j)));
      }
    }
  }
}
