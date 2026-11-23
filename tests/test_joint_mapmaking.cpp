#include <citlali/core/engine/kidsproc.h>
#include <citlali/core/engine/telescope.h>
#include <citlali/core/mapmaking/naive_mm.h>
#include <citlali/core/timestream/rtc/rtcproc.h>
#include <cstdlib>
#include <random>
#include <gtest/gtest.h>
#include <spdlog/sinks/stdout_color_sinks.h>

TEST(JointMapmaking, RealPairIdentityMasksAndDiagnostics) {
  const char *path = std::getenv("TOLTECA_JOINT_MAP_MANIFEST");
  if (!path)
    GTEST_SKIP()
        << "Set TOLTECA_JOINT_MAP_MANIFEST to the real pair APT evidence";
  if (!spdlog::get("citlali_logger"))
    spdlog::stdout_color_mt("citlali_logger");
  const auto manifest = YAML::LoadFile(path);
  for (const auto &entry : manifest["cases"]) {
    SCOPED_TRACE(entry["family"].as<std::string>());
    YAML::Node config;
    config["meta"]["interface"] = "toltec0";
    config["filepath"] = entry["source"];
    config["stubs"][0]["filepath"] = entry["stub"];
    config["stubs"][0]["mode"] = "override";
    auto item = RawObs::DataItem::from_config(
        tula::config::YamlConfig::from_str(YAML::Dump(config)));
    auto processor =
        KidsDataProc::from_config(tula::config::YamlConfig::from_str(
            "solver:\n  parallel_policy: seq\n  extra_output: false\n"));
    const int n = entry["samples"].as<int>();
    std::vector<std::string> files{entry["source"].as<std::string>()},
        interfaces{"toltec0"};
    engine::Calib calib{};
    calib.get_apt(entry["apt"].as<std::string>(), files, interfaces);
    ASSERT_EQ(calib.n_dets, 2);
    ASSERT_EQ(calib.detector_uids, (std::vector<std::int64_t>{1, 0}));
    auto solved = processor.reduce_data_item(item, {0, n, 1});
    ASSERT_EQ(solved.joint.size(), 1);
    auto raw = processor.load_data_item(item, {0, n, 1});
    std::vector<kids::toltec::RawTimeStream> loaded{raw};
    const auto &joint = solved.joint.front();
    for (auto type : {"xs", "rs"}) {
      SCOPED_TRACE(type);
      timestream::TCData<timestream::TCDataKind::RTC, Eigen::MatrixXd> rtc;
      rtc.scans.data = processor.populate_rtc(loaded, n, 2, type, calib, rtc);
      for (int d = 0; d < 2; ++d)
        for (int s = 0; s < n; ++s) {
          const int res = 1 - d;
          double expected = std::string(type) == "rs"
                                ? joint.r(s, res)
                                : joint.x(s, res * 2 + res);
          bool invalid = (joint.flags(s) & 31) != 0;
          EXPECT_EQ(rtc.flags.data(s, d), invalid);
          EXPECT_EQ(rtc.scans.data(s, d), invalid ? 0. : expected);
          EXPECT_EQ(rtc.kids.samples.at("kids_sample_flag")(s, d),
                    joint.flags(s));
          EXPECT_EQ(rtc.kids.samples.at("kids_rank")(s, d),
                    joint.sample_rank(s));
          EXPECT_EQ(rtc.kids.samples.at("kids_condition")(s, d),
                    joint.sample_condition(s));
        }
      // Exercise the production RTC trim/decimation and map accumulator.
      rtc.scan_indices.data.resize(4);
      rtc.scan_indices.data << 0, n - 1, 0, n - 1;
      rtc.index.data = 0;
      rtc.tel_data.data["TelElAct"] = Eigen::VectorXd::Constant(n, 0.9);
      rtc.tel_data.data["alt_phys"] = Eigen::VectorXd::Zero(n);
      rtc.tel_data.data["az_phys"] = Eigen::VectorXd::Zero(n);
      rtc.pointing_offsets_arcsec.data["alt"] = Eigen::VectorXd::Zero(n);
      rtc.pointing_offsets_arcsec.data["az"] = Eigen::VectorXd::Zero(n);
      timestream::RTCProc rtcproc{};
      rtcproc.filter.n_terms = 0;
      rtcproc.run_downsample = true;
      rtcproc.downsampler.factor = 2;
      timestream::TCData<timestream::TCDataKind::PTC, Eigen::MatrixXd> ptc;
      engine::Telescope telescope{};
      auto indices = rtcproc.run(rtc, ptc, calib, telescope, 1., "detector");
      ASSERT_EQ(ptc.scans.data.rows(), n / 2);
      for (int d = 0; d < 2; ++d)
        for (int s = 0; s < n / 2; ++s) {
          EXPECT_EQ(ptc.kids.samples.at("kids_sample_flag")(s, d),
                    joint.flags(2 * s));
          EXPECT_EQ(ptc.kids.samples.at("kids_condition")(s, d),
                    joint.sample_condition(2 * s));
        }
      ptc.weights.data = Eigen::VectorXd::Ones(2);
      mapmaking::MapBuffer map{}, coadd{};
      map.n_rows = 3;
      map.n_cols = 3;
      map.pixel_size_rad = 1.;
      map.map_grouping = "detector";
      for (int i = 0; i < 2; ++i) {
        map.signal.push_back(Eigen::MatrixXd::Zero(3, 3));
        map.weight.push_back(Eigen::MatrixXd::Zero(3, 3));
        map.coverage.push_back(Eigen::MatrixXd::Zero(3, 3));
      }
      mapmaking::NaiveMapmaker maker{};
      maker.run_polarization = false;
      std::string axes = "altaz";
      maker.populate_maps_naive(ptc, map, coadd, indices, axes, calib.apt, 1.,
                                true, false);
      for (int d = 0; d < 2; ++d) {
        const auto valid = (ptc.flags.data.col(d).array() == false).count();
        EXPECT_EQ(map.weight[d].sum(), valid);
        EXPECT_EQ(map.coverage[d].sum(), valid);
        EXPECT_NEAR(map.signal[d].sum(), ptc.scans.data.col(d).sum(), 1e-13);
      }
      auto output =
          std::filesystem::path(path).parent_path() /
          (entry["family"].as<std::string>() + "-" + type + "-map-check.nc");
      netCDF::NcFile file(output.string(), netCDF::NcFile::replace,
                          netCDF::NcFile::nc4);
      auto ns = file.addDim("n_pts");
      auto nd = file.addDim("n_dets", 2);
      ptc.kids.append(file, 0);
      auto uidvar = file.addVar("uid", netCDF::ncInt64, nd);
      std::vector<long long> ids(calib.detector_uids.begin(),
                                 calib.detector_uids.end());
      uidvar.putVar(ids.data());
      auto signal = file.addVar("signal", netCDF::ncDouble, {ns, nd});
      auto flags = file.addVar("flags", netCDF::ncInt, {ns, nd});
      for (int s = 0; s < n / 2; ++s) {
        Eigen::VectorXd v = ptc.scans.data.row(s);
        Eigen::VectorXi f = ptc.flags.data.row(s).cast<int>();
        signal.putVar({static_cast<std::size_t>(s), 0}, {1, 2}, v.data());
        flags.putVar({static_cast<std::size_t>(s), 0}, {1, 2}, f.data());
      }
      auto dim = file.addDim("pixel", 9);
      for (auto name : {"signal_map", "weight_map", "coverage_map"}) {
        auto var = file.addVar(name, netCDF::ncDouble, {nd, dim});
        auto &maps = std::string(name) == "signal_map"   ? map.signal
                     : std::string(name) == "weight_map" ? map.weight
                                                         : map.coverage;
        for (std::size_t d = 0; d < 2; ++d)
          var.putVar({d, 0}, {1, 9}, maps[d].data());
      }
    }
    // Timestamp alignment retains flags; a missing acquisition sample has no
    // weight.
    Eigen::VectorXd time = Eigen::VectorXd::LinSpaced(n, 0, n - 1);
    std::vector<Eigen::VectorXd> times{time};
    std::vector<Eigen::VectorXi> masks{Eigen::VectorXi::Ones(n)};
    masks[0](17) = 0;
    Eigen::MatrixXi scans(4, 1);
    scans << 0, n - 1, 0, n - 1;
    timestream::TCData<timestream::TCDataKind::RTC, Eigen::MatrixXd> aligned;
    aligned.scans.data = processor.populate_rtc_gaps(
        loaded, time, times, masks, 0, 0.01, scans, n, 2, "xs", calib, aligned);
    EXPECT_TRUE(aligned.flags.data(17, 0));
    EXPECT_EQ(aligned.scans.data(17, 0), 0.);
    EXPECT_EQ(
        static_cast<int>(aligned.kids.samples.at("kids_sample_flag")(17, 0)),
        joint.flags(17) | 1);
    for (int s = 0; s < n; ++s)
      if (s != 17)
        EXPECT_EQ(aligned.kids.samples.at("kids_sample_flag")(s, 0),
                  joint.flags(s));
    // A stale coefficient snapshot must not silently attach another
    // calibration.
    auto stale = calib;
    stale.kids_readout = YAML::Clone(calib.kids_readout);
    stale.kids_readout["networks"][0]["groups"][0]["gain_re"][0] = 99.;
    EXPECT_THROW(engine::project_kids(solved, raw, stale, 0, "xs"),
                 std::runtime_error);
  }
}

TEST(JointMapmaking, ExactIntegerIdentityAndUnsignedFitFlags) {
  const char *path = std::getenv("TOLTECA_JOINT_MAP_MANIFEST");
  if (!path)
    GTEST_SKIP()
        << "Set TOLTECA_JOINT_MAP_MANIFEST to the real pair APT evidence";
  if (!spdlog::get("citlali_logger"))
    spdlog::stdout_color_mt("citlali_logger");
  auto manifest = YAML::LoadFile(path);
  std::vector<std::string> files{
      manifest["cases"][0]["source"].as<std::string>()},
      interfaces{"toltec0"};
  engine::Calib calib{};
  calib.get_apt(manifest["integer_identifiers_apt"].as<std::string>(), files,
                interfaces);
  constexpr std::int64_t uid = 9007199254740995LL;
  EXPECT_EQ(calib.detector_uids, (std::vector<std::int64_t>{uid, uid + 2}));
  EXPECT_EQ(calib.detector_uid_refs,
            (std::vector<std::int64_t>{uid + 4, uid + 6}));
  EXPECT_EQ(calib.apt.at("kids_fit_flag")(0), 2147483651.);
  EXPECT_EQ(calib.apt.at("kids_fit_flag")(1), 2147483653.);
  // Beammap output must round-trip identifiers beyond the exact double range.
  const auto output=std::filesystem::path(path).parent_path()/"typed-beammap-roundtrip";
  calib.apt["flag2"]=Eigen::VectorXd::Zero(2);
  calib.write_apt(output.string());
  engine::Calib restored{};
  restored.get_apt(output.string()+".ecsv", files, interfaces);
  EXPECT_EQ(restored.detector_uids, calib.detector_uids);
  EXPECT_EQ(restored.detector_uid_refs, calib.detector_uid_refs);
  EXPECT_EQ(restored.apt.at("kids_fit_flag"), calib.apt.at("kids_fit_flag"));
  EXPECT_EQ(restored.apt_meta["kids_readout"].as<std::string>(), calib.apt_meta["kids_readout"].as<std::string>());
  YAML::Node diagnostics;
  diagnostics["readout"]=YAML::Clone(calib.kids_readout);
  for (auto network:diagnostics["readout"]["networks"]) for (auto group:network["groups"]) {
    auto values=network["recovery"][group["group_id"].as<std::string>()]["noise_amplification"];
    for (std::size_t j=0;j<2*group["resonator_ids"].size();++j) values[j]=1.0+j;
  }
  for (int scan=0;scan<2;++scan) for (int i=0;i<2;++i) {
    auto row=diagnostics["scans"][std::to_string(scan)]["detectors"][i];
    row["uid"]=std::to_string(calib.detector_uids[i]);
    row["samples"]=10; row["recovery_excluded"]=scan ? 2 : 0;
    row["sample_flag_union"]=scan ? 2 : 32;
    row["rank_min"]=scan ? 2 : 4;
    row["condition_max"]=scan ? std::numeric_limits<double>::infinity() : 3.;
  }
  calib.update_kids_diagnostics(diagnostics);
  EXPECT_EQ(calib.apt.at("kids_sample_flag")(0), 34.);
  EXPECT_EQ(calib.apt.at("kids_samples")(1), 20.);
  EXPECT_EQ(calib.apt.at("kids_recovery_excluded")(0), 2.);
  EXPECT_DOUBLE_EQ(calib.apt.at("kids_usable_sample_fraction")(0), .9);
  EXPECT_EQ(calib.apt.at("kids_rank_min")(0), 2.);
  EXPECT_TRUE(std::isinf(calib.apt.at("kids_condition_max")(0)));

}

TEST(JointMapmaking, RecoveryMetricsFollowUIDAndResonatorOrder) {
  if (!spdlog::get("citlali_logger")) spdlog::stdout_color_mt("citlali_logger");
  engine::Calib calib{};
  calib.n_dets=2;
  calib.detector_uids={9007199254740995LL,7};
  calib.detector_uid_refs=calib.detector_uids;
  calib.kids_readout=YAML::Load("{schema: kids.apt_readout/1}");
  auto d=YAML::Load(R"(
readout:
  networks:
    - nw: 0
      groups: [{group_id: g, resonator_ids: [a, b]}]
      rows: [{uid: '7', group_id: g, resonator_id: a}, {uid: '9007199254740995', group_id: g, resonator_id: b}]
      recovery: {g: {noise_amplification: [1.1, 1.2, 2.1, 2.2]}}
scans:
  '0':
    detectors:
      - {uid: '7', samples: 10, recovery_excluded: 0, sample_flag_union: 0, rank_min: 4, condition_max: 3}
      - {uid: '9007199254740995', samples: 10, recovery_excluded: 2, sample_flag_union: 16, rank_min: 4, condition_max: 3}
)");
  calib.update_kids_diagnostics(d);
  EXPECT_DOUBLE_EQ(calib.apt.at("kids_noise_multiplier_r")(0),2.1);
  EXPECT_DOUBLE_EQ(calib.apt.at("kids_noise_multiplier_x")(1),1.2);
  EXPECT_DOUBLE_EQ(calib.apt.at("kids_usable_sample_fraction")(0),.8);
  EXPECT_DOUBLE_EQ(calib.apt.at("kids_usable_sample_fraction")(1),1.);
  EXPECT_EQ(calib.detector_uids,(std::vector<std::int64_t>{9007199254740995LL,7}));
  EXPECT_EQ(calib.detector_uid_refs,calib.detector_uids);
}

TEST(BeammapIdentity, SingletAptPreservesExactUIDAndQualityWithoutJointPayload) {
  engine::Calib calib{};
  calib.n_dets = 2;
  calib.detector_uids = {9007199254740995LL, 9007199254740997LL};
  for (const auto &name : calib.apt_header_keys)
    calib.apt[name] = Eigen::VectorXd::Zero(2);
  calib.apt["calibration_flag"] = Eigen::VectorXd::Ones(2);
  calib.apt["kids_fit_flag"] = Eigen::VectorXd::Constant(2, 2147483651.);
  calib.apt_meta["Radesys"] = "altaz";
  const auto output = std::filesystem::temp_directory_path() /
      ("citlali-singlet-uid-" + std::to_string(std::random_device{}()));
  struct Cleanup { std::filesystem::path path; ~Cleanup() {
    std::error_code ec; std::filesystem::remove(path, ec);
  }} cleanup{output.string()+".ecsv"};
  calib.write_apt(output.string());
  auto [table, header, meta, original, uids, refs] =
      to_map_from_ecsv_mixted_type(output.string()+".ecsv");
  EXPECT_EQ(uids, calib.detector_uids);
  EXPECT_TRUE(refs.empty());
  EXPECT_EQ(table.at("calibration_flag"), calib.apt.at("calibration_flag"));
  EXPECT_EQ(table.at("kids_fit_flag"), calib.apt.at("kids_fit_flag"));
  EXPECT_FALSE(original["kids_readout"]);
}

TEST(JointMapmaking, MixedRealAPTUsesRecordedComponentsAndPreservesScalarControls) {
  const auto *path=std::getenv("TOLTECA_MIXED_MAP_CONFIG");
  if (!path) GTEST_SKIP() << "Set TOLTECA_MIXED_MAP_CONFIG to the broader map config";
  if (!spdlog::get("citlali_logger")) spdlog::stdout_color_mt("citlali_logger");
  auto config=YAML::LoadFile(path);
  std::vector<std::string> files, interfaces;
  for (auto item:config["inputs"][0]["data_items"]) if (item["stubs"] && item["meta"]["interface"].as<std::string>().starts_with("toltec")) {
    files.push_back(item["filepath"].as<std::string>());
    interfaces.push_back(item["meta"]["interface"].as<std::string>());
  }
  std::string apt;
  for (auto item:config["inputs"][0]["cal_items"]) if (item["type"].as<std::string>()=="array_prop_table") apt=item["filepath"].as<std::string>();
  engine::Calib calib{}; calib.get_apt(apt,files,interfaces);
  for (auto item:config["inputs"][0]["data_items"]) {
    auto interface=item["meta"]["interface"].as<std::string>();
    if (!interface.starts_with("toltec")) continue;
    const int nw=std::stoi(interface.substr(6));
    auto source=item["filepath"].as<std::string>();
    auto raw=kids::toltec::read_raw_timestream_slice(source,{0,8,1});
    kids::TimeStreamSolver solver({{"model_params_nc",source},{"stubs",YAML::Dump(item["stubs"])}});
    kids::TimeStreamSolver::Config options;
    engine::select_readout_groups(options,calib,nw);
    auto result=solver(raw,options);
    auto scalar=solver(raw,{{"joint_output",false}});
    auto network=engine::readout_network(calib,nw);
    ASSERT_EQ(result.joint.size(),network["groups"].size());
    auto projected=engine::project_kids(result,raw,calib,nw,"xs",kids::reduce::SampleAcceptance::numerical);
    auto [start,end]=calib.nw_limits.at(nw);
    auto scalar_calib=calib; scalar_calib.kids_readout.reset(YAML::Node{});
    auto original=engine::project_kids(scalar,raw,scalar_calib,nw,"xs",kids::reduce::SampleAcceptance::numerical);
    for (auto binding:network["channel_rows"]) {
      auto i=binding["apt_row"].as<int>(), channel=binding["channel"].as<int>();
      for (int s=0;s<8;++s) {
        EXPECT_EQ(projected.diagnostics.samples.at("kids_sample_flag")(s,i),original.diagnostics.samples.at("kids_sample_flag")(s,channel));
        if (!projected.mask(s,i)) EXPECT_DOUBLE_EQ(projected.data(s,i),original.data(s,channel));
      }
    }
    for (auto binding:network["rows"]) {
      auto uid=binding["uid"].as<std::int64_t>();
      auto i=std::find(calib.detector_uids.begin()+start,calib.detector_uids.begin()+end,uid)-calib.detector_uids.begin()-start;
      auto gid=binding["group_id"].as<std::string>();
      auto rid=binding["resonator_id"].as<std::string>();
      auto it=std::find_if(result.joint.begin(),result.joint.end(),[&](auto &g){return g.calibration.group_id==gid;});
      ASSERT_NE(it,result.joint.end());
      auto j=std::find(it->calibration.resonator_ids.begin(),it->calibration.resonator_ids.end(),rid)-it->calibration.resonator_ids.begin();
      auto k=std::find(it->calibration.channels.begin(),it->calibration.channels.end(),binding["channel"].as<int>())-it->calibration.channels.begin();
      for(int s=0;s<8;++s) if(!projected.mask(s,i))
        EXPECT_DOUBLE_EQ(projected.data(s,i),it->x(s,k*it->calibration.resonator_ids.size()+j));
    }
    auto stale=calib;
    stale.kids_readout.reset(YAML::Clone(calib.kids_readout));
    for (auto net:stale.kids_readout["networks"]) if (net["nw"].as<int>()==nw) net["channel_rows"][0]["uid"]=-9876;
    EXPECT_THROW(engine::project_kids(result,raw,stale,nw,"xs"),std::runtime_error);
  }
}


TEST(JointMapmaking, MixedReadoutRetainsScalarProximityVeto) {
  engine::Calib calib{}; calib.n_dets=3; calib.nw_limits[0]={0,3};
  calib.detector_uids={10,11,0};
  calib.apt["tone_freq"]=Eigen::VectorXd::Zero(3);
  calib.apt["duplicate_tone"]=Eigen::VectorXd::Zero(3);
  calib.kids_readout=YAML::Load(R"(
networks:
- nw: 0
  rows: [{uid: 11, group_id: g, resonator_id: b, channel: 1}]
  channel_rows: [{apt_row: 0, uid: 10, channel: 0}, {apt_row: 2, uid: 0, channel: 2}]
)");
  Eigen::VectorXd probes(3);probes<<500e6,500.01e6,501e6;
  engine::set_mixed_tone_flags(calib,0,probes,60e3);
  EXPECT_EQ(calib.apt["duplicate_tone"](0),1);
  EXPECT_EQ(calib.apt["duplicate_tone"](1),0);
  EXPECT_EQ(calib.apt["duplicate_tone"](2),0);
  EXPECT_EQ(calib.apt["tone_freq"](0),probes(0));
  EXPECT_EQ(calib.apt["tone_freq"](2),probes(2));
}
