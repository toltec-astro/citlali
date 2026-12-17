namespace {
namespace beam_export_time_test {

void check_detector_tod(bool coincident, double lookup_sec = 0.) {
    constexpr int rows = 5, detectors = 4, gap = 3;
    Beammap beam;
    TCData<TCDataKind::PTC,Eigen::MatrixXd> full;
    // Exercise a nonzero offset on both axes of the saved product.
    constexpr double elevation_offset_arcsec = 2.5;
    constexpr double arcsec_per_radian = RAD_TO_ASEC;
    beam_processing_test::setup(beam, full, rows, 2, -1, gap, coincident,
        [=](engine::Telescope &tel) {
            tel.tel_data.at("SourceEl").setConstant(0.8 - elevation_offset_arcsec / arcsec_per_radian);
        }, {}, lookup_sec ? 50. : beam_processing_test::rate_hz, lookup_sec);
    beam.observation_identity.obsnum = "137758";
    beam.typed_config.runtime.reduction_type = citlali::config::ReductionType::beammap;
    beam.runtime_config_provenance = citlali::config::make_runtime_config_provenance(
        beam.typed_config.runtime, false);
    beam.omb.sig_unit = "mJy/beam";
    for (int det = 0; det < detectors; ++det)
        for (int row = 0; row < rows; ++row) full.scans.data(row,det) = 10 * det + row;
    beam.ptcs.resize(2);
    for (int scan = 0; scan < 2; ++scan) {
        auto &ptc = beam.ptcs[scan];
        const int first = (scan == 0 ? 0 : 3), count = (scan == 0 ? 3 : 2);
        ptc.index.data = scan;
        ptc.scans.data = full.scans.data.middleRows(first,count);
        ptc.flags.data = full.flags.data.middleRows(first,count);
        ptc.beam_native_support = full.beam_native_support->inner(first,count);
    }
    Beammap::BeammapDetectorTodPreflight pre;
    pre.n_scans = 2;
    pre.n_uniform = pre.n_slots = 1;
    pre.n_samples_max = 3;
    Beammap::BeammapDetectorTodSelections slots;
    slots.slot_scan_index = {2,1,2,1};
    slots.slot_kind.assign(detectors,1);
    slots.slot_n_samples = {2,3,2,3};
    slots.slot_inner_start = slots.slot_outer_start = {3,0,3,0};
    slots.slot_inner_end = slots.slot_outer_end = {4,2,4,2};
    slots.slot_source_distance_arcsec.assign(detectors,0.);
    slots.det_center_scan_index = slots.slot_scan_index;
    slots.det_fit_good.assign(detectors,1);
    slots.det_fit_x_arcsec = slots.det_fit_y_arcsec =
        slots.det_center_distance_arcsec = slots.slot_source_distance_arcsec;

    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = std::filesystem::temp_directory_path() /
        ("beam-native-export-" + std::to_string(::getpid()) + "-" + std::to_string(nonce));
    ASSERT_TRUE(std::filesystem::create_directory(dir));
    struct Cleanup {
        std::filesystem::path dir;
        ~Cleanup() { std::error_code ec; std::filesystem::remove_all(dir,ec); }
    } cleanup{dir};
    const auto path = (dir/"detector_tod.nc").string();
    beam.write_detector_specific_ptc_tod_file(path,5,pre,slots);
    netCDF::NcFile f(path,netCDF::NcFile::read);
    double recorded_offset_sec = -1.;
    f.getAtt("beam_pointing_lookup_offset_sec").getValues(&recorded_offset_sec);
    EXPECT_DOUBLE_EQ(recorded_offset_sec, lookup_sec);
    int obsnum = 0;
    f.getVar("obsnum").getVar(&obsnum);
    EXPECT_EQ(obsnum,137758);
    const auto occurrence_var = f.getVar("beam_native_occurrence");
    ASSERT_EQ(occurrence_var.getDimCount(),3U);
    EXPECT_EQ(occurrence_var.getDim(0).getName(),"n_beam_networks");
    EXPECT_EQ(occurrence_var.getDim(0).getSize(),2U);
    EXPECT_EQ(occurrence_var.getDim(1).getSize(),2U);
    EXPECT_EQ(occurrence_var.getDim(2).getSize(),3U);
    int networks[2], detector_nw[4], channel[4], uid[4], selected[4];
    long long sub[2], acquisition[2];
    f.getVar("beam_native_network").getVar(networks);
    f.getVar("beam_native_subobservation").getVar(sub);
    f.getVar("beam_native_acquisition_scan").getVar(acquisition);
    f.getVar("detector_tod_network").getVar(detector_nw);
    f.getVar("detector_tod_uid").getVar(uid);
    f.getVar("detector_tod_channel").getVar(channel);
    f.getVar("detector_tod_scan_index").getVar(selected);
    for (int det = 0; det < detectors; ++det) {
        SCOPED_TRACE(det);
        const int ni = det / 2;
        ASSERT_EQ(networks[ni],ni);
        EXPECT_EQ(detector_nw[det],networks[ni]);
        EXPECT_EQ(channel[det],det % 2);
        EXPECT_EQ(uid[det],100 + det);
        ASSERT_EQ(selected[det],slots.slot_scan_index[det]);
        const int scan = selected[det] - 1;
        EXPECT_EQ(sub[scan],0);
        EXPECT_EQ(acquisition[scan],2);
        for (int row = 0; row < 3; ++row) {
            SCOPED_TRACE(row);
            const std::vector<std::size_t> data_index{std::size_t(det),0,std::size_t(row)};
            const std::vector<std::size_t> timing_index{std::size_t(ni),std::size_t(scan),std::size_t(row)};
            const std::vector<std::size_t> one{1,1,1};
            float signal;
            signed char flag, code;
            long long occurrence;
            double utc, delta, az, el;
            f.getVar("signal").getVar(data_index,one,&signal);
            f.getVar("flags").getVar(data_index,one,&flag);
            occurrence_var.getVar(timing_index,one,&occurrence);
            f.getVar("beam_native_association").getVar(timing_index,one,&code);
            f.getVar("beam_native_unix_sec").getVar(timing_index,one,&utc);
            f.getVar("beam_native_residual_sec").getVar(timing_index,one,&delta);
            f.getVar("beam_native_az_offset_rad").getVar(timing_index,one,&az);
            f.getVar("beam_native_el_offset_rad").getVar(timing_index,one,&el);
            const int absolute_row = (scan == 1 ? 3 : 0) + row;
            if (absolute_row == rows || (ni == 1 && absolute_row == gap)) {
                const bool padded = absolute_row == rows;
                EXPECT_EQ(code,padded ? -1 : 0);
                EXPECT_EQ(flag,padded ? -1 : 1);
                EXPECT_EQ(occurrence,-1);
                EXPECT_TRUE(std::isnan(utc) && std::isnan(delta) && std::isnan(az) && std::isnan(el));
                if (padded) EXPECT_TRUE(std::isnan(signal));
                continue;
            }
            const double phase = coincident ? 0. : (ni == 0 ? -0.002 : 0.003);
            const double elapsed = absolute_row / 122.0703125 + phase;
            EXPECT_EQ(code,3);
            EXPECT_EQ(flag,0);
            EXPECT_EQ(occurrence,absolute_row - int(ni == 1 && absolute_row > gap));
            EXPECT_EQ(signal,10*det + absolute_row);
            EXPECT_NEAR(utc,beam_time_test::epoch + elapsed,5e-7);
            EXPECT_NEAR(delta,phase,5e-7);
            EXPECT_NEAR(az * arcsec_per_radian, -100. * (elapsed + lookup_sec), 1e-4);
            EXPECT_NEAR(el * arcsec_per_radian, elevation_offset_arcsec, 1e-5);
        }
    }
    f.close();
    const auto invalid = (dir/"unpublished.nc").string();
    beam.ptcs[1].beam_native_support.reset();
    EXPECT_THROW(beam.write_detector_specific_ptc_tod_file(invalid,5,pre,slots), std::logic_error);
    EXPECT_FALSE(std::filesystem::exists(invalid));
    beam.ptcs[0].beam_native_support.reset();
    EXPECT_THROW(beam.write_detector_specific_ptc_tod_file(invalid,5,pre,slots), std::logic_error);
    EXPECT_FALSE(std::filesystem::exists(invalid));
}

TEST(BeamNativeProcessing, DetectorTodReopensWithNetworkOccurrenceAndPointing) {
    check_detector_tod(false);
}
TEST(BeamNativeProcessing, DetectorTodCoincidentClocksRetainIndependentIdentity) {
    check_detector_tod(true);
}

}  // namespace beam_export_time_test
}  // namespace
