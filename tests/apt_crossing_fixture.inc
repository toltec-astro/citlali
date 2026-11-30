namespace beam_apt_crossing_test {

void make_scans(Beammap &beam, double pointing_offset) {
    constexpr int rows = 6;
    beam.ptcs.resize(2);
    beam.calib_scans.resize(2);
    for (int scan = 0; scan < 2; ++scan) {
        auto &chunk = beam.ptcs[scan];
        // Change physical encoder elevation along each scan while keeping the
        // on-sky target at zero relative elevation. A nonzero engineering
        // correction distinguishes the raw encoder from the corrected
        // physical elevation used for both historical derotation and airmass.
        auto moving = [scan](engine::Telescope &tel) {
            auto &raw = tel.tel_data;
            const auto dt = raw.at("TelTime").array() - beam_time_test::epoch;
            raw.at("SourceEl") = 0.80 + .02*scan + .01*dt;
            raw.at("TelElCor").setConstant(.001);
            raw.at("TelElAct") = raw.at("SourceEl").array() + .001;
        };
        beam_processing_test::setup(beam, chunk, rows, 1, scan ? -1 : 1, 2,
                                    false, moving, {}, 50., pointing_offset);
        chunk.index.data = scan;
        beam.calib_scans[scan] = beam.calib;
    }
    beam.omb.n_rows = beam.omb.n_cols = 51;
    beam.omb.pixel_size_rad = ASEC_TO_RAD;
    beam.good_fits.setConstant(2,true);
    beam.converged.setConstant(2,false);
    beam.params.setZero(2,6);
    beam.params.col(1).setConstant(25.);
    beam.params.col(2).setConstant(25.);
    beam.calib.apt["derot_elev"] = Eigen::VectorXd::Zero(2);
    beam.current_iter = 0;
}

TEST(BeamNativeApt, CrossingsUseNetworkPointingAndEncoderElevation) {
    constexpr double epoch = beam_time_test::epoch;
    for (const double offset : {0., .016384}) {
        Beammap beam;
        make_scans(beam, offset);
        for (auto &ptc : beam.ptcs) {
            ptc.flags.data.setConstant(true);
            ptc.flags.data.row(3).setConstant(false);
        }
        // The nearest row is flagged, the better competing scan is zero weight
        // for NW0, and the per-scan APT rejects NW1 on the first scan.
        beam.ptcs[1].weights.data(0) = 0.;
        beam.calib_scans[0].apt.at("flag")(1) = 1.;
        beam.record_native_apt_crossings();
        beam.populate_beammap_derotation_elevation();
        beam.calib.apt.at("x_t").setConstant(8.);
        beam.calib.apt.at("y_t").setConstant(2.);
        beam.apply_beammap_derotation(true);
        for (int nw = 0; nw < 2; ++nw) {
            const auto &c = beam.native_apt_crossings.at(nw);
            EXPECT_EQ(c.scan, nw+1);
            EXPECT_EQ(c.map_iteration, 0);
            EXPECT_EQ(c.sample.native_row, nw == 1 ? 2 : 3);
            const double native = epoch + 3*beam_processing_test::period_sec + (nw ? .003 : -.002);
            EXPECT_NEAR(c.sample.unix_sec, native, 3e-7);
            EXPECT_DOUBLE_EQ(c.pointing_lookup_offset_sec, offset);
            const double expected = .8 + .02*nw + .01*((native+offset)-epoch);
            EXPECT_NEAR(beam.calib.apt.at("derot_elev")(nw), expected, 5e-9);
            EXPECT_NEAR(beam.calib.apt.at("x_t")(nw),
                        -(8.*std::cos(expected) + 2.*std::sin(expected)), 5e-8);
            EXPECT_NEAR(beam.calib.apt.at("y_t")(nw),
                        8.*std::sin(expected) - 2.*std::cos(expected), 5e-8);
            const double expected_x = (nw ? -1 : 1)*100.*((native+offset)-epoch)*std::cos(expected)/std::cos(.8);
            EXPECT_NEAR(c.sample.az_rad*RAD_TO_ASEC, expected_x, 1e-4);
            EXPECT_NEAR(c.separation_arcsec, std::abs(expected_x), 1e-4);
        }
    }
}

TEST(BeamNativeApt, FrozenMapRetainsItsCrossingAndMissingRemainsUnknown) {
    Beammap beam;
    make_scans(beam, .016384);
    beam.record_native_apt_crossings();
    const auto first = beam.native_apt_crossings.at(0);
    ASSERT_TRUE(std::isfinite(first.sample.actual_el_rad));
    beam.converged(0) = true;
    beam.current_iter = 1;
    for (auto &ptc : beam.ptcs) ptc.flags.data.setConstant(true);
    beam.record_native_apt_crossings();
    EXPECT_EQ(beam.native_apt_crossings.at(0).map_iteration,0);
    EXPECT_DOUBLE_EQ(beam.native_apt_crossings.at(0).sample.unix_sec,first.sample.unix_sec);
    EXPECT_EQ(beam.native_apt_crossings.at(1).map_iteration,1);
    EXPECT_EQ(beam.native_apt_crossings.at(1).sample.native_row,-1);
    EXPECT_THROW(beam.populate_beammap_derotation_elevation(),std::runtime_error);
    beam.calib.apt.at("flag")(1) = 1.;
    beam.populate_beammap_derotation_elevation();
    EXPECT_DOUBLE_EQ(beam.calib.apt.at("derot_elev")(0),first.sample.actual_el_rad);
    EXPECT_TRUE(std::isnan(beam.calib.apt.at("derot_elev")(1)));

    // In the next pass, a previously missing live occurrence is a broken
    // association. The consumer must reject it with the mask cleared.
    beam.current_iter = 2;
    beam.ptcs[0].flags.data(2,1) = false;
    EXPECT_THROW(beam.record_native_apt_crossings(),std::logic_error);
}
} // namespace beam_apt_crossing_test
