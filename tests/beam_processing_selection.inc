TEST(BeamNativeProcessing, DetectorTodSelectsRetainedNetworkCrossings) {
    Beammap beam;
    beam.ptcs.resize(2);
    beam_processing_test::setup(beam, beam.ptcs[0], 3, 1, +1, 0, false, {}, {}, 50.);
    beam_processing_test::setup(beam, beam.ptcs[1], 3, 1, -1, -1, false, {}, {}, 50.);
    // Model a published APT (internal columns removed) with native PTCs.
    beam.calib.apt.erase(independent_beam::excluded);
    beam.good_fits.resize(0);
    beam.omb.n_rows = beam.omb.n_cols = 17;
    beam.omb.pixel_size_rad = ASEC_TO_RAD;
    beam.calib.apt["x_t"].setConstant(-0.2);
    beam.telescope.scan_indices.resize(4, 2);
    beam.telescope.scan_indices << 0, 3, 2, 5, 0, 3, 2, 5;
    citlali::pipeline::mapmaking_config(beam).grouping = citlali::config::MapGrouping::detector;
    Beammap::BeammapDetectorTodPreflight preflight;
    preflight.n_scans = 2;
    preflight.n_slots = preflight.n_dense = 1;
    auto pointing = beam.sample_detector_tod_pointing(2);
    ASSERT_TRUE(pointing.valid);
    auto select = [&]() { return beam.make_detector_tod_selections(preflight, pointing, {}); };
    // Both common clocks have a zero row at scan start. NW0 sees -0.2 and
    // +0.2 arcsec on forward/reverse scans; NW1 lacks the forward zero row.
    auto crossings = select();
    EXPECT_EQ(crossings.slot_scan_index, (std::vector<int>{1,2}));
    ASSERT_EQ(crossings.det_center_distance_arcsec.size(), 2u);
    EXPECT_NEAR(crossings.det_center_distance_arcsec[0], 0., 5e-5);
    EXPECT_NEAR(crossings.det_center_distance_arcsec[1], 0.1, 5e-5);
    beam.ptcs[0].weights.data(0) = 0.;
    for (auto &ptc : beam.ptcs) ptc.flags.data.col(1).setConstant(true);
    crossings = select();
    EXPECT_EQ(crossings.slot_scan_index[0], 2);
    EXPECT_EQ(crossings.slot_scan_index[1], crossings.fill_int);
    EXPECT_FALSE(std::isfinite(crossings.det_center_distance_arcsec[1]));
}
