namespace beam_native_prior_test {
void check_locator(int direction) {
    Beammap beam;
    beam.ptcs.resize(1);
    auto &chunk = beam.ptcs.front();
    constexpr double shift = .016384;
    constexpr int count = 16;
    auto trajectory = [](engine::Telescope &tel) {
        auto &raw = tel.tel_data;
        const auto dt = raw.at("TelTime").array() - beam_time_test::epoch;
        raw.at("SourceEl") = .8 + .04*dt;
        raw.at("TelElCor").setConstant(.001);
        raw.at("TelElAct") = raw.at("SourceEl").array() + .001;
    };
    beam_processing_test::setup(beam,chunk,count,1,direction,2,false,trajectory,{},50.,shift);
    beam.calib_scans = {beam.calib};
    chunk.flags.data.setConstant(true);
    for (int row : {0,1,3,5,6}) {
        chunk.flags.data.row(row).setConstant(false);
        chunk.scans.data.row(row).setConstant(row == 3 ? 20. : row == 5 ? 35. : double(row)-2.);
    }
    auto &map = beam.omb;
    map.map_grouping = "detector";
    map.parallel_policy = "seq";
    map.cov_cut = 0.;
    map.n_rows = 5;
    map.n_cols = 301;
    map.pixel_size_rad = .1 * ASEC_TO_RAD;
    beam.naive_mm.logger = beam.logger;
    beam.naive_mm.run_polarization = false;
    citlali::pipeline::allocate_map_matrices(map,2,false,false,false,false);
    std::vector<int> scans{0}, out(1);
    citlali::pipeline::populate_beammap_maps_production(
        citlali::config::MapGrouping::detector,citlali::config::MapMethod::naive,
        "seq",beam.jinc_mm,beam.naive_mm,map,beam.cmb,beam.ptcs,beam.calib_scans,
        scans,out,beam.telescope,beam.calib.apt.at("array"),false,nullptr,beam.logger,[] {});
    map.normalize_maps();
    beam.current_iter = 0;
    beam.map_indices.n_maps = 2;
    beam.map_indices.maps_to_arrays.setZero(2);
    beam.prior_diag_values.setZero(2,Beammap::n_prior_diag_cols);
    citlali::pipeline::mapmaking_config(beam).grouping = citlali::config::MapGrouping::detector;
    auto &prior = citlali::pipeline::beammap_config(beam).priors;
    prior.enabled = true;
    prior.min_snr = 0.;
    prior.max_d2_iter0 = prior.alignment_max_d2 = 4.;
    beam.beammap_prior_array_center_x_arcsec[0] = 2.;
    beam.beammap_prior_array_center_y_arcsec[0] = -1.;
    beam.index_native_prior_samples();
    for (int nw : {0,1}) {
        // Independent clock and trajectory oracle. The two networks share a map,
        // but differ by 5 ms. Row 2 in network 1 is a native packet gap.
        const double dt = 3*beam_processing_test::period_sec + (nw ? .003 : -.002) + shift;
        const double el = .8 + .04*dt;
        const double az = direction * 100.*dt*std::cos(el)/std::cos(.8);
        const int col = std::lround(150. + az/.1);
        ASSERT_DOUBLE_EQ(map.signal[nw](2,col),20.);
        const double spike_dt = dt + 2*beam_processing_test::period_sec;
        const double spike_az = direction*100.*spike_dt*std::cos(.8 + .04*spike_dt)/std::cos(.8);
        const int spike_col = std::lround(150. + spike_az/.1);
        ASSERT_DOUBLE_EQ(map.signal[nw](2,spike_col),35.);
        ASSERT_NEAR(beam.native_prior_elevation(nw,2,col),el,3e-8);
        const double x = .1*(col-150) - 2., y = 1.;
        const auto table = std::filesystem::temp_directory_path() /
            ("prior-" + std::to_string(::getpid()) + "-" + std::to_string(direction) +
             "-" + std::to_string(nw) + ".ecsv");
        {
            std::ofstream out(table);
            out << "# %ECSV 1.0\n# ---\n# datatype:\n";
            for (auto key : {"array","nw","slot_index"})
                out << "# - {name: " << key << ", datatype: int64}\n";
            for (auto key : {"x_rel_med_arcsec","y_rel_med_arcsec","x_rel_sigma_soft_arcsec","y_rel_sigma_soft_arcsec"})
                out << "# - {name: " << key << ", datatype: float64}\n";
            out << "# meta: !!omap\n# - {prior_frame: array-centered-derotated}\n# schema: astropy-2.0\n"
                << "array nw slot_index x_rel_med_arcsec y_rel_med_arcsec x_rel_sigma_soft_arcsec y_rel_sigma_soft_arcsec\n"
                << std::setprecision(17) << 0 << ' ' << nw << ' ' << (77+nw) << ' '
                << -(std::cos(el)*x + std::sin(el)*y) << ' ' << std::sin(el)*x-std::cos(el)*y
                << " 0.01 0.01\n";
            out.close();
            ASSERT_TRUE(out);
        }
        prior.filepath = table.string();
        ASSERT_TRUE(beam.load_soft_priors());
        ASSERT_TRUE(beam.beammap_soft_priors_are_centered && beam.beammap_soft_priors_are_derotated);
        std::filesystem::remove(table);
        Beammap::BeammapFitIterationStats stats(6);
        const auto pick = beam.choose_beammap_fit_init(nw,false,true,5.,stats);
        EXPECT_TRUE(pick.from_prior);
        EXPECT_DOUBLE_EQ(pick.row,2.);
        EXPECT_DOUBLE_EQ(pick.col,col);
        EXPECT_NEAR(beam.prior_diag_values(nw,Beammap::prior_derot_elev_col),el,3e-8);
        EXPECT_EQ(beam.prior_diag_values(nw,Beammap::prior_slot_index_col),77+nw);
        EXPECT_TRUE(beam.beammap_prior_position_compatible(nw,2,col,0.,4.).compatible);
        // Later prior alignment and the position cut must use the same fitted
        // detector crossing. Populate the fit coordinates consumed by the APT.
        beam.converged.setConstant(2,false);
        beam.good_fits.setConstant(2,false);
        beam.good_fits(nw) = true;
        beam.params.setZero(2,6);
        beam.params(nw,0) = 20.;
        beam.params(nw,1) = col;
        beam.params(nw,2) = 2.;
        beam.p0 = beam.params;
        beam.record_native_apt_crossings();
        int array = -1;
        Beammap::BeammapPriorAlignmentPair pair;
        EXPECT_TRUE(beam.make_beammap_prior_alignment_pair(nw,prior,0.,array,pair));
        beam.calib.apt.at("x_t")(nw) = .1*(col-150);
        beam.calib.apt.at("y_t")(nw) = 0.;
        Beammap::BeammapArrayPositionMedians centers;
        const auto band = beam.toltec_io.array_name_map[0];
        centers.x_t[band] = 2.;
        centers.y_t[band] = -1.;
        const auto frame = beam.beammap_prior_distance_frame();
        EXPECT_LT(beam.beammap_detector_prior_distance2(nw,centers,frame),1e-6);
        chunk.weights.data(nw) = 0.;
        EXPECT_FALSE(std::isfinite(beam.native_prior_elevation(nw,2,col)));
        chunk.weights.data(nw) = 1.;
        chunk.flags.data(3,nw) = true;
        EXPECT_FALSE(std::isfinite(beam.native_prior_elevation(nw,2,col)));
    }
}
TEST(BeamNativePrior, ForwardLocatorUsesShiftedNetworkCrossing) { check_locator(1); }
TEST(BeamNativePrior, ReverseLocatorUsesShiftedNetworkCrossing) { check_locator(-1); }
} // namespace beam_native_prior_test
