namespace {
namespace beam_processing_ptc_test {

using Ptc = timestream::TCData<timestream::TCDataKind::PTC, Eigen::MatrixXd>;
using Flags = Eigen::Matrix<bool, Eigen::Dynamic, Eigen::Dynamic>;
constexpr int samples = 320;
constexpr int per_network = 6;
constexpr int gap = 230;
constexpr int feedback_edge = 33;
constexpr int registered_edge = 155;
constexpr double cadence = 122.0703125;

// Both edges lie 0.05 arcsec outside the disk on the storage clock. At the
// same row the NW0 phase leaves the crossing outside and NW1 moves it inside.
double center_arcsec(int edge, int direction) {
    return direction * (100.0 * edge / cadence + 15.05);
}

Flags configure(Beammap &beam, Ptc &chunk, int direction, bool coincident, int rows = samples,
                double lookup_sec = 0.) {
    beam_processing_test::setup(beam, chunk, rows, per_network, direction, gap, coincident,
                                {}, {}, lookup_sec ? 50. : cadence, lookup_sec);
    auto &p = beam.ptcproc;
    p.logger = p.cleaner.logger = science_map_test_logger();
    p.run_clean = true;
    p.run_tod_output = p.write_evals = false;
    p.cleaner.grouping = {"corr_nw"};
    p.cleaner.n_calc = 0;
    p.cleaner.stddev_limit = p.cleaner.tau = 0.0;
    p.cleaner.n_eig_to_cut[0] = Eigen::VectorXI::Constant(1, 3);
    p.cleaner.corr_grouping.enabled = true;
    p.cleaner.corr_grouping.min_group_size = 6;
    p.cleaner.corr_grouping.min_good_frac = 0.7;
    p.cleaner.corr_grouping.min_overlap = 200;
    p.active_map_grouping = "detector";
    p.weighting_type = "full";
    p.mask_radius_arcsec = p.source_mask_radius_arcsec = 15.0;
    p.med_weight_factor = 10.0;
    p.lower_weight_factor = 0.001;
    p.upper_weight_factor = 16.0;
    chunk.n_dets_low = chunk.n_dets_high = 0;
    const int n = 2 * per_network;
    for (const auto *key : {"fg", "angle"})
        beam.calib.apt[key] = Eigen::VectorXd::Zero(n);
    for (const auto *key : {"a_fwhm", "b_fwhm"})
        beam.calib.apt[key] = Eigen::VectorXd::Constant(n, 6.0);
    const double feedback = center_arcsec(feedback_edge, direction);
    const double registered = center_arcsec(registered_edge, direction);
    p.fruit_loops_source_valid = Eigen::VectorXi::Ones(n);
    p.fruit_loops_source_lon = Eigen::VectorXd::Constant(n, feedback * ASEC_TO_RAD);
    p.fruit_loops_source_lat = Eigen::VectorXd::Zero(n);
    beam.calib.apt[independent_beam::center_az] = Eigen::VectorXd::Constant(n, registered);
    beam.calib.apt[independent_beam::center_el] = Eigen::VectorXd::Zero(n);
    Flags expected = chunk.flags.data;
    for (int det = 0; det < n; ++det) {
        const double phase = coincident ? 0.0 : (det < per_network ? -0.002 : 0.003);
        for (int row = 0; row < rows; ++row) {
            const double az = direction * 100.0 * (row / cadence + phase + lookup_sec);
            expected(row, det) = expected(row, det) ||
                std::abs(az - feedback) < 15.0 || std::abs(az - registered) < 15.0;
            chunk.scans.data(row, det) = std::sin(0.12 * row) +
                0.08 * std::cos((0.03 + 0.01 * det) * row);
        }
    }
    return expected;
}

TEST(BeamNativeProcessing, NativeAndHistoricalGroupProjectionAgree) {
    Beammap beam;
    Ptc native;
    const auto excluded=configure(beam,native,1,false);
    auto &p=beam.ptcproc;
    for(int t=0;t<samples;++t)for(int d=0;d<2*per_network;++d) {
        native.kernel.data(t,d)=std::cos(.011*t*(1+d));
        native.scans.data(t,d)+=.012*std::cos((.04+.071*d)*t);
    }
    native.flags.data(11,2)=true;
    auto historical=native;
    historical.flags.data=excluded;
    historical.flags.data(11,2)=true;
    historical.beam_native_support.reset();
    auto control=beam.calib;
    control.apt.erase(independent_beam::excluded);
    // No substitute pointing. Give the old cleaner the independently derived
    // exclusion directly, and compare its operator in the same slot order.
    p.mask_radius_arcsec=0.;
    p.run(historical,historical,control,"altaz","detector");
    p.mask_radius_arcsec=15.;
    p.run(native,native,beam.calib,"altaz","detector");
    const auto groups=p.snapshot_pca_realization_summary(native.index.data);
    ASSERT_EQ(groups.size(),2u);
    for(int i=0;i<2;++i) {
        EXPECT_EQ(groups[i].network,i);
        EXPECT_EQ(groups[i].stats.supplied,per_network);
        EXPECT_EQ(groups[i].stats.active,per_network);
        EXPECT_STREQ(groups[i].stats.route,"dense");
    }
    EXPECT_LT((native.scans.data-historical.scans.data).cwiseAbs().maxCoeff(),1.e-7);
    EXPECT_LT((native.kernel.data-historical.kernel.data).cwiseAbs().maxCoeff(),1.e-7);
}

TEST(BeamNativeProcessing, NetworkPcaProtectsNativeDiskCrossings) {
    for (int direction : {-1, 1}) for (bool coincident : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "direction=" << direction << " coincident=" << coincident);
        Beammap beam;
        Ptc chunk;
        const auto expected = configure(beam, chunk, direction, coincident);
        const auto original_flags = chunk.flags.data;
        for (const auto edge : {feedback_edge, registered_edge})
            chunk.scans.data.row(edge).array() += 100.0;
        const auto raw = chunk.scans.data;

        // The same cleaner with a hand-derived, already-applied exclusion is
        // the numerical control for the masked mean, subgrouping and PCA.
        Ptc reference = chunk;
        reference.flags.data = expected;
        auto &p = beam.ptcproc;
        p.mask_radius_arcsec = 0.0;
        p.run(reference, reference, beam.calib, "altaz", "detector");
        p.mask_radius_arcsec = 15.0;
        p.run(chunk, chunk, beam.calib, "altaz", "detector");
        const auto groups = p.snapshot_pca_realization_summary(chunk.index.data);
        ASSERT_EQ(groups.size(), 2u);
        for (const auto &group : groups) {
            EXPECT_EQ(group.grouping, "corr_nw");
            EXPECT_EQ(group.applied_cut, 3);
        }
        const auto &networks = p.corr_nw_summary_by_scan.at(chunk.index.data);
        ASSERT_EQ(networks.size(), 2u);
        for (int nw = 0; nw < 2; ++nw) {
            EXPECT_EQ(networks[nw].nw, nw);
            EXPECT_EQ(networks[nw].n_det_grouped, per_network);
            EXPECT_EQ(networks[nw].n_groups_raw, 1);
            EXPECT_EQ(networks[nw].n_groups_final, 1);
        }
        EXPECT_EQ(chunk.flags.data, original_flags);
        const auto mean = p.snapshot_mean_realization_summary(chunk.index.data);
        ASSERT_TRUE(mean.has_value());
        EXPECT_EQ(mean->mask_digest, timestream::ptc_realization_matrix_digest(expected));
        EXPECT_LT((chunk.scans.data - reference.scans.data).cwiseAbs().maxCoeff(), 1.e-7);
        for (const auto edge : {feedback_edge, registered_edge}) {
            EXPECT_LT(std::abs(chunk.scans.data(edge, 0)), 0.5);
            if (!coincident)
                EXPECT_NEAR(chunk.scans.data(edge, per_network), raw(edge, per_network), 1.0);
            else
                EXPECT_LT(std::abs(chunk.scans.data(edge, per_network)), 0.5);
        }
    }
}

TEST(BeamNativeProcessing, FullWeightsUseNativeDiskCrossings) {
    for (int direction : {-1, 1}) for (bool coincident : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "direction=" << direction << " coincident=" << coincident);
        Beammap beam;
        Ptc chunk;
        const auto excluded = configure(beam, chunk, direction, coincident);
        for (const int edge : {feedback_edge, registered_edge}) {
            chunk.scans.data(edge, 0) += 2000.0;
            chunk.scans.data(edge, per_network) += 2000.0;
        }
        // A finite sentinel in the actual NW1 gap must have no influence.
        chunk.scans.data(gap, per_network) = 1.e7;
        auto &p = beam.ptcproc;
        p.calc_weights(chunk, beam.calib.apt, beam.telescope);
        for (Eigen::Index det = 0; det < chunk.scans.data.cols(); ++det) {
            std::vector<double> good;
            for (int row = 0; row < samples; ++row)
                if (!excluded(row, det)) good.push_back(chunk.scans.data(row, det));
            ASSERT_GT(good.size(), 1u);
            const double avg = std::accumulate(good.begin(), good.end(), 0.0) / good.size();
            double ss = 0.0;
            for (double value : good) ss += (value - avg) * (value - avg);
            const double expected_weight = (good.size() - 1) / ss;
            EXPECT_NEAR(chunk.weights.data(det), expected_weight, expected_weight * 1.e-9);
        }
        const auto scan_cal = p.reset_weights(chunk, beam.calib, "detector");
        EXPECT_EQ(scan_cal.apt.at("flag")(0), 1.0);
        EXPECT_TRUE(chunk.flags.data.col(0).all());
        EXPECT_EQ(scan_cal.apt.at("flag")(per_network), coincident ? 1.0 : 0.0);
        EXPECT_EQ(chunk.flags.data(feedback_edge, per_network), coincident);
        EXPECT_EQ(chunk.flags.data(registered_edge, per_network), coincident);
        EXPECT_TRUE(chunk.flags.data(gap, per_network));
    }
}

TEST(BeamNativeProcessing, RejectsCrossNetworkPca) {
    Beammap beam;
    Ptc chunk;
    configure(beam, chunk, 1, false);
    const auto before = chunk.scans.data;
    for (const auto *group : {"array", "all"}) {
        beam.ptcproc.cleaner.grouping = {group};
        EXPECT_THROW(beam.ptcproc.run(chunk, chunk, beam.calib, "altaz", "detector"),
                     std::logic_error);
        EXPECT_EQ(chunk.scans.data, before);
    }
}

TEST(BeamNativeProcessing, UnflaggedGapFailsMaskAndWeight) {
    Beammap beam;
    Ptc chunk;
    configure(beam, chunk, 1, false);
    chunk.flags.data(gap, per_network) = false;
    EXPECT_THROW(beam.ptcproc.run(chunk, chunk, beam.calib, "altaz", "detector"),
                 std::logic_error);
    EXPECT_THROW(beam.ptcproc.calc_weights(chunk, beam.calib.apt, beam.telescope),
                 std::logic_error);
    chunk.beam_native_support.reset();
    EXPECT_THROW(beam.ptcproc.run(chunk, chunk, beam.calib, "altaz", "detector"),
                 std::logic_error);
    EXPECT_THROW(beam.ptcproc.calc_weights(chunk, beam.calib.apt, beam.telescope),
                 std::logic_error);
    EXPECT_THROW(engine_utils::detector_sample_pointing(chunk, beam.calib.apt, 0, "altaz", "detector"),
                 std::logic_error);
    beam.calib.apt.erase(independent_beam::excluded);
    EXPECT_NO_THROW(engine_utils::detector_sample_pointing(chunk, beam.calib.apt, 0, "altaz", "detector"));
}

TEST(BeamNativeProcessing, RejectsUnqualifiedWeightCorrelations) {
    Beammap beam;
    Ptc chunk;
    configure(beam, chunk, 1, false);
    auto &p = beam.ptcproc;
    p.weight_corr_penalty.enabled = true;
    EXPECT_THROW(p.calc_weights(chunk, beam.calib.apt, beam.telescope), std::logic_error);
    p.weight_corr_penalty.enabled = false;
    p.weight_validation.enabled = p.weight_validation.atmospheric_correlation_enabled = true;
    for (const auto *group : {"array", "all"}) {
        p.weight_validation.atmospheric_grouping = group;
        EXPECT_THROW(p.accumulate_weight_validation_atmosphere(chunk, beam.calib.apt), std::logic_error);
    }
}

}  // namespace beam_processing_ptc_test
}  // namespace
