namespace {

TEST(BeamPointingOffset, ExplicitCentersDistinguishUnknownFromOrigin) {
    using namespace beam_processing_ptc_test;
    for(int direction:{-1,1}) {
        Beammap beam;
        Ptc c;
        auto expected=configure(beam,c,direction,false,samples,.016384);
        auto &p=beam.ptcproc;
        p.configure_beam_source_protection(true, bool(c.beam_native_support));
        auto mask=[&] {return p.mask_region(c,beam.calib,"altaz","detector",samples,2*per_network,0);};
        EXPECT_TRUE((mask().array()==expected.array()).all());
        p.fruit_loops_source_valid.setZero();
        auto fixed=mask();
        EXPECT_TRUE(fixed(registered_edge,0));
        EXPECT_FALSE(fixed(feedback_edge,0));
        beam.calib.apt.erase(independent_beam::center_az);
        beam.calib.apt.erase(independent_beam::center_el);
        const auto unknown=mask();
        EXPECT_TRUE((unknown.array()==c.flags.data.array()).all());
        p.configure_beam_source_protection(false, true);
        EXPECT_FALSE(p.explicit_detector_centers);
        p.configure_beam_source_protection(true, false);
        EXPECT_FALSE(p.explicit_detector_centers);
        const auto historical=mask();
        EXPECT_GT(historical.count(),unknown.count());
        p.configure_beam_source_protection(true, bool(c.beam_native_support));
        p.fruit_loops_source_valid.setOnes();
        p.fruit_loops_source_lon.setZero();
        EXPECT_TRUE((mask().array()==historical.array()).all());
    }
}

TEST(BeamPointingOffset, ForwardSlewProjectsShiftedNativeSamples) {
    // 100 arcsec/s at 0.1 arcsec/pixel. Two detector samples are 16.384 ms.
    // Phases -2/+3 ms map to +14/+19 pixels, the next NW0 occurrence to +23.
    const auto offset = independent_beam::parse_pointing_lookup_offset_sec("16384");
    beam_time_test::exercise(+1, false, 122.0703125, 23, offset, 14, 19);
}

TEST(BeamPointingOffset, ReverseSlewProjectsShiftedNativeSamples) {
    const auto offset = independent_beam::parse_pointing_lookup_offset_sec("16384");
    beam_time_test::exercise(-1, false, 122.0703125, 23, offset, 14, 19);
}

TEST(BeamPointingOffset, AcceptsOnlyZeroOrTrialOffset) {
    using independent_beam::parse_pointing_lookup_offset_sec;
    EXPECT_DOUBLE_EQ(parse_pointing_lookup_offset_sec(nullptr), 0.);
    EXPECT_DOUBLE_EQ(parse_pointing_lookup_offset_sec("0"), 0.);
    EXPECT_DOUBLE_EQ(parse_pointing_lookup_offset_sec("16384"), .016384);
    for (const char *invalid : {"", "-16384", "16.384", "16384ms", "NaN"})
        EXPECT_THROW(parse_pointing_lookup_offset_sec(invalid), std::invalid_argument);
}

TEST(BeamPointingOffset, ShiftedLookupRespectsTrajectoryAndPointingOffsetSupport) {
    Beammap beam;
    TCData<TCDataKind::PTC,Eigen::MatrixXd> chunk;
    beam_processing_test::setup(beam, chunk, 6);

    independent_beam::Inputs packet{};
    packet.networks[0] = independent_beam::Network{{{100,0,0,1,0,0}},1};
    packet.networks[1] = independent_beam::Network{{{101,1,0,1,0,0}},1};
    engine::Telescope telescope;
    beam_time_test::set_raw_trajectory(telescope, +1, 122.0703125);
    const auto epoch = beam_time_test::epoch;

    // The trajectory ends at +40 ms. Offsets changing at 100 arcsec/s have
    // narrower support (-10 to +25 ms), also expressed in telescope time.
    const auto limits = beam_time_test::unix_times({-.010, .025});
    for (bool variable_offsets : {false, true}) {
        SCOPED_TRACE(variable_offsets);
        citlali::pipeline::NativePointingOffsetsArcsec offsets;
        for (const auto *axis : {"az", "alt"})
            offsets[axis] = Eigen::VectorXd::Zero(variable_offsets ? 2 : 1);
        if (variable_offsets) offsets["az"] = (limits.array() - epoch) * 100.;
        independent_beam::BeamObservationTiming timing{
            137758, citlali::pipeline::RawTelescopeTrajectory{telescope.tel_data},
            citlali::pipeline::NativePointingOffsetModel{offsets, limits},
            {0, 1}, 0, 2, .016384};
        independent_beam::BeamScanSupport support{timing, packet, beam.calib, 4};
        ASSERT_TRUE(support.assign(timing, 0, 0, 2, epoch + .002, epoch));
        EXPECT_EQ(support.assign(timing, 0, 1, 3, epoch + .010, epoch + .008), !variable_offsets);
        EXPECT_FALSE(support.assign(timing, 0, 2, 4, epoch + .027, epoch + .025));
        support.evaluate(timing);
        auto samples = support.inner(0, 4);
        const auto &first = samples->sample(0, 0);
        EXPECT_DOUBLE_EQ(samples->pointing_lookup_offset_sec(), .016384);
        EXPECT_DOUBLE_EQ(first.unix_sec, epoch + .002);
        EXPECT_DOUBLE_EQ(first.residual_sec, first.unix_sec - epoch);
        EXPECT_NEAR(first.az_rad * RAD_TO_ASEC, (variable_offsets ? 200. : 100.) * .018384, 1.e-4);
        const auto &outside = samples->sample(0, 2);
        EXPECT_EQ(outside.association, independent_beam::BeamAssociation::outside_pointing);
        EXPECT_EQ(outside.native_row, 4);
        EXPECT_DOUBLE_EQ(outside.unix_sec, epoch + .027);
        EXPECT_TRUE(std::isnan(outside.az_rad));
        EXPECT_EQ(samples->sample(0, 3).association, independent_beam::BeamAssociation::missing);
        EXPECT_TRUE(std::isnan(samples->sample(0, 3).unix_sec));
    }
}

TEST(BeamPointingOffset, DetectorTodRecordsShiftAndUnmodifiedNativeClock) {
    beam_export_time_test::check_detector_tod(false, .016384);
}

TEST(BeamPointingOffset, FruitSubtractsAndRestoresAtShiftedCrossings) {
    for (int direction : {-1, +1})
        beam_fruit_time_test::check_transfer(direction, false, .016384);
}

TEST(BeamPointingOffset, ReferenceUsesOnlyOwnNetworkAndOffSourceSamples) {
    using namespace beam_processing_ptc_test;
    using namespace citlali::pipeline;
    for(int direction:{-1,1}) {
        Beammap beam;
        Ptc c;
        const auto masked=configure(beam,c,direction,false,samples,.016384);
        beam.ptcproc.configure_beam_source_protection(true, true);
        auto learn=[&] {
            BeamNoiseTrial trial;
            trial.treatment=beam_treatment("weighting");
            trial.learn(beam.ptcproc,c,beam.calib.apt,true);
            return trial;
        };
        auto before=learn();
        ASSERT_TRUE(before.reference.at(0));
        for(int d=0;d<2*per_network;++d)for(int t=0;t<samples;++t)
            if(masked(t,d) || d>=per_network)c.scans.data(t,d)=1.e6;
        auto after=learn();
        for(int d=0;d<per_network;++d)EXPECT_EQ(before.reference.at(d),after.reference.at(d));
        EXPECT_FALSE(after.reference.at(per_network));
        Eigen::VectorXd w=Eigen::VectorXd::Ones(2*per_network);
        const double ceiling=1. / *before.reference.at(0);
        w(0)=ceiling*2;
        w(1)=0.;
        after.limit(w);
        EXPECT_DOUBLE_EQ(w(0),ceiling);
        EXPECT_EQ(w(1),0.);
        EXPECT_EQ(w(per_network),1.);
        EXPECT_EQ(after.networks.at(1).unavailable,static_cast<std::size_t>(per_network));
        EXPECT_THROW(beam_treatment("both"),std::invalid_argument);
    }
}

TEST(BeamPointingOffset, PcaAndFullWeightExcludeShiftedDisk) {
    using namespace beam_processing_ptc_test;
    for (int direction : {-1, +1}) {
        Beammap beam;
        Ptc chunk;
        const auto expected = configure(beam, chunk, direction, false, samples, .016384);
        ASSERT_TRUE(expected(feedback_edge, 0));    // Without the delay, this row is outside.
        ASSERT_TRUE(expected(registered_edge, 0));
        auto &p = beam.ptcproc;
        Ptc weighted = chunk;
        weighted.scans.data(feedback_edge, 0) = 1.e5;
        weighted.scans.data(registered_edge, 0) = -1.e5;
        Ptc hand_masked = weighted;
        hand_masked.flags.data = expected;
        p.source_mask_radius_arcsec = p.mask_radius_arcsec = 0.;
        p.calc_weights(hand_masked, beam.calib.apt, beam.telescope);
        p.source_mask_radius_arcsec = p.mask_radius_arcsec = 15.;
        p.calc_weights(weighted, beam.calib.apt, beam.telescope);
        EXPECT_LT((weighted.weights.data - hand_masked.weights.data).cwiseAbs().maxCoeff(), 1.e-9);
        p.run(chunk, chunk, beam.calib, "altaz", "detector");
        auto mean = p.snapshot_mean_realization_summary(chunk.index.data);
        ASSERT_TRUE(mean.has_value());
        EXPECT_EQ(mean->mask_digest, timestream::ptc_realization_matrix_digest(expected));
    }
}

}  // namespace
