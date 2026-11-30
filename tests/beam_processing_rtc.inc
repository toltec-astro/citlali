#include <random>

// Each case drives the same RTC dispatch used for the initial stream and
// for rebuilding the stream during later BEAM passes.
namespace beam_rtc_processing_test {
using Rtc = TCData<TCDataKind::RTC, Eigen::MatrixXd>;
using Ptc = TCData<TCDataKind::PTC, Eigen::MatrixXd>;

void configure(Beammap &beam) {
    auto &proc = beam.rtcproc;
    proc.run_timestream = true;
    proc.run_pointing = proc.run_fruit_loops = proc.run_tod_output = false;
    proc.run_polarization = proc.run_kernel = proc.run_despike = false;
    proc.run_tod_filter = proc.run_tod_notch = proc.run_tod_iir_highpass = false;
    proc.run_downsample = proc.run_calibrate = proc.run_extinction = false;
    proc.filter_edge_guard.enabled = proc.line_audit.enabled = false;
    proc.altaz_destripe.enabled = proc.network_step_mask.enabled = false;
    proc.impulsive_coincidence.enabled = proc.coherent_iq_mode_observer_enabled = false;
}

void process(Beammap &beam, Rtc &in, Ptc &out) {
    out.map_indices.data = beam.rtcproc.run(in, out, beam.calib, beam.telescope,
                                            beam_time_test::pixel_rad, "detector");
}

TEST(BeamNativeProcessing, AiryKernelTracksNativeCrossingOnBothSlews) {
    for (const int direction : {-1,1}) {
        Beammap beam;
        Rtc in;
        constexpr int row = 6, rows = 15, gap = 9;
        beam_processing_test::setup(beam,in,rows,1,direction,gap);
        configure(beam);
        auto &proc = beam.rtcproc;
        proc.run_kernel = true;
        proc.kernel.type = "airy";
        proc.kernel.map_grouping = "detector";
        proc.kernel.fwhm_rad = 0.5 * ASEC_TO_RAD;
        const double center = direction * 100.0 *
            (row * beam_processing_test::period_sec - 0.002) * ASEC_TO_RAD;
        proc.kernel.set_source_centers(Eigen::Vector2d::Zero(),
                                       Eigen::Vector2d::Constant(center),
                                       Eigen::Vector2i::Ones());
        Ptc out;
        process(beam,in,out);
        ASSERT_TRUE(out.status.kernel_generated);
        ASSERT_TRUE(out.flags.data(gap,1));
        EXPECT_DOUBLE_EQ(out.kernel.data(gap,1),0.0);
        for (int nw = 0; nw < 2; ++nw) {
            const double offset = direction * 100.0 * (row * beam_processing_test::period_sec +
                                  (nw == 0 ? -0.002 : 0.003)) * ASEC_TO_RAD;
            const double x = pi * 1.028 * std::abs(offset-center) / proc.kernel.fwhm_rad;
            const double expected = x < 1e-12 ? 1.0 :
                std::pow(2.0 * boost::math::cyl_bessel_j(1,x) / x, 2);
            EXPECT_NEAR(out.kernel.data(row,nw), expected, 1e-4);
        }
        EXPECT_GT(out.kernel.data(row,0) - out.kernel.data(row,1),0.8);
    }
}

TEST(BeamNativeProcessing, CenteredFirPreservesNetworkClockAndFlagsOnlyTouchedCrossings) {
    constexpr int rows = 230, gap = 105, second = 178, half = 32;
    Beammap beam;
    Rtc in;
    beam_processing_test::setup(beam,in,rows,1,1,gap);
    configure(beam);
    auto &proc = beam.rtcproc;
    proc.run_tod_filter = true;
    proc.filter.a_gibbs = 50.0;
    proc.filter.freq_low_Hz = 0.0;
    proc.filter.freq_high_Hz = 30.0;
    proc.filter.n_terms = half;
    proc.filter.make_filter(beam_processing_test::rate_hz);
    proc.filter_edge_guard.enabled = true;
    proc.filter_edge_guard.mode = "flag";
    proc.filter_edge_guard.min_samples = proc.filter_edge_guard.max_samples = half;
    proc.configure_filter_edge_guard(beam_processing_test::rate_hz);
    beam.calib.apt["responsivity"] = Eigen::Vector2d::Ones();
    in.scans.data(gap,0) = 1.0;
    in.scans.data(second,1) = 1.0;
    Ptc out;
    process(beam,in,out);
    ASSERT_TRUE(out.status.tod_filtered);
    ASSERT_TRUE(out.status.filter_edge_guarded);
    ASSERT_TRUE(out.beam_native_support);
    for (int i = 0; i < rows; ++i) {
        const bool edge = i < half || i >= rows-half;
        EXPECT_EQ(out.flags.data(i,0),edge) << "row " << i;
        EXPECT_EQ(out.flags.data(i,1),edge || std::abs(i-gap) <= half) << "row " << i;
    }
    for (const auto &[nw, row] : {std::pair{0,gap}, std::pair{1,second}}) {
        const auto &sample = out.beam_native_support->sample(nw,row);
        const double tick = beam_time_test::epoch + row * beam_processing_test::period_sec;
        const double time = tick + (nw == 0 ? -0.002 : 0.003);
        EXPECT_DOUBLE_EQ(sample.unix_sec,time);
        EXPECT_EQ(sample.native_row,nw == 1 ? row-1 : row);
        EXPECT_NEAR(sample.az_rad,(time-beam_time_test::epoch)*100*ASEC_TO_RAD,1e-12);
        // Center tap of the symmetric 30 Hz low-pass FIR at 122.0703125 Hz.
        EXPECT_NEAR(out.scans.data(row,nw),60.0/beam_processing_test::rate_hz,1e-12);
        EXPECT_LT(out.scans.data(row-1,nw),out.scans.data(row,nw));
        EXPECT_NEAR(out.scans.data(row-1,nw),out.scans.data(row+1,nw),1e-12);
    }
    EXPECT_EQ(out.beam_native_support->sample(1,gap).association,
              independent_beam::BeamAssociation::missing);
}

TEST(BeamNativeProcessing, ExtinctionUsesNativeCorrectedElevationAndExcludesGapFromMean) {
    Beammap beam;
    Rtc in;
    constexpr int rows = 16, gap = 12;
    constexpr double tau = 0.15;
    constexpr double factor_tolerance = 1e-11;
    constexpr int comparison_row = 3;
    Eigen::Vector2d expected_factors = Eigen::Vector2d::Zero();
    beam_processing_test::setup(beam,in,rows,1,1,gap,false,[](engine::Telescope &tel) {
        auto &raw = tel.tel_data;
        raw.at("TelElAct") = 0.80 + 0.3 * (raw.at("TelTime").array() - beam_time_test::epoch);
        raw.at("TelElCor").setConstant(0.03);
    });
    configure(beam);
    auto &proc = beam.rtcproc;
    proc.run_extinction = true;
    beam.telescope.tau_225_GHz = tau;
    proc.calibration.setup(tau);
    in.scans.data.setOnes();
    in.scans.data(gap,1) = 0.0;
    Ptc out;
    process(beam,in,out);
    ASSERT_TRUE(out.status.extinction_corrected);
    ASSERT_TRUE(out.flags.data(gap,1));
    EXPECT_FALSE(out.flags.data(gap,0));
    EXPECT_DOUBLE_EQ(out.scans.data(gap,1),0.);
    for (int nw = 0; nw < 2; ++nw) {
        double sum = 0;
        int count = 0;
        for (int i = 0; i < rows; ++i) {
            if (nw == 1 && i == gap) continue;
            // Encoder motion and correction are imposed in the
            // fixture. Use the hardware phase and the timestamp precision
            // separately from the production support or its stored elevation.
            const double tick = beam_time_test::epoch + i * beam_processing_test::period_sec;
            const double sec = tick + (nw == 0 ? -0.002 : 0.003) - beam_time_test::epoch;
            Eigen::VectorXd el = Eigen::VectorXd::Constant(1,0.77+0.3*sec);
            const double factor = std::exp(proc.calibration.calc_tau(el,tau).at(0)(0));
            EXPECT_NEAR(out.scans.data(i,nw), factor, factor_tolerance);
            if (i == comparison_row) expected_factors(nw) = factor;
            sum += factor;
            ++count;
        }
        EXPECT_NEAR(out.fcf.data(nw), sum/count, factor_tolerance);
    }
    // The two imposed phases must be resolvable at this fixture's numerical
    // precision. The opacity model determines the sign and size of the split.
    const double expected_split = expected_factors(0) - expected_factors(1);
    ASSERT_GT(std::abs(expected_split), 100. * factor_tolerance);
    EXPECT_NEAR(out.scans.data(comparison_row,0) - out.scans.data(comparison_row,1),
                expected_split, 2. * factor_tolerance);
}

TEST(BeamNativeProcessing, SharedLineSpectrumUsesEachNetworkClock) {
    constexpr int rows = 1024, gap = 512, per_nw = 4, window = 128, bin = 16;
    constexpr double drift = 5.e-7;
    Beammap beam;
    Ptc in;
    beam_processing_test::setup(beam,in,rows,per_nw,1,gap,false,{},
        [](int nw,int i) { return (nw ? -1. : 1.) * drift * i; });
    configure(beam);
    auto &proc = beam.rtcproc;
    auto &audit = proc.line_audit;
    audit.enabled = true;
    audit.fixed_notch_enabled = false;
    audit.min_det_for_network = 4;
    audit.segment_sec = audit.min_segment_sec = window * beam_processing_test::period_sec;
    audit.min_windows = 1;
    audit.line_min_hz = 8.;
    audit.line_max_hz = 25.;
    audit.max_peaks_per_detector = 1;
    audit.prominence_thresh = audit.cm_prominence_thresh = 5.;
    audit.notch_min_detectors = 4;
    // Make both shared storage timestamps give the wrong 80 Hz spacing.
    // Native UTC has independently imposed, opposite frequency drift on NW0/1.
    for (const auto *key : {"TelTime","TelUTC"})
        in.tel_data.data[key] = Eigen::VectorXd::LinSpaced(rows,0.,(rows-1)/80.);
    std::mt19937_64 rng(137758);
    std::normal_distribution<double> noise(0.,0.02);
    for (int det = 0; det < 2*per_nw; ++det)
        for (int i = 0; i < rows; ++i)
            in.scans.data(i,det) = std::sin(2.*pi*bin*i/window + 0.04*det)+noise(rng);
    proc.capture_rtc_line_audit(in,beam.calib,0,rows,audit,true);
    const auto result = proc.snapshot_network_diag_summary(0);
    ASSERT_EQ(result.size(),2U);
    for (const auto &net : result) {
        ASSERT_TRUE(net.nw == 0 || net.nw == 1);
        const auto &line = net.post_line_audit;
        EXPECT_EQ(line.shared_detector_count,per_nw);
        const double period = beam_processing_test::period_sec + (net.nw == 0 ? drift : -drift);
        EXPECT_NEAR(line.shared_freq_hz,bin/(window*period),2.e-6);
    }
}

TEST(BeamNativeProcessing, AltAzCleanerRemovesNativeTemplateWithoutBridgingGap) {
    constexpr int rows = 80, gap = 38;
    Beammap beam;
    Rtc in;
    // Multiple independent frequencies keep the encoder, velocity, UTC and
    // constant columns distinguishable and expose a common-clock fallback.
    const auto az = [](double t) { return 1.0+0.02*std::sin(59*t)+0.006*std::cos(211*t); };
    const auto el = [](double t) { return 0.8+0.04*std::cos(81*t)+0.007*std::sin(109*t); };
    const auto phase_adjust = [](int nw,int i) { return 0.00055*std::sin(1.09*i+nw); };
    const auto epoch = beam_time_test::epoch;
    const auto dt = beam_processing_test::period_sec;
    const auto tick = [&](int i) { return epoch + i*dt; };
    beam_processing_test::setup(beam,in,rows,1,1,gap,false,[&](engine::Telescope &tel) {
        auto &raw = tel.tel_data;
        for (Eigen::Index i = 0; i < raw.at("TelTime").size(); ++i) {
            const double t = raw.at("TelTime")(i)-epoch;
            raw.at("TelAzAct")(i) = az(t);
            raw.at("TelElAct")(i) = el(t);
            raw.at("TelAzCor")(i) = 0.001*std::cos(27*t);
            raw.at("TelElCor")(i) = 0.003*std::sin(39*t);
        }
    },phase_adjust);
    configure(beam);
    beam.rtcproc.altaz_destripe.enabled = true;
    beam.rtcproc.altaz_destripe.min_samples = 32;
    for (int nw = 0; nw < 2; ++nw) {
        Eigen::VectorXd times(rows), corr_az(rows), corr_el(rows);
        for (int i = 0; i < rows; ++i) {
            times(i) = tick(i)+(nw == 0 ? -0.002 : 0.003)+phase_adjust(nw,i);
            const int lo = times(i) < tick(i) ? i-1 : i;
            const double l = tick(lo)-epoch, r = tick(lo+1)-epoch;
            const double q = (times(i)-tick(lo))/(r-l);
            const auto corrected_az = [&](double t) { return az(t)-0.001*std::cos(27*t); };
            const auto corrected_el = [&](double t) { return el(t)-0.003*std::sin(39*t); };
            corr_az(i) = (1-q)*corrected_az(l) + q*corrected_az(r);
            corr_el(i) = (1-q)*corrected_el(l) + q*corrected_el(r);
        }
        for (int i = 0; i < rows; ++i) {
            if (nw == 1 && i == gap) continue;
            const int l = (i > 0 && (nw == 0 || i-1 != gap)) ? i-1 : i;
            const int r = (i+1 < rows && (nw == 0 || i+1 != gap)) ? i+1 : i;
            const double da = (corr_az(r)-corr_az(l))/(times(r)-times(l));
            const double de = (corr_el(r)-corr_el(l))/(times(r)-times(l));
            in.scans.data(i,nw) = 4+15*(times(i)-epoch)+90*corr_az(i)-12*corr_el(i)+da+3*de;
        }
    }
    Ptc out;
    process(beam,in,out);
    ASSERT_TRUE(out.flags.data(gap,1));
    EXPECT_FALSE(out.flags.data(gap,0));
    EXPECT_DOUBLE_EQ(out.scans.data(gap,1),0.0);
    for (int nw = 0; nw < 2; ++nw)
        EXPECT_LT(out.scans.data.col(nw).cwiseAbs().maxCoeff(),1e-7) << "network " << nw;
}
} // namespace beam_rtc_processing_test
