namespace {
namespace beam_processing_cycle_test {
namespace pt = beam_processing_ptc_test;
constexpr int rows = 512;
constexpr int columns = 2 * pt::per_network;
constexpr int detector_flag_row = 277;

// Integer-pixel template and its exact linear interpolation along Az.
double pixel_model(int az, bool kernel) {
    const double triangle = std::max(0, 10 - std::abs(az - 142));
    return kernel ? triangle * std::cos(2.0 * pi * 11.0268 * az / 100.) : triangle;
}

double injected_model(int row, int det, bool kernel) {
    const double phase = det < pt::per_network ? -0.002 : 0.003;
    const double az = 100.0 * (row / pt::cadence + phase);
    const int left = static_cast<int>(std::floor(az));
    const double frac = az - left;
    return (1.0 - frac) * pixel_model(left, kernel) + frac * pixel_model(left + 1, kernel);
}

void prepare(Beammap &beam, bool source, bool change_flagged_data) {
    beam.ptcs0.resize(1);
    auto &saved = beam.ptcs0.front();
    pt::configure(beam, saved, 1, false, rows);
    auto &p = beam.ptcproc;
    p.lower_inv_var_factor = p.upper_inv_var_factor = 0.;
    p.fruit_mode = "upper";
    p.fruit_loops_flux = Eigen::VectorXd::Constant(1, 1.e-8);
    beam.calib.arrays.setZero(1);
    beam.calib_scans0 = {beam.calib};
    auto &map_config = citlali::pipeline::mapmaking_config(beam);
    map_config.enabled = true;
    map_config.method = citlali::config::MapMethod::naive;
    map_config.grouping = citlali::config::MapGrouping::detector;
    auto &beam_config = citlali::pipeline::beammap_config(beam);
    beam_config.rfi_mask.enabled = false;
    beam_config.detector_weighting_mode = citlali::config::BeammapDetectorWeightingMode::ptc_after_iter0;
    citlali::pipeline::fruit_loops_config(beam).enabled = true;
    citlali::pipeline::configure_fruit_loop_interpolation_mode(beam, map_config.method, beam.logger);

    auto &raw = citlali::pipeline::raw_time_chunk_config(beam);
    raw.downsample.enabled = false;
    auto &audit = raw.line_audit;
    audit.enabled = audit.ptc_model_protected_enabled = audit.ptc_require_model_subtracted = true;
    audit.ptc_apply_shared_notches = audit.ptc_apply_fixed_notches = audit.fixed_notch_enabled = true;
    audit.ptc_apply_detector_notches = false;
    audit.ptc_apply_iterations = 1;
    audit.ptc_line_min_hz = 1.;
    audit.ptc_line_max_hz = 30.;
    auto &rtc = beam.rtcproc;
    rtc.logger = science_map_test_logger();
    rtc.run_kernel = true;
    rtc.line_audit.enabled = rtc.line_audit.fixed_notch_enabled = true;
    rtc.line_audit.fixed_notch_freqs_hz = {11.0268, 25.1532, 29.55, 33.2889};
    rtc.line_audit.fixed_notch_widths_hz = {0.75, 1.0, 0.9, 0.25};
    rtc.line_audit.apply_min_support_networks = 3;
    rtc.line_audit.min_det_for_network = 16;
    auto &guard = raw.filter.edge_guard;
    guard.enabled = guard.apply_dynamic_notch = true;
    guard.min_samples = guard.max_samples = 32;
    rtc.filter_edge_guard.enabled = true;
    rtc.filter_edge_guard.mode = "flag";

    beam.diagnostics.write_evals = false;
    for (const auto *key : {"rms", "median", "stddev", "flagged_frac", "weights"})
        beam.diagnostics.stats[key].setZero(columns, 1);
    auto &map = beam.omb;
    map.map_grouping = "detector";
    map.n_rows = 3;
    map.n_cols = 1025;
    map.pixel_size_rad = ASEC_TO_RAD;
    saved.flags.data(detector_flag_row, 1) = true;
    for (int det = 0; det < columns; ++det) {
        Eigen::MatrixXd signal(map.n_rows, map.n_cols), kernel(map.n_rows, map.n_cols);
        for (int col = 0; col < map.n_cols; ++col) {
            const int az = col - int(map.n_cols / 2);
            signal.col(col).setConstant(source ? pixel_model(az, false) : 0.);
            kernel.col(col).setConstant(source ? pixel_model(az, true) : 0.);
        }
        map.signal.push_back(std::move(signal));
        map.kernel.push_back(std::move(kernel));
        for (int row = 0; row < rows; ++row) {
            const double noise = 0.15 * std::sin((.19 + .012 * det) * row);
            const double tone = std::sin(2.*pi * 11.0268 * row / pt::cadence + .2 * det);
            saved.scans.data(row, det) += noise + tone;
            saved.kernel.data(row, det) = noise + 0.1 * tone;
            if (saved.flags.data(row, det)) {
                saved.scans.data(row, det) = change_flagged_data ? 1.e6 : 0.;
                saved.kernel.data(row, det) = change_flagged_data ? -1.e6 : 0.;
            } else if (source) {
                saved.scans.data(row, det) += injected_model(row, det, false);
                saved.kernel.data(row, det) += injected_model(row, det, true);
            }
        }
    }
}

TEST(BeamNativeProcessing, ConcurrentLineAuditsMatchSerialScans) {
    // Distinct signals prevent a cross-scan summary swap from passing silently.
    constexpr int scans = 6;
    Beammap serial, concurrent;
    for (auto *b : {&serial, &concurrent}) {
        prepare(*b, true, true);
        auto &audit = b->rtcproc.line_audit;
        audit.max_det = 0;
        audit.min_det_for_network = audit.notch_min_detectors = 3;
        audit.apply_min_support_networks = 2;
        audit.segment_sec = 1.;
        audit.min_segment_sec = 0.5;
        audit.apply_min_common_mode_prominence = 4.;
        audit.apply_min_detector_frac = .5;
        audit.cluster_tol_hz = .55;
        b->current_iter = 2;
        b->prepare_beammap_iteration_state(false, true, false, true);
        for (auto &[key, values] : b->diagnostics.stats) values.setZero(columns, scans);
        b->ptcs.assign(scans, b->ptcs0.front());
        b->calib_scans.assign(scans, b->calib_scans0.front());
        for (int i = 0; i < scans; ++i) {
            auto &c = b->ptcs[i];
            c.index.data = i;
            for (int row = 0; row < rows; ++row) {
                c.scans.data.row(row).array() +=
                    12. * std::sin(2.*pi*(14.+i)*row/pt::cadence);
            }
        }
    }
    const auto lock = std::make_shared<std::mutex>();
    const auto run = [&](Beammap &b, int i) {
        b.process_beammap_ptc_scan(i, false, true, true, lock);
    };
    for (int i = 0; i < scans; ++i) run(serial, i);
    std::vector<std::future<void>> jobs;
    for (int i = 0; i < scans; ++i)
        jobs.emplace_back(std::async(std::launch::async, run, std::ref(concurrent), i));
    for (auto &job : jobs) job.get();
    for (int i = 0; i < scans; ++i) {
        SCOPED_TRACE(i);
        const auto &a = serial.ptcs[i], &b = concurrent.ptcs[i];
        EXPECT_TRUE(a.scans.data == b.scans.data);
        EXPECT_TRUE(a.kernel.data == b.kernel.data);
        EXPECT_TRUE(a.flags.data == b.flags.data);
        EXPECT_TRUE(a.weights.data == b.weights.data);
        EXPECT_TRUE(b.flags.data(pt::gap, pt::per_network));
        const auto expected = serial.rtcproc.snapshot_notch_operator_summary(i);
        const auto actual = concurrent.rtcproc.snapshot_notch_operator_summary(i);
        ASSERT_EQ(expected.size(), actual.size());
        EXPECT_TRUE(std::any_of(actual.begin(), actual.end(), [i](const auto &n) {
            return n.stage == "line_audit_shared_post" &&
                   std::abs(n.center_hz - (14.+i)) < .6;
        }));
        for (size_t j = 0; j < actual.size(); ++j) {
            EXPECT_EQ(expected[j].stage, actual[j].stage);
            EXPECT_EQ(expected[j].center_hz, actual[j].center_hz);
            EXPECT_EQ(expected[j].width_hz, actual[j].width_hz);
        }
    }
}

TEST(BeamNativeProcessing, CleaningOwnsOneSummaryPerScan) {
    Beammap b;
    prepare(b, true, false);
    b.current_iter = 2;
    b.omb.parallel_policy = "seq";
    b.prepare_beammap_iteration_state(false, true, false, true);
    b.scan_in_vec = {0};
    b.scan_out_vec.resize(1);
    citlali::pipeline::StageProfileCollector profile;
    b.ptcs.front().index.data = 1;
    EXPECT_THROW(b.run_beammap_ptc_cleaning_pass(false, true, true, profile),
                 std::logic_error);
    EXPECT_TRUE(b.rtcproc.snapshot_notch_operator_summary(1).empty());
    b.ptcs.front().index.data = 0;
    b.run_beammap_ptc_cleaning_pass(false, true, true, profile);
    EXPECT_FALSE(b.rtcproc.snapshot_notch_operator_summary(0).empty());
    EXPECT_TRUE(b.ptcs.front().flags.data(pt::gap, pt::per_network));
}

TEST(BeamNativeProcessing, FrozenMapsKeepLiveFeedbackWithoutOldSnapshots) {
    Beammap b;
    prepare(b, true, false);
    citlali::pipeline::beammap_config(b).iteration.tolerance = .03;
    b.omb.weight = b.omb.signal;
    b.converged.setConstant(columns, false);
    b.prepare_beammap_iteration_state(false, true, false, true);
    ASSERT_EQ(b.omb_copy.signal.size(), columns);
    EXPECT_GT(b.omb_copy.signal[1].size(), 0);
    b.converged(1) = true;
    const auto model = b.omb.signal[1];
    b.omb.signal[0].array() += 3.;
    b.omb.weight[0].array() += 2.;
    b.prepare_beammap_iteration_state(false, true, false, true);
    EXPECT_EQ(b.omb_copy.signal[1].size(), 0);
    EXPECT_EQ(b.omb_copy.weight[1].size(), 0);
    EXPECT_TRUE(b.omb.signal[1] == model);
    EXPECT_TRUE(b.omb.weight[1] == model);
    EXPECT_TRUE(b.omb_copy.signal[0] == b.omb.signal[0]);
    EXPECT_TRUE(b.omb_copy.weight[0] == b.omb.weight[0]);
}

TEST(BeamNativeProcessing, SavedMeasurementPassesProtectInjectedModelAcrossNotches) {
    Beammap blank, beam, sentinel;
    prepare(blank, false, false);
    prepare(beam, true, false);
    prepare(sentinel, true, true);
    const auto lock = std::make_shared<std::mutex>();
    for (int pass = 1; pass <= 2; ++pass) {
        SCOPED_TRACE(::testing::Message() << "measurement=" << pass);
        for (auto *b : {&blank, &beam, &sentinel}) {
            b->current_iter = pass;
            b->prepare_beammap_iteration_state(pass == 1, true, pass == 1, true);
            EXPECT_EQ(b->ptcproc.fruit_loops_kernel_feedback_enabled, pass == 2);
            ASSERT_EQ(b->ptcs.front().beam_native_support, b->ptcs0.front().beam_native_support);
            b->process_beammap_ptc_scan(0, false, true, true, lock);
            const auto &done = b->ptcs.front();
            ASSERT_EQ(done.beam_native_support, b->ptcs0.front().beam_native_support);
            ASSERT_TRUE(done.status.tod_filtered);
            EXPECT_EQ(done.status.filter_edge_guard_pre_samples, 32);
            EXPECT_EQ(done.status.filter_edge_guard_post_samples, 32);
            const auto notches = b->rtcproc.snapshot_notch_operator_summary(0);
            for (double f : b->rtcproc.line_audit.fixed_notch_freqs_hz) {
                EXPECT_TRUE(std::any_of(notches.begin(), notches.end(), [f](const auto &n) {
                    return n.center_hz == f && n.zero_phase;
                }));
            }
            EXPECT_EQ(b->ptcproc.snapshot_pca_realization_summary(0).size(), 2u);
            EXPECT_TRUE(done.flags.data(pt::gap, pt::per_network));
            EXPECT_FALSE(done.flags.data(pt::gap - 1, pt::per_network));
            EXPECT_FALSE(done.flags.data(pt::gap + 1, pt::per_network));
            EXPECT_TRUE(done.flags.data(detector_flag_row, 1));
            EXPECT_FALSE(done.flags.data(detector_flag_row, 0));
        }
        const auto &without = blank.ptcs.front();
        const auto &with = beam.ptcs.front();
        const auto &poisoned = sentinel.ptcs.front();
        ASSERT_EQ(with.flags.data, without.flags.data);
        ASSERT_EQ(with.flags.data, poisoned.flags.data);
        ASSERT_TRUE(with.weights.data.isApprox(poisoned.weights.data, 1.e-9));
        ASSERT_TRUE(with.weights.data.isApprox(without.weights.data, 1.e-3));
        double signal_error = 0., kernel_error = 0., gap_leakage = 0., peak = 0.;
        for (int det = 0; det < columns; ++det) for (int row = 0; row < rows; ++row) {
            if (with.flags.data(row, det)) continue;
            const double signal = with.scans.data(row, det) - without.scans.data(row, det);
            const double kernel = with.kernel.data(row, det) - without.kernel.data(row, det);
            signal_error = std::max(signal_error, std::abs(signal - injected_model(row, det, false)));
            kernel_error = std::max(kernel_error, std::abs(kernel - injected_model(row, det, true)));
            gap_leakage = std::max({gap_leakage, std::abs(with.scans.data(row, det) - poisoned.scans.data(row, det)),
                                    std::abs(with.kernel.data(row, det) - poisoned.kernel.data(row, det))});
            peak = std::max(peak, signal);
        }
        EXPECT_GT(peak, 9.);
        EXPECT_LT(signal_error, 1.e-3);
        EXPECT_LT(gap_leakage, 1.e-8);
        if (pass == 1) EXPECT_GT(kernel_error, 1.e-2);
        else EXPECT_LT(kernel_error, 1.e-3);
    }
}

TEST(BeamNativeProcessing, SelectedSharedNotchPreservesNetworkGap) {
    // Supply a strong, qualifying line summary at the PSD/selection boundary.
    // The production vote, coefficient construction and application then run.
    constexpr double line_hz = 17.;
    Beammap beam;
    pt::Ptc original;
    beam_processing_test::setup(beam, original, rows, 1, 1, pt::gap);
    auto &rtc = beam.rtcproc;
    rtc.run_kernel = true;
    auto &audit = rtc.line_audit;
    audit.enabled = audit.apply_shared_notches = true;
    audit.apply_min_support_networks = 3;
    auto &summaries = rtc.rtc_network_summary_by_scan[original.index.data];
    for (int nw = 0; nw < 2; ++nw) {
        auto &summary = summaries.emplace_back();
        summary.nw = nw;
        auto &line = summary.post_line_audit.shared_candidates.emplace_back();
        line.freq_hz = line_hz;
        line.width_hz = 1.;
        line.detector_frac = 1.;
        line.common_mode_prominence = 200.;
        line.notch_score = 200.;
        line.recommend_notch = true;
        for (int row = 0; row < rows; ++row) {
            const double phase = nw == 0 ? -0.002 : 0.003;
            const double t = row / pt::cadence + phase;
            original.scans.data(row, nw) = std::sin(2.*pi * line_hz * t);
            original.kernel.data(row, nw) = std::cos(2.*pi * line_hz * t);
        }
    }
    auto clean = original;
    auto poison = original;
    poison.scans.data(pt::gap, 1) = 5.e5;
    poison.kernel.data(pt::gap, 1) = -5.e5;
    for (auto *chunk : {&clean, &poison})
        ASSERT_EQ(rtc.apply_rtc_line_audit_shared_notches(*chunk, pt::cadence, audit, true), 1);
    const auto &realized = rtc.rtc_network_summary_by_scan.at(original.index.data);
    for (const auto &summary : realized) {
        const auto &line = summary.post_line_audit.shared_candidates.front();
        EXPECT_TRUE(line.applied_notch);
        EXPECT_EQ(line.applied_support_network_count, 2);
    }
    EXPECT_EQ(clean.flags.data, original.flags.data);
    for (int nw = 0; nw < 2; ++nw) {
        for (int row = 0; row < rows; ++row) {
            if (original.flags.data(row,nw)) continue;
            EXPECT_NEAR(clean.scans.data(row,nw), poison.scans.data(row,nw), 1.e-10);
            EXPECT_NEAR(clean.kernel.data(row,nw), poison.kernel.data(row,nw), 1.e-10);
        }
        // Well inside both network segments; a skipped filter leaves unit amplitude.
        EXPECT_LT(clean.scans.data.block(70, nw, 80, 1).cwiseAbs().maxCoeff(), .3);
        EXPECT_LT(clean.kernel.data.block(70, nw, 80, 1).cwiseAbs().maxCoeff(), .3);
    }
}

}  // namespace beam_processing_cycle_test
}  // namespace
