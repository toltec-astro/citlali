#include <citlali/core/pipeline/fruit_loop_iteration_policy.h>

namespace {
namespace beam_fruit_time_test {

void check_transfer(int direction, bool coincident, double lookup_sec = 0.) {
    constexpr int rows = 4;
    constexpr int gap = 2;
    Beammap beam;
    beam.ptcs.resize(1);
    auto &ptc = beam.ptcs.front();
    beam_processing_test::setup(beam, ptc, rows, 1, direction, gap, coincident,
                                {}, {}, lookup_sec ? 50. : beam_processing_test::rate_hz, lookup_sec);
    beam.logger = science_map_test_logger();
    beam.ptcproc.logger = beam.logger;
    auto &map_config = citlali::pipeline::mapmaking_config(beam);
    map_config.enabled = true;
    map_config.grouping = citlali::config::MapGrouping::detector;
    auto &fruit = citlali::pipeline::fruit_loops_config(beam);
    fruit.enabled = true;
    citlali::pipeline::configure_fruit_loop_interpolation_mode(
        beam, citlali::config::MapMethod::naive, beam.logger);
    ASSERT_EQ(beam.ptcproc.fruit_loops_interp_mode, "bilinear");
    beam.ptcproc.fruit_mode = "upper";
    beam.ptcproc.fruit_loops_flux = Eigen::VectorXd::Constant(1, 10.05);
    beam.calib.arrays.setZero(1);

    // Linear templates give an independent exact oracle for bilinear sampling
    // at arbitrary subpixel phases. Each detector has its own model identity.
    auto &map = beam.omb;
    map.n_rows = 3;
    map.n_cols = 17;
    map.pixel_size_rad = ASEC_TO_RAD;
    map.map_grouping = "detector";
    for (int det = 0; det < 2; ++det) {
        Eigen::MatrixXd signal(map.n_rows, map.n_cols), kernel(map.n_rows, map.n_cols);
        for (int col = 0; col < map.n_cols; ++col) {
            const double az_arcsec = col - 8;
            signal.col(col).setConstant(10.0 + 3 * det + az_arcsec);
            kernel.col(col).setConstant(7.0 + det - 0.5 * az_arcsec);
        }
        map.signal.push_back(std::move(signal));
        map.kernel.push_back(std::move(kernel));
    }
    ptc.flags.data(1,0) = true;
    ASSERT_TRUE(ptc.flags.data(gap,1));
    const auto flags = ptc.flags.data;
    ptc.scans.data.setConstant(rows,2,24.0);
    ptc.kernel.data.setConstant(rows,2,4.0);
    Eigen::MatrixXd signal_expected = Eigen::MatrixXd::Zero(rows,2);
    Eigen::MatrixXd kernel_expected = Eigen::MatrixXd::Zero(rows,2);
    for (int det = 0; det < 2; ++det) {
        const double phase = coincident ? 0.0 : (det == 0 ? -0.002 : 0.003);
        for (int row = 0; row < rows; ++row) {
            if (flags(row,det)) continue;
            const double az = direction * 100.0 * (row / 122.0703125 + phase + lookup_sec);
            const double signal = 10.0 + 3 * det + az;
            if (signal >= 10.05) signal_expected(row,det) = signal;
            kernel_expected(row,det) = 7.0 + det - 0.5 * az;
        }
    }
    citlali::pipeline::DetectorFruit feedback;
    ASSERT_TRUE(beam.subtract_beammap_model_for_ptc_scan(0,true,feedback));
    EXPECT_LT((ptc.scans.data.array() - 24.0 + signal_expected.array()).abs().maxCoeff(), 1e-4);
    EXPECT_LT((ptc.kernel.data.array() - 4.0 + kernel_expected.array()).abs().maxCoeff(), 1e-4);
    EXPECT_EQ(beam.ptcproc.current_fruit_loop_feedback_samples(), rows*2 - 2);

    // A new known residual ensures the restore assertion does not pass by
    // cancelling the same wrong projection on subtraction and addition.
    ptc.scans.data.setConstant(-3.0);
    ptc.kernel.data.setConstant(2.0);
    // Reprojection from these changed buffers would restore the wrong model.
    for(auto &plane:map.signal)plane.setZero();
    for(auto &plane:map.kernel)plane.setZero();
    beam.restore_beammap_model_for_ptc_scan(0,true,feedback);
    EXPECT_LT((ptc.scans.data.array() + 3.0 - signal_expected.array()).abs().maxCoeff(), 1e-4);
    EXPECT_LT((ptc.kernel.data.array() - 2.0 - kernel_expected.array()).abs().maxCoeff(), 1e-4);
    EXPECT_EQ(ptc.flags.data, flags);

    EXPECT_THROW(beam.restore_beammap_model_for_ptc_scan(0,true,feedback),std::logic_error);
    // Reject competing untyped coordinates even when clock phases agree.
    citlali::pipeline::DetectorFruit competing;
    ASSERT_TRUE(beam.subtract_beammap_model_for_ptc_scan(0,true,competing));
    ptc.pointing.data["lat"] = Eigen::MatrixXd::Zero(rows,2);
    ptc.pointing.data["lon"] = Eigen::MatrixXd::Zero(rows,2);
    EXPECT_THROW(beam.restore_beammap_model_for_ptc_scan(0,true,competing), std::logic_error);
}

TEST(BeamNativeProcessing, FeedbackDoesNotRestoreNewlyFlaggedOrForeignSamples) {
    Beammap beam;
    beam_processing_ptc_test::Ptc chunk;
    beam_processing_test::setup(beam,chunk,4,1,1,2,false);
    chunk.scans.data.setConstant(4,2,10.);
    citlali::pipeline::DetectorFruit feedback;
    feedback.begin(chunk,false);
    feedback.project(0,0,3.,false);
    feedback.project(1,0,2.,false);
    feedback.apply(chunk,false);
    auto copy=chunk;
    EXPECT_THROW(feedback.apply(copy,true),std::logic_error);
    chunk.flags.data(0,0)=true;
    feedback.apply(chunk,true);
    EXPECT_EQ(chunk.scans.data(0,0),7.);
    EXPECT_EQ(chunk.scans.data(1,0),10.);
}

TEST(BeamNativeProcessing, FruitForwardProjectsAndRestoresAtNativeOccurrences) {
    check_transfer(1,false);
}
TEST(BeamNativeProcessing, FruitReverseProjectsAndRestoresAtNativeOccurrences) {
    check_transfer(-1,false);
}
TEST(BeamNativeProcessing, FruitCoincidentPhasesAndGap) {
    check_transfer(1,true);
}

}  // namespace beam_fruit_time_test
}  // namespace
