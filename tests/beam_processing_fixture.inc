// Used by the focused commissioning cases included in the science-map test translation unit.
#include <functional>

namespace beam_processing_test {
constexpr double rate_hz = 122.0703125;
constexpr double period_sec = 1.0 / rate_hz;

template <class Chunk>
void setup(Beammap &beam, Chunk &chunk, int rows, int detectors_per_network = 1,
           int direction = 1, int gap = -1, bool coincident = false,
           std::function<void(engine::Telescope &)> customize = {},
           std::function<double(int, int)> phase_adjust = {},
           double telescope_rate_hz = rate_hz, double lookup_sec = 0.) {
    auto &cal = beam.calib;
    const int cols = 2 * detectors_per_network;
    cal.n_dets = cols;
    cal.n_nws = 2;
    cal.n_arrays = 1;
    cal.run_hwpr = false;
    cal.nw_limits = {{0, {0, detectors_per_network}}, {1, {detectors_per_network, cols}}};
    cal.array_limits = {{0, {0, cols}}};
    for (const auto *key : {"array","nw","uid","flag","x_t","y_t","kids_tone","tone_freq","duplicate_tone"})
        cal.apt[key] = Eigen::VectorXd::Zero(cols);
    for (const auto *key : {independent_beam::center_az, independent_beam::center_el})
        cal.apt[key] = Eigen::VectorXd::Constant(cols, std::numeric_limits<double>::quiet_NaN());
    cal.apt[independent_beam::excluded] = Eigen::VectorXd::Zero(cols);
    independent_beam::Inputs packet{};
    for (int det = 0; det < cols; ++det) {
        const int nw = det / detectors_per_network;
        const int chan = det % detectors_per_network;
        cal.apt["uid"](det) = 100 + det;
        cal.apt["nw"](det) = nw;
        cal.apt["kids_tone"](det) = chan;
        cal.apt["tone_freq"](det) = 500e6 + 1e6 * det;
        packet.networks[nw].rows.push_back({100 + det, nw, chan, 1, 0, chan});
        packet.networks[nw].width = detectors_per_network;
    }
    auto &tel = beam.telescope;
    beam_time_test::set_raw_trajectory(tel, direction, rate_hz);
    auto &raw = tel.tel_data;
    const double epoch = beam_time_test::epoch;
    auto &times = raw.at("TelTime");
    const auto telescope_end = static_cast<int>(std::ceil((rows * period_sec + lookup_sec) * telescope_rate_hz));
    times = Eigen::VectorXd::LinSpaced(telescope_end + 2, -1., double(telescope_end)).array()
            / telescope_rate_hz + epoch;
    for (auto &[key, values] : raw) {
        if (key != "TelTime") values.setZero(times.size());
    }
    raw.at("SourceAz").setConstant(1.);
    raw.at("SourceEl").setConstant(0.8);
    raw.at("TelElAct") = raw.at("SourceEl");
    raw.at("TelAzAct") = raw.at("SourceAz").array() +
        (times.array() - epoch) * (direction * 100. * ASEC_TO_RAD / std::cos(0.8));
    if (customize) customize(tel);
    citlali::pipeline::NativePointingOffsetsArcsec origin;
    for (const auto *axis : {"az","alt"}) origin[axis] = Eigen::VectorXd::Zero(1);
    independent_beam::BeamObservationTiming timing{
        137758, citlali::pipeline::RawTelescopeTrajectory{raw},
        citlali::pipeline::NativePointingOffsetModel{origin, Eigen::Vector2d(times(0), times(times.size()-1))},
        {0, 1}, 0, 2, lookup_sec};
    Eigen::VectorXd ticks = Eigen::VectorXd::LinSpaced(rows, 0., double(rows-1)).array() * period_sec + epoch;
    auto support = std::make_shared<independent_beam::BeamScanSupport>(timing, packet, cal, rows);
    chunk.index.data = 0;
    chunk.scan_indices.data.resize(4);
    chunk.scan_indices.data << 0, rows-1, 0, rows-1;
    chunk.scans.data.setZero(rows, cols);
    chunk.kernel.data.setZero(rows, cols);
    chunk.flags.data.setConstant(rows, cols, false);
    chunk.flags2.data.setConstant(rows, cols, timestream::TimestreamFlags::Good);
    chunk.map_indices.data = Eigen::VectorXI::LinSpaced(cols, 0, cols - 1);
    chunk.fcf.data.setOnes(cols);
    if constexpr (requires {chunk.weights.data;}) chunk.weights.data.setOnes(cols);
    for (int nw = 0; nw < 2; ++nw) {
        const double phase = coincident ? 0. : (nw == 0 ? -0.002 : 0.003);
        Eigen::Index occurrence = 0;
        for (int i = 0; i < rows; ++i) {
            if (nw == 1 && i == gap) {
                chunk.flags.data.block(i, detectors_per_network, 1, detectors_per_network).setConstant(true);
                continue;
            }
            const double measured = ticks(i) + phase + (phase_adjust ? phase_adjust(nw, i) : 0.);
            ASSERT_TRUE(support->assign(timing, nw, i, occurrence++, measured, ticks(i)));
        }
    }
    support->evaluate(timing);
    chunk.beam_native_support = support;
    citlali::pipeline::interpolate_telescope_data_to_common_time(raw, ticks, true);
    tel.calc_tan_pointing();
    chunk.tel_data.data = raw;
    for (const auto *axis : {"az","alt"})
        chunk.pointing_offsets_arcsec.data[axis] = Eigen::VectorXd::Zero(rows);
    beam.logger = beam.rtcproc.logger = beam.ptcproc.logger = science_map_test_logger();
}
}  // namespace beam_processing_test
