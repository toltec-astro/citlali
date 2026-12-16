#pragma once

#include <citlali/core/pipeline/timestream_clock_reconciliation.h>
#include <citlali/core/pipeline/timestream_native_alignment.h>

#include <netcdf>

#include <utility>
#include <vector>

namespace citlali::pipeline {

// Read only the optional diagnostic axis. Never broadcast, truncate or
// interpolate a different dimension. Actual NetCDF I/O errors propagate.
inline std::vector<double> native_receive_axis(const netCDF::NcFile &file,
                                                std::size_t rows) {
    const auto timestamps = file.getVar("Data.Toltec.Ts");
    if (timestamps.isNull() || timestamps.getDimCount() != 2) return {};
    const auto arrival = file.getVar("Data.Toltec.RecvTime");
    if (arrival.isNull() || arrival.getDimCount() != 1 ||
        arrival.getDim(0).getSize() != rows ||
        arrival.getDim(0).getId() != timestamps.getDim(0).getId() ||
        arrival.getType().getTypeClass() != netCDF::NcType::nc_DOUBLE)
        return {};
    std::vector<double> result(rows);
    arrival.getVar(result.data());
    return result;
}

// Observation-scoped ingress. Seal the UTC axes before deriving either
// the overlap or any native sample identities. Never retain the receiver series.
struct NativeClockInputs {
    std::vector<Eigen::VectorXd> axes;
    std::vector<NativeClockEvidence> evidence;
    std::vector<std::vector<TimestreamPacketCounter>> counters;

    template <class Matrix>
    void add(const netCDF::NcFile &file, int network, const Matrix &ts,
             double fpga_hz, double offset_sec, bool fresh = true) {
        if (ts.rows() <= 0 || ts.cols() < 6 || !std::isfinite(fpga_hz) ||
            fpga_hz <= 0 || !std::isfinite(offset_sec))
            throw std::invalid_argument("invalid native clock inputs");
        axes.push_back(network_time_from_timestream_matrix(
            ts.template cast<double>(), fpga_hz, offset_sec));
        counters.push_back(packet_counters_from_timestream_matrix(ts));
        if (fresh) {
            evidence.push_back(screen_native_epoch(
                network, axes.back(), ts,
                offset_sec == 0.0 ? native_receive_axis(file, ts.rows()) : std::vector<double>{},
                offset_sec));
        } else {
            evidence.emplace_back(network, ts.rows(), offset_sec);
            evidence.back().first_sec = axes.back()[0];
            evidence.back().last_sec = axes.back()[ts.rows()-1];
            evidence.back().decision = "historical-generation";
        }
    }

    std::vector<NativeNetworkAlignment> finish(bool retain_native) {
        reconcile_native_epochs(axes, evidence);
        std::vector<NativeNetworkAlignment> native;
        if (retain_native) {
            native.reserve(axes.size());
            for (std::size_t i = 0; i < axes.size(); ++i)
                native.emplace_back(evidence[i].network, 0, axes[i], std::move(counters[i]));
        }
        return native;
    }
};

}  // namespace citlali::pipeline
