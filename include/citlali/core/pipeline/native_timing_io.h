#pragma once

#include <Eigen/Core>
#include <netcdf>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace citlali::pipeline {

// Instrument headers may be scalars, singletons or arrays of repeated values.
// Keep the established first-value convention even if a later entry differs.
// Never read a whole variable into storage for one value.
template <class T>
T read_netcdf_scalar(const netCDF::NcFile &file, const std::string &name) {
    const auto variable = file.getVar(name);
    if (variable.isNull()) throw std::runtime_error("missing NetCDF scalar " + name);
    T result{};
    const auto dimensions = variable.getDims();
    if (dimensions.empty()) {
        variable.getVar(&result);
    } else {
        for (const auto &dimension : dimensions)
            if (!dimension.getSize()) throw std::runtime_error("empty NetCDF scalar " + name);
        variable.getVar(std::vector<std::size_t>(dimensions.size(), 0), &result);
    }
    return result;
}

struct NativeClockRates {
    double fpga_hz;
    double sample_hz;
};

inline NativeClockRates read_native_clock_rates(const netCDF::NcFile &file) {
    return {read_netcdf_scalar<double>(file, "Header.Toltec.FpgaFreq"),
            read_netcdf_scalar<double>(file, "Header.Toltec.SampleFreq")};
}

// Rows are zero-based native file occurrences. A slice addresses the six
// hardware clock fields of the paired reader. Whole-record alignment also
// allows instrument extensions after those fields, as before.
struct NativeRowRange {
    std::int64_t first;
    std::int64_t count;
};

inline Eigen::Matrix<int, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
read_native_timestamps(const netCDF::NcFile &file,
                       std::optional<NativeRowRange> range = std::nullopt) {
    const auto var = file.getVar("Data.Toltec.Ts");
    if (var.isNull() || var.getDimCount() != 2)
        throw std::runtime_error("Data.Toltec.Ts requires a time and field dimension");
    const auto size = var.getDim(0).getSize();
    const auto fields = var.getDim(1).getSize();
    if (fields < 6 || (range && fields != 6))
        throw std::runtime_error("Data.Toltec.Ts must have shape (time, 6)");
    if (range && (range->first < 0 || range->count < 0))
        throw std::runtime_error("negative native timing slice");
    const auto first = range ? static_cast<std::size_t>(range->first) : 0;
    const auto count = range ? static_cast<std::size_t>(range->count) : size;
    if (first > size || count > size - first ||
        count > static_cast<std::size_t>(std::numeric_limits<Eigen::Index>::max()) / fields)
        throw std::runtime_error("requested native slice exceeds raw timing support");
    Eigen::Matrix<int, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> result(count, fields);
    if (count) var.getVar({first, 0}, {count, fields}, result.data());
    return result;
}

}  // namespace citlali::pipeline
