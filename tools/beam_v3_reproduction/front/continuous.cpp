// Read an entire shard of joint-fit groups in native sample order. Turnaround
// rows update the solver state. Only the parent scan windows are exported.
#include <kids/io/toltec.h>
#include <kids/reduce/timestream.h>
#include <yaml-cpp/yaml.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include "v3_checked_binding.h"

namespace kr = kids::reduce;
namespace ki = kids::io;
namespace fs = std::filesystem;
using I = kr::Index;
static_assert(std::endian::native == std::endian::little &&
              sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);

namespace {
void require(bool condition, const std::string &message) {
    if (!condition) throw std::runtime_error(message);
}

template<class Sequence, class Value>
I index_of(const Sequence &values, const Value &key) {
    const auto iter = std::find(values.begin(), values.end(), key);
    require(iter != values.end(), "Missing probe channel or resonator in its bound calibration");
    return static_cast<I>(iter - values.begin());
}

struct Window {
    int scan;
    I begin, end, next;  // absolute native rows; end is exclusive
};

std::vector<Window> windows_from(const YAML::Node &scans, I samples) {
    require(scans.IsSequence() && scans.size() != 0, "No scan windows");
    std::vector<Window> windows;
    for (const auto &scan : scans) {
        const auto begin = scan["first"].as<I>(), last = scan["last"].as<I>();
        const int number = scan["scan"].as<int>();
        require(begin >= 0 && begin <= last && last < samples && number >= 0, "Invalid scan window");
        if (!windows.empty()) {
            const auto &previous = windows.back();
            require(number == previous.scan + 1 && begin > previous.begin && last + 1 > previous.end,
                    "Telescope scans are duplicated, missing or out of order");
        }
        windows.push_back({number, begin, last + 1, begin});
    }
    return windows;
}

struct Column {
    I uid, channel;
    std::string group, resonator;
    double probe_hz;
};

std::ofstream table(const fs::path &path, const char *header) {
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(path);
    out << header << '\n';
    return out;
}

template<class T>
void append(const fs::path &path, const std::vector<T> &values, std::size_t offset, std::size_t count) {
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(path, std::ios::binary | std::ios::app);
    out.write(reinterpret_cast<const char *>(values.data() + offset),
              static_cast<std::streamsize>(count * sizeof(T)));
    out.close();
}

void replay(const YAML::Node &request, const fs::path &outdir) {
    require(fs::is_directory(outdir) && fs::is_empty(outdir), "Expected an empty shard output directory");
    const auto raw_path = request["raw"].as<std::string>();
    const auto cal = ki::read_model_params_header(raw_path, 0, ki::resolve_stubs(request["stubs"], raw_path));
    require(cal.model.name != "S21WithGainLinTrend" && cal.model.version == 2, "Expected the V3 physical tune");
    ki::ToltecAcquisition acquisition(raw_path);
    const auto &info = acquisition.info();
    const auto &channels = info.channels;
    const auto packets = acquisition.packet_counts().value();
    require(static_cast<I>(packets.size()) == info.samples, "Incomplete native packet counter");
    const auto norm = kr::iq_normalization(info.accumlen.value(), cal.accumlen.value());
    const kr::TimeStreamSolver solver(cal, channels);
    const auto exclude = kr::sample_exclusion_mask(kr::SampleAcceptance::physical);
    auto windows = windows_from(request["scans"], info.samples);
    const auto first = windows.front().begin, stop = windows.back().end;

    // By default a complete padded window and each turnaround block have the
    // original pilot's chunk boundaries. Smaller chunks exercise state handoff.
    const bool custom_chunks = request["chunk_rows"].IsDefined();
    const I chunk_rows = custom_chunks ? request["chunk_rows"].as<I>() : 1024;
    require(chunk_rows > 0 && chunk_rows <= info.samples, "Invalid chunk size");
    I fixture_row = -1;
    if (request["fixture_reset_row"].IsDefined()) {
        fixture_row = request["fixture_reset_row"].as<I>();
        require(request["qualification"].as<bool>(false) && first < fixture_row && fixture_row < stop,
                "Artificial packet gaps are allowed only inside a qualification interval");
        require(packets.at(fixture_row) - packets.at(fixture_row - 1) == 1u,
                "Gap fixture overlaps an existing packet discontinuity");
    }
    auto counter = [&](I row) -> std::uint32_t {
        // A qualification fixture advances all following counters by one,
        // injecting exactly one gap into the same subtraction used for data.
        return static_cast<std::uint32_t>(packets.at(row)) + (fixture_row >= 0 && row >= fixture_row ? 1u : 0u);
    };

    std::vector<Column> columns;
    std::map<std::string, std::vector<std::size_t>> columns_by_group;
    std::set<I> uids, acquisition_channels;
    auto column_table = table(outdir / "columns.tsv", "column\tuid\tchannel\tgroup\tresonator");
    for (const auto &detector : request["detectors"]) {
        require(detector["apt_flag"].as<int>() == 0 && detector["group"].IsScalar(),
                "Shard contains an excluded or independently solved readout");
        Column column{detector["uid"].as<I>(), detector["channel"].as<I>(), detector["group"].as<std::string>(),
                      detector["resonator"].as<std::string>(), detector["tone_freq"].as<double>()};
        require(uids.insert(column.uid).second && acquisition_channels.insert(column.channel).second,
                "Duplicate UID or probe-channel selection");
        const auto idx = columns.size();
        column_table << idx << '\t' << column.uid << '\t' << column.channel << '\t' << column.group
                     << '\t' << column.resonator << '\n';
        columns_by_group[column.group].push_back(idx);
        columns.push_back(column);
    }
    column_table.close();
    require(!columns.empty() && request["groups"].IsMap() && request["groups"].size() == columns_by_group.size(),
            "Shard must contain exactly the bound joint groups");
    std::vector<std::string> groups;
    for (const auto &entry : columns_by_group) {
        require(request["groups"][entry.first].IsMap(), "Missing group calibration in request");
        groups.push_back(entry.first);
    }

    auto events = table(outdir / "reset-events.tsv", "native_row\tgroup\treason");
    auto tracking = table(outdir / "tracking.tsv", "first_native_row\tlast_native_row\tgroup\tsample_flag\trows");
    events << first << "\t*\tinitial_tune\n";
    std::map<std::string, kr::JointSolveCheckpoint> checkpoints;
    std::vector<I> output_component(columns.size());
    std::map<std::string, std::vector<I>> raw_columns;
    I cursor = first;
    auto consume = [&](I end) {
        const I count = end - cursor;
        require(count > 0 && end <= stop, "Invalid native processing interval");
        const auto raw = acquisition.read({cursor, end}, channels);
        require(raw.i.rows() == count && raw.q.rows() == count, "Incomplete native I/Q range");
        std::vector<bool> reset(static_cast<std::size_t>(count), false);
        for (I s = 0; s < count; ++s) {
            const I row = cursor + s;
            if (row > first && counter(row) - counter(row - 1) != 1u) {
                reset[s] = true;
                events << row << "\t*\t" << (row == fixture_row ? "fixture_packet_gap" : "packet_gap") << '\n';
            }
        }
        auto results = kr::solve_joint_timestream(raw.i, raw.q, solver, norm,
                                                  &checkpoints, reset, .25, groups);
        require(results.size() == groups.size(), "Unexpected number of returned groups");
        const auto stride = columns.size();
        std::vector<double> values(static_cast<std::size_t>(count) * stride);
        std::vector<std::uint8_t> accepted(values.size());
        std::set<std::string> seen;
        for (const auto &g : results) {
            const auto &binding = g.calibration;
            const auto &id = binding.group_id;
            const auto &members = columns_by_group.at(id);
            require(seen.insert(id).second, "Duplicate group in native output");
            if (cursor == first) {
                const auto saved = request["groups"][id];
                check_joint_calibration(saved, binding);
                require(binding.model.nonlinear_branch == saved["nonlinear_branch"].as<std::string>() &&
                        YAML::Load(binding.report_model)["a_nl"].as<std::vector<double>>() ==
                            saved["a_nl"].as<std::vector<double>>(), "Nonlinear tune inputs differ");
                for (const I ch : binding.channels) raw_columns[id].push_back(index_of(channels, ch));
                for (auto c : members) {
                    const auto &d = columns[c];
                    const I p = index_of(binding.channels, d.channel);
                    const I r = index_of(binding.resonator_ids, d.resonator);
                    require(binding.model.probes(p) == d.probe_hz, "Joint probe frequency differs");
                    output_component[c] = p * static_cast<I>(binding.resonator_ids.size()) + r;
                }
            }
            require(g.x.rows() == count && g.flags.size() == count &&
                    g.x.cols() == static_cast<I>(binding.channels.size() * binding.resonator_ids.size()),
                    "Incorrect native group result shape");
            const auto &input_columns = raw_columns.at(id);
            std::map<std::uint16_t, I> flags;
            for (I s = 0; s < count; ++s) {
                const auto f = g.flags(s);
                ++flags[f];
                for (const I ch : input_columns) {
                    if (!std::isfinite(raw.i(s, ch)) || !std::isfinite(raw.q(s, ch))) {
                        events << cursor + s << '\t' << id << "\tnonfinite_iq\n";
                        break;
                    }
                }
                for (auto c : members) {
                    const auto at = static_cast<std::size_t>(s) * stride + c;
                    const auto x = g.x(s, output_component[c]);
                    values[at] = x;
                    accepted[at] = std::isfinite(x) && !(f & exclude);
                }
            }
            for (const auto &[flag, rows] : flags) {
                tracking << cursor << '\t' << end - 1 << '\t' << id << '\t' << flag << '\t' << rows << '\n';
            }
        }

        // A shared padding row is solved once and delivered at its native
        // offset in both scan products. Turnaround-only rows are never emitted.
        for (auto &w : windows) {
            if (w.end <= cursor) continue;
            if (w.begin >= end) break;
            const I begin = std::max(w.begin, cursor), finish = std::min(w.end, end);
            require(w.next == begin, "Noncontiguous scan output");
            const auto offset = static_cast<std::size_t>(begin - cursor) * stride;
            const auto cells = static_cast<std::size_t>(finish - begin) * stride;
            const auto name = std::to_string(w.scan);
            append(outdir / (name + ".xs.f64"), values, offset, cells);
            append(outdir / (name + ".ok.u8"), accepted, offset, cells);
            w.next = finish;
        }
        cursor = end;
    };
    for (const auto &w : windows) {
        while (cursor < w.begin) consume(cursor + std::min(chunk_rows, w.begin - cursor));
        while (cursor < w.end) {
            const I remaining = w.end - cursor;
            consume(cursor + (custom_chunks ? std::min(chunk_rows, remaining) : remaining));
        }
        if (w.scan == windows.front().scan || (w.scan + 1) % 20 == 0 || w.scan == windows.back().scan) {
            std::cout << "Tracked " << groups.size() << " groups through telescope scan "
                      << w.scan + 1 << " (native row " << cursor - 1 << ")" << std::endl;
        }
    }
    require(cursor == stop, "Incomplete native tracking interval");
    for (const auto &w : windows) require(w.next == w.end, "Incomplete emitted scan");
    events.close();
    tracking.close();
}
} // namespace

int main(int argc, char **argv) {
    try {
        require(argc == 3, "Expected a shard request file and an empty output directory");
        replay(YAML::LoadFile(argv[1]), argv[2]);
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
