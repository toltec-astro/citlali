#pragma once

#include <citlali/core/utils/parallel_work.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace mapmaking {

// One owner on the ordered BEAM scan loop. Workers only see the scan data
// and their own map slots. Timings are wall seconds, including worker joins.
struct BeamMapWork {
    unsigned budget = 1;
    unsigned peak_active = 0;
    std::size_t scans = 0, parallel_scans = 0;
    double gather_s = 0, sparse_s = 0, check_s = 0, merge_s = 0;

    static unsigned resolve(std::string_view mode, std::string_view policy, int threads) {
        if (mode == "serial") return 1;
        if (mode != "parallel")
            throw std::invalid_argument("CITLALI_BEAM_MAP_WORK must be serial or parallel");
        if (policy != "omp" || threads < 2)
            throw std::invalid_argument("Parallel BEAM maps require omp and at least two threads");
        return static_cast<unsigned>(threads);
    }

    // Unset selects the runtime budget. An explicit override keeps its
    // strict validation, including rejecting parallel on a serial runtime.
    static unsigned runtime_budget(const char *requested, std::string_view policy, int threads) {
        if (requested) return resolve(requested, policy, threads);
        return policy == "omp" && threads > 1 ? static_cast<unsigned>(threads) : 1U;
    }

    // A permutation is safe. Repeated destinations must retain detector order.
    template<class Indices>
    bool independent(const Indices &indices, std::size_t count) const {
        if (budget < 2 || count < 2 || static_cast<std::size_t>(indices.size()) != count)
            return false;
        std::vector<unsigned char> claimed(count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto slot = static_cast<std::size_t>(indices(i));
            if (slot >= count || claimed[slot]) return false;
            claimed[slot] = 1;
        }
        return true;
    }

    template<class Operation>
    static void visit(std::size_t count, BeamMapWork *parallel, const Operation &operation) {
        if (!parallel) {
            for (std::size_t i = 0; i < count; ++i) operation(i);
            return;
        }
        // Amortize scheduling over contiguous ranges. The shared scheduler
        // joins before rethrowing the earliest failed range in index order.
        const auto blocks = std::min(count, std::size_t{8} * parallel->budget);
        const auto report = citlali::utils::parallel_for(blocks, {parallel->budget},
            [&](std::size_t block) {
                const auto end = count * (block + 1) / blocks;
                for (auto i = count * block / blocks; i < end; ++i) operation(i);
            });
        parallel->peak_active = std::max(parallel->peak_active, report.peak_active_jobs);
    }

    using Clock = std::chrono::steady_clock;
    static void lap(BeamMapWork *work, Clock::time_point &start, double BeamMapWork::*field) {
        if (!work) return;
        const auto end = Clock::now();
        work->*field += std::chrono::duration<double>(end - start).count();
        start = end;
    }
};

} // namespace mapmaking
