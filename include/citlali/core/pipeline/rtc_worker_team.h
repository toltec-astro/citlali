#pragma once

#include <citlali/core/utils/parallel_work.h>

#include <condition_variable>
#include <functional>
#include <list>
#include <mutex>

namespace citlali::pipeline {

// One observation owns the team. Each network runs on a member of that team;
// when there are no unclaimed networks a free member can take detector work.
// Detector callbacks are leaves: they never submit work or wait on another job.
class RtcWorkerTeam {
public:
    template<class Work>
    static utils::ParallelWorkReport run_networks(std::size_t count, utils::ParallelExecution execution, Work work) {
        if (!execution.workers) throw std::invalid_argument("RTC worker budget must be positive");
        if (!count) return {};
        RtcWorkerTeam team;
        Batch networks(count, [&](std::size_t i) { work(i, team); });
        unsigned started = 0;
        utils::parallel_for(execution.workers, execution, [&](std::size_t) {
            std::unique_lock lock(team.mutex_);
            if (networks.next < count) ++started;
            while (networks.next < count) team.run_one(networks, lock);

            while (networks.finished < count) {
                auto ready = std::find_if(team.detectors_.begin(), team.detectors_.end(),
                    [](const Batch *batch) { return batch->next < batch->count; });
                if (ready == team.detectors_.end()) team.changed_.wait(lock);
                else team.run_one(**ready, lock);
            }
        });
        networks.rethrow_failure();
        return {count, started, networks.peak};
    }

    // The network owner participates in its own batch. A batch leaves the
    // queue only after every claimed callback has completed under the mutex.
    template<class Work>
    unsigned run_detectors(std::size_t count, Work work) {
        if (!count) return 0;
        Batch batch(count, std::move(work));
        std::unique_lock lock(mutex_);
        const auto entry = detectors_.insert(detectors_.end(), &batch);
        changed_.notify_all();
        while (batch.next < count) run_one(batch, lock);
        changed_.wait(lock, [&] { return batch.finished == count; });
        detectors_.erase(entry);
        batch.rethrow_failure();
        return batch.peak;
    }

private:
    RtcWorkerTeam() = default;
    struct Batch {
        Batch(std::size_t size, std::function<void(std::size_t)> callback)
            : count(size), work(std::move(callback)), first_failure(size) {}
        const std::size_t count;
        const std::function<void(std::size_t)> work;
        std::size_t next = 0, finished = 0;
        unsigned peak = 0;
        std::size_t first_failure;
        std::exception_ptr failure;
        void rethrow_failure() const { if (failure) std::rethrow_exception(failure); }
    };

    void run_one(Batch &batch, std::unique_lock<std::mutex> &lock) {
        const auto index = batch.next++;
        batch.peak = std::max(batch.peak, static_cast<unsigned>(batch.next - batch.finished));
        lock.unlock();
        std::exception_ptr failure;
        try { batch.work(index); }
        catch (...) { failure = std::current_exception(); }
        lock.lock();
        if (failure && index < batch.first_failure) {
            batch.first_failure = index;
            batch.failure = failure;
        }
        if (++batch.finished == batch.count) changed_.notify_all();
    }

    std::mutex mutex_;
    std::condition_variable changed_;
    std::list<Batch *> detectors_;
};

} // namespace citlali::pipeline
