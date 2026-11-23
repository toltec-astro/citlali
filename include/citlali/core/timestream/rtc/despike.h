#pragma once

#include <citlali/core/timestream/rtc/gaps.h>
#include <boost/random.hpp>
#include <boost/random/random_device.hpp>

#include <Eigen/Core>

#include <tula/logging.h>

#include <tula/algorithm/mlinterp/mlinterp.hpp>
#include <citlali/core/utils/utils.h>

namespace timestream {

class Despiker {
public:
    // get logger
    std::shared_ptr<spdlog::logger> logger = spdlog::get("citlali_logger");

    // spike sigma, time constant, sample rate
    double min_spike_sigma, time_constant_sec, window_size;
    double fsmp;

    // for window size
    bool run_filter = false;

    // size of region to merge flags
    int size = 10;

    // standard deviation limit
    double sigest_lim = 0;//1e-8;

    // grouping for replacing spikes
    std::string grouping;

    // use all detectors in replacing flagged scans
    bool use_all_det = true;

    // the main despiking routine
    template <typename DerivedA, typename DerivedB, typename apt_t>
    void despike(Eigen::DenseBase<DerivedA> &, Eigen::DenseBase<DerivedB> &, apt_t &);

    // replace flagged data with interpolation
    template<typename DerivedA, typename DerivedB, typename apt_t>
    void replace_spikes(Eigen::DenseBase<DerivedA> &, Eigen::DenseBase<DerivedB>&, apt_t &,
                        Eigen::Index, std::uint64_t seed=0);

private:
    // this function loops through the delta timestream values and finds the
    // spikes setting the corresponding flags to zero and calculating n_spikes
    template <typename DerivedA, typename DerivedB, typename DerivedC>
    void spike_finder(Eigen::DenseBase<DerivedA> &flags,
                      Eigen::DenseBase<DerivedB> &delta,
                      Eigen::DenseBase<DerivedC> &diff, int &n_spikes,
                      double &cutoff) {

        Eigen::Index n_pts = flags.size();

        // set flag matrix to zero if scan delta is above the cutoff
        flags.segment(1,n_pts - 2) =
            (diff.segment(1,n_pts - 2).array() > cutoff).select(1, flags.segment(1,n_pts - 2));

        // set corresponding delta values to zero
        delta.segment(1,n_pts - 2) =
            (diff.segment(1,n_pts - 2).array() > cutoff).select(0, delta.segment(1,n_pts - 2));

        // update difference vector and cutoff
        diff = abs(delta.derived().array() - delta.mean());
        cutoff = min_spike_sigma * engine_utils::calc_std_dev(delta);
    }

    template <typename Derived>
    auto make_window(Eigen::DenseBase<Derived> &spike_loc, int n_spikes,
                     Eigen::Index n_pts) {
        // window first index, last index, and size
        int win_index_0, win_index_1, win_size;

        // find biggest spike-free window
        // first deal with the harder case of multiple spikes
        // remember that there are n_spikes + 1 possible windows
        // only do if more than one spike
        if (n_spikes > 1) {
            Eigen::Matrix<int, Eigen::Dynamic, 1> delta_spike_loc(n_spikes + 1);
            // first element is the distance to first spike
            delta_spike_loc(0) = spike_loc(0);
            // last element is the distance to last spike
            delta_spike_loc(n_spikes) = n_pts - spike_loc(n_spikes - 1);
            // populate the delta spike location vector
            delta_spike_loc.segment(1,n_spikes - 1) =
                spike_loc.tail(n_spikes - 1) - spike_loc.head(n_spikes - 1);

            // get the maximum and index of the delta spike locations
            Eigen::Index mx_window_index;
            delta_spike_loc.maxCoeff(&mx_window_index);

            logger->info("delta_spike_loc {} fsmp {} mx_window_index {}",delta_spike_loc,fsmp,mx_window_index);
            logger->info("spike_loc(mx_window_index) {} spike_loc(mx_window_index-1) {}",spike_loc(mx_window_index),
                        spike_loc(mx_window_index-1));

            // set the starting and ending indices for the window
            if (mx_window_index == 0) {
                win_index_0 = 0;
                win_index_1 = spike_loc(1);// - fsmp;
            }
            else {
                if (mx_window_index == n_spikes) {
                    win_index_0 = spike_loc(n_spikes - 1);
                    win_index_1 = n_pts;
                }
                // leave a 2 second region after the spike beginning the
                // window and a 1 second region before the spike ending the window
                else {
                    win_index_0 = spike_loc(mx_window_index - 1);// + 2 * fsmp;
                    win_index_1 = spike_loc(mx_window_index);// - fsmp;
                }
            }
        }
        else {
            if (n_pts - spike_loc(0) > spike_loc(0)) {
                win_index_0 = spike_loc(0) + 2 * fsmp;
                win_index_1 = n_pts - 1;
            }
            else {
                win_index_0 = 0;
                win_index_1 = spike_loc(0) - fsmp;
            }
        }

        logger->info("win_index_0 {}", win_index_0);
        logger->info("win_index_1 {}", win_index_1);

        // limit the maximum window size
        if ((win_index_1 - win_index_0 - 1) / fsmp > size) {
            win_index_1 = win_index_0 + size * fsmp + 1;
        }

        win_size = win_index_1 - win_index_0 - 1;

        if (win_index_0 > win_index_1) {
            logger->error("despike failed: win_index_0 > win_index_1");
            logger->error("scan size {}", n_pts);
            logger->error("spike_loc {}", spike_loc.derived());
            logger->error("win_index_0 {}", win_index_0);
            logger->error("win_index_1 {}", win_index_1);
            logger->error("win_size {}", win_size);

            std::exit(EXIT_FAILURE);
        }

        return std::tuple<int, int, int>(win_index_0, win_index_1, win_size);
    }
};

template <typename DerivedA, typename DerivedB, typename apt_t>
void Despiker::despike(Eigen::DenseBase<DerivedA> &scans,
                       Eigen::DenseBase<DerivedB> &flags,
                       apt_t &apt) {
    Eigen::Index n_pts = scans.rows();
    Eigen::Index n_dets = scans.cols();

    // loop through detectors
    for (Eigen::Index det=0; det<n_dets; det++) {
        // only run if detector is good
        if (apt["flag"](det)==0) {
            // get detector's flags
            Eigen::Matrix<bool, Eigen::Dynamic, 1> det_flags = flags.col(det);

            // total number of spikes
            int n_spikes = 0;

            // array of delta's between adjacent points
            Eigen::VectorXd delta = scans.col(det).tail(n_pts - 1) - scans.col(det).head(n_pts - 1);

            // minimum amplitude of spike
            double cutoff = min_spike_sigma * engine_utils::calc_std_dev(delta);

            // mean subtracted delta array
            Eigen::VectorXd diff = abs(delta.array() - delta.mean());

            // run the spike finder,
            spike_finder(det_flags, delta, diff, n_spikes, cutoff);

            // variable to control spike_finder while loop
            bool new_spikes_found = ((diff.segment(1,n_pts - 2).array() > cutoff).count() > 0) ? 1 : 0;

            // keep despiking recursively to remove effects on the mean from large spikes
            while (new_spikes_found) {
                // if no new spikes found, set new_found to zero to end while loop
                new_spikes_found = ((diff.segment(1,n_pts - 2).array() > cutoff).count() > 0) ? 1 : 0;

                // only run if there are spikes
                if (new_spikes_found) {
                    spike_finder(det_flags, delta, diff, n_spikes, cutoff);
                }
            }

            // count up the number of spikes
            n_spikes = (det_flags.head(n_pts - 1).array() == 1).count();

            // if there are other spikes within set number of samples after a spike, set only the
            // center value to be a spike
            for (Eigen::Index i = 0; i < n_pts; ++i) {
                if (det_flags(i) == 1) {
                    int size_loop = size;
                    // check the size of the region to set un_flagged if a flag is found.
                    if ((n_pts - i - 1) < size_loop) {
                        logger->info("rng {} {} {}", (n_pts - i - 1), size,i );
                        size_loop = n_pts - i - 1;
                    }

                    // count up the flags in the region
                    int c = (det_flags.segment(i + 1, size_loop).array() == 1).count();

                    // if flags are found
                    if (c > 0) {
                        // remove those flags from the total count
                        n_spikes -= c;
                        // set region to un_flagged
                        det_flags.segment(i + 1, size_loop).setZero();

                        // is this a bug?  if n_pts - i <= size/2, i + size/2 >= n_pts
                        // for now, let's limit it to i + size/2 < n_pts since the
                        // start and end of the scan are not used due to
                        // filtering
                        if ((i + size_loop/2) < n_pts) {
                            det_flags(i + size_loop/2) = 1;
                        }
                    }

                    // increment so we go to the next sample region
                    i = i + size_loop - 1;
                }
            }

            // now loop through if spikes were found
            if (n_spikes > 0) {
                // recount spikes
                n_spikes = (det_flags.head(n_pts - 1).array() == 1).count();

                logger->info("n_spikes 3 {} {}", n_spikes, det);

                // vector for spike indices
                Eigen::Matrix<int, Eigen::Dynamic, 1> spike_loc(n_spikes);
                // amplitude of spike
                Eigen::VectorXd spike_vals(n_spikes);

                // populate scan location and amplitude vectors
                int count = 0;
                for (Eigen::Index i = 0; i < n_pts - 1; ++i) {
                    if (det_flags(i) == 1) {
                        spike_loc(count) = i + 1;
                        spike_vals(count) = scans(det,i+1) - scans(det,i);
                        count++;
                    }
                }

                // get the largest window that is without spikes
                auto [win_index_0, win_index_1, win_size] =
                    make_window(spike_loc, n_spikes, n_pts);

                // create a sub-array with values from the largest spike-free window
                Eigen::VectorXd sub_vals =
                    scans.col(det).segment(win_index_0, win_size);

                // copy of the sub-array for smoothing
                Eigen::VectorXd smoothed_sub_vals = Eigen::VectorXd::Zero(win_size);

                // smooth the sub-array with a box-car filter
                engine_utils::smooth<engine_utils::SmoothType::boxcar>(sub_vals, smoothed_sub_vals, size);

                // estimate the standard deviation
                sub_vals -= smoothed_sub_vals;
                auto sigest = engine_utils::calc_std_dev(sub_vals);
                if (sigest < sigest_lim) {
                    sigest = sigest_lim;
                }

                // calculate the decay length of all the spikes
                Eigen::VectorXd decay_length = -fsmp * time_constant_sec *
                                               ((sigest / spike_vals.array()).abs()).log();

                // if a decay length is less than 6, set it to 6
                decay_length = (decay_length.array() < 6.).select(6., decay_length);


                // exit if the decay length is too large
                if ((decay_length.array() > size * fsmp).any()) {
                    logger->error("decay length is longer than {} * fsmp.  mission "
                                "failed, we'll get em next time.",size);
                    std::exit(EXIT_FAILURE);
                }

                // due to filtering later, we flag a region with the size of the filter
                // around each spike
                if (run_filter) {
                    // half of the total despike window - 1
                    int decay_window = (window_size - 1) / 2;

                    for (Eigen::Index i=0; i<n_spikes; ++i) {
                        if (spike_loc(i) - decay_window >= 0 &&
                            spike_loc(i) + decay_window + 1 < n_pts) {
                            det_flags
                                .segment(spike_loc(i) - decay_window, 2*window_size + 1)
                                .setOnes();
                        }
                    }
                }

                // if lowpassing/highpassing skipped, use the decay length instead
                else {
                    for (Eigen::Index i=0; i<n_spikes; ++i) {
                        if (spike_loc(i) - decay_length(i) >= 0 &&
                            spike_loc(i) + decay_length(i) + 1 < n_pts) {
                            det_flags
                                .segment(spike_loc(i) - decay_length(i), 2*decay_length(i) + 1)
                                .setOnes();
                        }
                    }
                }

            } // end of "if (n_spikes > 0)" loop
            flags.col(det) = det_flags;
        } // end of apt["flag"] loop
    } // end of "for (Eigen::Index det = 0; det < n_dets; det++)" loop
}

template<typename DerivedA, typename DerivedB, typename apt_t>
void Despiker::replace_spikes(Eigen::DenseBase<DerivedA> &scans, Eigen::DenseBase<DerivedB> &flags,
                              apt_t &apt, Eigen::Index start_det, std::uint64_t seed) {

    fill_gaps(scans.derived(), flags.derived(),
              apt["responsivity"].segment(start_det,scans.cols()),
              apt["flag"].segment(start_det,scans.cols()), seed);
}

} // namespace timestream
