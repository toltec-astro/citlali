#include <citlali/config.h>
#include <citlali/default_config.h>
#include <citlali/deployment.h>
#include <citlali/git_version.h>
#include <kids/config.h>
#include <kids/core/kidsdata.h>
#include <kids/timestream/solver.h>
#include <kids/toltec/timestream.h>
#include <tula/config.h>
#include <tula/cli.h>
#include <tula/config/core.h>
#include <tula/config/flatconfig.h>
#include <tula/config/yamlconfig.h>
#include <tula/enum.h>
#include <tula/filesystem.h>
#include <tula/formatter/container.h>
#include <tula/formatter/enum.h>
#include <tula/grppi.h>
#include <tula/logging.h>
#include <tula/switch_invoke.h>

#include <cstdlib>
#include <cmath>
#if CITLALI_HAS_OPENMP
#include <omp.h>
#endif
#include <regex>
#include <tuple>

#if defined(__linux__)
#include <csignal>
#include <execinfo.h>
#include <unistd.h>
#endif

#if defined(__has_include)
#if __has_include(<hdf5.h>)
#include <hdf5.h>
#define CITLALI_HAS_HDF5 1
#elif __has_include(<hdf5/serial/hdf5.h>)
#include <hdf5/serial/hdf5.h>
#define CITLALI_HAS_HDF5 1
#else
#define CITLALI_HAS_HDF5 0
#endif
#else
#define CITLALI_HAS_HDF5 0
#endif

#include <citlali/core/utils/constants.h>
#include <citlali/core/utils/utils.h>

#include <citlali/core/engine/lali.h>
#include <citlali/core/engine/pointing.h>
#include <citlali/core/engine/beammap.h>

using rc_t = tula::config::YamlConfig;

namespace {

#if defined(__linux__)
void abort_backtrace_handler(int sig) {
    void *frames[128];
    int n = ::backtrace(frames, static_cast<int>(sizeof(frames) / sizeof(frames[0])));
    const char msg[] = "\n[citlali] fatal signal received; stack trace follows:\n";
    const ssize_t nw = ::write(STDERR_FILENO, msg, sizeof(msg) - 1);
    if (nw < 0) {
        // best-effort only in signal context
    }
    const auto &crumb = mapmaking::get_jinc_debug_breadcrumb();
    if (crumb.valid) {
        std::fprintf(stderr,
                     "[citlali] jinc breadcrumb: stage=%s det_col=%lld det_uid=%d sample=%lld map_index=%lld array=%lld "
                     "pixel=(%d,%d) subpix=%d map_block=[%d:%d,%d:%d] jinc_offset=(%d,%d) size=%dx%d\n",
                     crumb.stage,
                     crumb.det_col,
                     crumb.det_uid,
                     crumb.sample,
                     crumb.map_index,
                     crumb.array_index,
                     crumb.pixel_row,
                     crumb.pixel_col,
                     crumb.subpix_idx,
                     crumb.lower_row,
                     crumb.upper_row,
                     crumb.lower_col,
                     crumb.upper_col,
                     crumb.jinc_lower_row,
                     crumb.jinc_lower_col,
                     crumb.size_rows,
                     crumb.size_cols);
    }
    ::backtrace_symbols_fd(frames, n, STDERR_FILENO);
    ::signal(sig, SIG_DFL);
    ::raise(sig);
}

void install_abort_backtrace_handler() {
    ::signal(SIGABRT, abort_backtrace_handler);
    ::signal(SIGBUS, abort_backtrace_handler);
    ::signal(SIGFPE, abort_backtrace_handler);
    ::signal(SIGILL, abort_backtrace_handler);
    ::signal(SIGSEGV, abort_backtrace_handler);
}
#else
void install_abort_backtrace_handler() {}
#endif

} // namespace

auto parse_args(int argc, char *argv[]) {
    // disable logger before parse
    spdlog::set_level(spdlog::level::off);
    using namespace tula::cli::clipp_builder;

    // some of the option specs
    // tolteca v1 reads the first word as a Git revision (git describe).
    auto ver_str =
        fmt::format("{} ({})", CITLALI_GIT_VERSION, CITLALI_VERSION);
    auto kids_ver_str = fmt::format("kids {}", KIDSCPP_VERSION);
    constexpr auto level_names = tula::logging::active_level_names;
    auto default_level_name = []() {
        auto v = spdlog::level::info;
        if (v < tula::logging::active_level) {
            v = tula::logging::active_level;
        }
        return tula::logging::get_level_name(v);
    }();
    using ex_config = tula::grppi_utils::ex_config;
    // clang-format off
    auto parse = config_parser<rc_t, tula::config::FlatConfig>{};
    auto screen = tula::cli::screen{
    // =======================================================================
                      "citlali" , "citlali", ver_str,
                                  "TolTEC data reduction pipeline engine"};
    auto [cli, rc, cc] = parse([&](auto &r, auto &c) { return (
    // rc -- runtime config
    // cc -- cli config
    // =======================================================================
    c(p(           "h", "help"), "Print help information and exit."),
    c(p(             "version"), "Print version information and exit."),
    // =======================================================================
    r(             "config_file" , "The path of input config file. "
                                 "Multiple config file are merged in order.",
                                 opt_strs()),
    c(p(          "dump_config"), "Print the default config file to STDOUT."),
    // =======================================================================
              "common options" % g(
    c(p(      "l", "log_level"), "Set the log level.",
                                 default_level_name, list(level_names)),
    r(p(             "grppiex"), "GRPPI execution policy.",
                                 ex_config::default_mode(),
                                 list(ex_config::mode_names_supported())))
    // =======================================================================
    );}, screen, argc, argv);
    // clang-format on
    if (cc.get_typed<bool>("help")) {
        screen.manpage(cli);
        std::exit(EXIT_SUCCESS);
    } else if (cc.get_typed<bool>("version")) {
        screen.version();
        fmt::print("{}\n", kids_ver_str);
        fmt::print("tula {}\n", TULA_VERSION);
        fmt::print(
            "source={} ({}) compiler={} c++{}\n"
            "spec={}\n"
            "dag={}\n"
            "preset={}\n"
            "lock={}\n",
            citlali::build::git_revision,
            citlali::build::git_state,
            citlali::build::compiler,
            citlali::build::cxx_standard,
            citlali::build::package_spec,
            citlali::build::dag_hash,
            citlali::deployment::preset(),
            citlali::deployment::lock_sha256());
        fmt::print(
            "kidscpp-source={} ({}) dag={}\n"
            "tula-source={} ({}) dag={}\n",
            kids::build::git_revision,
            kids::build::git_state,
            kids::build::dag_hash,
            tula::build::git_revision,
            tula::build::git_state,
            tula::build::dag_hash);
        std::exit(EXIT_SUCCESS);
    }
    {
        auto log_level_str = cc.get_str("log_level");
        auto log_level = spdlog::level::from_str(log_level_str);
        spdlog::set_level(log_level);
        SPDLOG_INFO("reconfigure logger to level={}", log_level_str);
    }
    // pass on the runtime config
    return std::move(rc);
}


// @brief Run citlali reduction.
/// @param rc The runtime config.
int run(const rc_t &rc) {
    using tula::logging::timeit;

#if CITLALI_HAS_HDF5
    // netCDF may probe optional HDF5 quantization attributes; suppress noisy
    // HDF5 diagnostics when those attributes are absent.
    H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
#endif

    // get current level
    auto log_level = spdlog::get_level();

    // vector to hold sink pointers
    std::vector<spdlog::sink_ptr> sinks_default;
    // create sink for default logger
    auto sink = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
    // only show kidscpp critical logs
    sink->set_level(spdlog::level::critical);
    sinks_default.push_back(sink);
    // create default logger
    auto default_logger = std::make_shared<spdlog::logger>("console", begin(sinks_default), end(sinks_default));
    // register logger
    spdlog::register_logger(default_logger);
    // overwrite default logger
    spdlog::set_default_logger(default_logger);
    default_logger->flush_on(spdlog::level::info);

    // vector to hold sink pointers
    std::vector<spdlog::sink_ptr> sinks;
    // create console sink
    auto console_sink = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
    sinks.push_back(console_sink);
    // create citlali logger
    auto logger = std::make_shared<spdlog::logger>("citlali_logger", begin(sinks), end(sinks));
    spdlog::register_logger(logger);
    logger->flush_on(spdlog::level::info);

    // set global level
    spdlog::set_level(log_level);
    // set pattern for logger
    //spdlog::set_pattern("[%H:%M:%S %z] [%s] %v");

    install_abort_backtrace_handler();

    logger->info(
        "use KIDs data spec: {}",
        kids::toltec::raw_timestream_spec);

    std::vector<std::string> config_filepaths;

    // load the yaml citlali config
    // this will merge the list of config files in rc
    tula::config::YamlConfig citlali_config;
    auto node_config_files = rc.get_node("config_file");
    for (const auto & n: node_config_files) {
        auto filepath = n.as<std::string>();
        config_filepaths.push_back(filepath);
        logger->info("load config from file {}", filepath);
        citlali_config = tula::config::merge(citlali_config, tula::config::YamlConfig::from_filepath(filepath));
    }

    // set up the IO coorindator
    auto co = SeqIOCoordinator::from_config(citlali_config);

    // set up KIDs data proc
    //auto kidsproc =
    //    KidsDataProc::from_config(citlali_config.get_config("kids"));

    // set up todproc
    using todproc_var_t =
        std::variant<std::monostate, TimeOrderedDataProc<Lali>, TimeOrderedDataProc<Pointing>,
                     TimeOrderedDataProc<Beammap>>;

    // declare todproc variable
    todproc_var_t todproc;

    // set todproc to variant depending on the config file reduction type
    // check if config file has a reduction type parameter
    if (citlali_config.has(std::tuple{"runtime", "reduction_type"})) {
        try {
            auto reduction_type =
                citlali_config.get_str(std::tuple{"runtime", "reduction_type"});

            // check for science mode
            if (reduction_type == "science") {
                logger->info("reducing in science mode");
                todproc.emplace<TimeOrderedDataProc<Lali>>(
                    TimeOrderedDataProc<Lali>::from_config(citlali_config));
            }

            // check for pointing mode
            else if (reduction_type == "pointing") {
                logger->info("reducing in pointing mode");
                todproc.emplace<TimeOrderedDataProc<Pointing>>(
                    TimeOrderedDataProc<Pointing>::from_config(citlali_config));
            }

            // check for beammap mode
            else if (reduction_type == "beammap") {
                logger->info("reducing in beammap mode");
                todproc.emplace<TimeOrderedDataProc<Beammap>>(
                    TimeOrderedDataProc<Beammap>::from_config(citlali_config));
            }

            else {
                std::vector<std::string> invalid_keys;
                // push back invalid keys into temp vector
                engine_utils::for_each_in_tuple(
                    std::tuple{"runtime", "reduction_type"},
                    [&](const auto &x) { invalid_keys.push_back(x); });

                std::cerr << fmt::format("invalid keys={}", invalid_keys)
                          << "\n";
                return EXIT_FAILURE;
            }

        // catch bad yaml type conversion and mark as invalid
        } catch (YAML::TypedBadConversion<std::string>) {
            std::vector<std::string> invalid_keys;
            // push back invalid keys into temp vector
            engine_utils::for_each_in_tuple(
                std::tuple{"runtime", "reduction_type"},
                [&](const auto &x) { invalid_keys.push_back(x); });

            std::cerr << fmt::format("invalid keys={}", invalid_keys) << "\n";
            return EXIT_FAILURE;
        }
    }

    // else mark as missing
    else {
        std::vector<std::string> missing_keys;
        // push back invalid keys into temp vector
        engine_utils::for_each_in_tuple(
            std::tuple{"runtime", "reduction_type"},
            [&](const auto &x) { missing_keys.push_back(x); });

        std::cerr << fmt::format("missing keys={}", missing_keys) << "\n";
        return EXIT_FAILURE;
    }

    // start the main process
    auto exitcode = std::visit(
        [&](auto &todproc) {
            using todproc_t = std::decay_t<decltype(todproc)>;

            // if todproc type is not one of the allowed std::variant states,
            // exit
            if constexpr (std::is_same_v<todproc_t, std::monostate>) {
                return EXIT_FAILURE;
            }
            else {
                // type definitions for map vectors
                using map_extent_t = typename todproc_t::map_extent_t;
                using map_coord_t = typename todproc_t::map_coord_t;
                using array_indices_t = typename todproc_t::array_indices_t;

                // create vectors for map size and grouping parameters
                std::vector<map_extent_t> map_extents{};
                std::vector<map_coord_t> map_coords{};

                // get config options from citlali_config
                logger->info("getting citlali config");
                todproc.engine().get_citlali_config(citlali_config);

                // exit if missing or invalid config options
                if (!todproc.engine().missing_keys.empty() || !todproc.engine().invalid_keys.empty()) {
                    logger->error("missing or invalid keys were found!");
                    logger->error("see for default config: https://github.com/toltec-astro/citlali/blob/v4.x/data/config.yaml");
                    std::cerr << fmt::format("missing keys={}", todproc.engine().missing_keys) << "\n";
                    std::cerr << fmt::format("invalid keys={}", todproc.engine().invalid_keys) << "\n";

                    return EXIT_FAILURE;
                }

                // if running in verbose mode, set log level to debug
                if (todproc.engine().verbose_mode) {
                    spdlog::set_level(spdlog::level::debug);
                    logger->debug("running in verbose mode. setting log level=debug.");
                }

                // set omp parallelization explicitly
#if CITLALI_HAS_OPENMP
                omp_set_num_threads(todproc.engine().n_threads);
#endif
                // disable eigen underlying parallelization
                Eigen::setNbThreads(1);

                // set fftw threads
                const int fftw_init_ok = fftw_init_threads();
                if (!fftw_init_ok) {
                    logger->warn("unable to initialize FFTW threading; using default FFTW behavior");
                }
                int fftw_n_threads = todproc.engine().n_threads;
#if defined(CITLALI_USE_WIENER_FILTER_OMP)
                // Avoid nested parallelism: Wiener OMP path already parallelizes over work units.
                fftw_n_threads = 1;
#endif
                if (fftw_init_ok) {
                    fftw_plan_with_nthreads(fftw_n_threads);
                    logger->info("configured FFTW plan threads={}", fftw_n_threads);
                }

                auto apply_flxscale_correction = [&](const RawObs &rawobs) {
                    const auto *flxscale_corr = rawobs.flxscale_correction();
                    if (flxscale_corr == nullptr) {
                        return true;
                    }
                    const double factor = flxscale_corr->value();
                    if (!std::isfinite(factor) || factor <= 0.0) {
                        logger->error(
                            "invalid flxscale_correction={} for observation {}; "
                            "factor must be finite and > 0",
                            factor, rawobs.name());
                        return false;
                    }
                    if (todproc.engine().calib.apt.count("flxscale") == 0) {
                        logger->error(
                            "flxscale column missing from APT while applying "
                            "flxscale_correction for observation {}",
                            rawobs.name());
                        return false;
                    }
                    todproc.engine().calib.apt["flxscale"].array() *= factor;
                    logger->info(
                        "applied flxscale correction factor={} for observation {}",
                        factor, rawobs.name());
                    return true;
                };

                // set up the coadded map buffer by reading in each observation
                int i = 0;
                logger->info("starting initial loop through input obs");
                for (const auto &rawobs : co.inputs()) {
                    logger->info("starting setup of observation {}/{}", i + 1, co.n_inputs());
                    // set up KIDs data proc
                    auto kidsproc =
                        KidsDataProc::from_config(citlali_config.get_config("kids"));
                    i++;
                    // this is needed to figure out the data sample rate
                    // and number of detectors
                    logger->debug("getting rawobs kids meta info");
                    auto rawobs_kids_meta = kidsproc.get_rawobs_meta(rawobs);

                    // get astrometry config options
                    logger->debug("getting astrometry config");
                    todproc.engine().get_astrometry_config(rawobs.astrometry_calib_info().config());
                    // get photometry config options
                    if constexpr (std::is_same_v<todproc_t, TimeOrderedDataProc<Beammap>>) {
                        todproc.engine().get_photometry_config(rawobs.photometry_calib_info().config());

                        // if beammap with detector grouping generate the apt table from the files
                        if (todproc.engine().map_grouping=="detector" || todproc.engine().map_grouping=="auto") {
                            logger->info("making apt file from raw nc files");
                            todproc.get_apt_from_files(rawobs);
                        }
                        else {
                            auto apt_path = rawobs.array_prop_table().filepath();
                            logger->info("getting array properties table {}", apt_path);

                            // get raw files and interfaces
                            std::vector<std::string> raw_filenames, interfaces;
                            for (const RawObs::DataItem &data_item : rawobs.kidsdata()) {
                                raw_filenames.push_back(data_item.filepath());
                                interfaces.push_back(data_item.interface());
                            }

                            // get and setup apt table
                            todproc.engine().calib.get_apt(apt_path, raw_filenames, interfaces);
                        }
                    }
                    else {
                        // get apt table
                        auto apt_path = rawobs.array_prop_table().filepath();
                        logger->info("getting array properties table {}", apt_path);
                        // get raw filenames and interfaces
                        std::vector<std::string> raw_filenames, interfaces;
                        for (const RawObs::DataItem &data_item : rawobs.kidsdata()) {
                            raw_filenames.push_back(data_item.filepath());
                            interfaces.push_back(data_item.interface());
                        }
                        // get and setup apt table
                        todproc.engine().calib.get_apt(apt_path, raw_filenames, interfaces);
                    }

                    if (!apply_flxscale_correction(rawobs)) {
                        return EXIT_FAILURE;
                    }

                    // check input files
                    logger->debug("checking inputs");
                    todproc.check_inputs(rawobs);

                    // get sample rate
                    logger->debug("getting sample rate");
                    todproc.engine().telescope.fsmp = rawobs_kids_meta.back().get_typed<double>("fsmp");

                    // get telescope file
                    auto tel_path = rawobs.teldata().filepath();
                    logger->info("getting telescope file {}", tel_path);
                    todproc.engine().telescope.get_tel_data(tel_path);

                    // overwrite map center
                    if (todproc.engine().omb.crval_config[0]!=0 && todproc.engine().omb.crval_config[1]!=0) {
                        logger->info("overwriting map center to ({}, {})",todproc.engine().omb.crval_config[0],
                                     todproc.engine().omb.crval_config[1]);
                        const double map_center_ra_rad = todproc.engine().omb.crval_config[0] * DEG_TO_RAD;
                        const double map_center_dec_rad = todproc.engine().omb.crval_config[1] * DEG_TO_RAD;
                        todproc.engine().telescope.tel_header["Header.Source.Ra"].setConstant(map_center_ra_rad);
                        todproc.engine().telescope.tel_header["Header.Source.Dec"].setConstant(map_center_dec_rad);
                    }

                    // align tod
                    if (!todproc.engine().telescope.sim_obs) {
                        logger->info("aligning timestreams");
                        if (todproc.engine().interp_over_gaps) {
                            todproc.align_timestreams_gaps(rawobs);
                        }
                        else {
                            todproc.align_timestreams(rawobs);
                        }
                    }

                    // if simu, set start and end indices to 0
                    else {
                        todproc.engine().start_indices.clear();
                        todproc.engine().end_indices.clear();

                        for (const RawObs::DataItem &data_item : rawobs.kidsdata()) {
                            todproc.engine().start_indices.push_back(0);
                            todproc.engine().start_indices.push_back(0);
                        }
                        // set hwpr start and end indices to 0
                        if (todproc.engine().calib.run_hwpr) {
                            todproc.engine().hwpr_start_indices = 0;
                            todproc.engine().hwpr_end_indices = 0;
                        }
                    }

                    // calc tangent plane pointing
                    logger->info("calculating tangent plane pointing");
                    todproc.engine().telescope.calc_tan_pointing();

                    // calc pointing offsets
                    logger->info("calculating pointing offsets");
                    todproc.interp_pointing();

                    // calc scan indices
                    logger->info("calculating scan indices");
                    todproc.engine().telescope.calc_scan_indices();

                    if (todproc.engine().run_mapmaking) {
                        // determine number of maps
                        logger->info("calculating number of maps");
                        todproc.calc_map_num();

                        // determine omb map sizes
                        logger->info("calculating obs map dimensions");
                        todproc.calc_omb_size(map_extents, map_coords);
                    }
                }

                if (todproc.engine().run_coadd) {
                    // get size of coadd buffer
                    logger->info("calculating cmb dimensions");
                    todproc.calc_cmb_size(map_coords);
                }

                // current fruit loops iteration
                todproc.engine().fruit_iter = 0;
                // fruit loops convergence check
                bool fruit_loops_converged = false;

                // check if noise maps are not enabled when in fruit loops mode
                if (todproc.engine().ptcproc.run_fruit_loops && !todproc.engine().run_noise) {
                    logger->warn("noise maps are not enabled for fruit loops");
                }

                // if fruit loops not enabled or in beammap mode, only run for one iteration
                if (!todproc.engine().ptcproc.run_fruit_loops || (todproc.engine().redu_type == "beammap")) {
                    todproc.engine().ptcproc.fruit_loops_iters = 1;
                    todproc.engine().ptcproc.save_all_iters = true;
                }

                // loop through fruit loops iterations
                while ((todproc.engine().fruit_iter < todproc.engine().ptcproc.fruit_loops_iters) && !fruit_loops_converged) {
                    // output current fruit loops iteraton
                    if (todproc.engine().ptcproc.run_fruit_loops) {
                        logger->info("starting fruit loops iteration {}", todproc.engine().fruit_iter);
                    }
                    todproc.engine().ptcproc.begin_weight_validation_iteration(todproc.engine().fruit_iter);
                    {
                        const bool learning_source_model_available =
                            todproc.engine().ptcproc.run_fruit_loops &&
                            (todproc.engine().fruit_iter > 0 ||
                             todproc.engine().ptcproc.fruit_loops_path != "null");
                        todproc.engine().reduction_learning.begin_iteration(
                            todproc.engine().fruit_iter,
                            learning_source_model_available,
                            todproc.engine().redu_type);
                        if (todproc.engine().reduction_learning.is_enabled() &&
                            todproc.engine().reduction_learning.diagnostics_enabled()) {
                            logger->info("reduction learning begin: {}",
                                         todproc.engine().reduction_learning.summary_string());
                        }
                    }

                    // setup redu dirs if saving outputs or on first iter
                    if (todproc.engine().ptcproc.save_all_iters || todproc.engine().fruit_iter == 0) {
                        // setup reduction directories
                        todproc.create_output_dir();

                        // copy config files to reduction directory
                        for (std::string &config_filepath : config_filepaths) {
                            logger->debug("copying config files into redu directory");
                            // get filename
                            std::string config_name;
                            size_t last_slash_pos = config_filepath.find_last_of("/");
                            if (last_slash_pos != std::string::npos) {
                                config_name = config_filepath.substr(last_slash_pos + 1);
                                fs::copy(config_filepath, todproc.engine().redu_dir_name + "/" + config_name,
                                         fs::copy_options::overwrite_existing);
                            }
                            else {
                                fs::copy(config_filepath, todproc.engine().redu_dir_name + "/" + config_filepath,
                                         fs::copy_options::overwrite_existing);
                            }
                        }
                    }

                    // clear obs dates
                    todproc.engine().date_obs.clear();

                    if (todproc.engine().run_coadd) {
                        // make coadd buffer
                        logger->info("allocating cmb");
                        todproc.allocate_cmb();
                        // make noise maps for coadd map buffer
                        if (todproc.engine().run_noise) {
                            logger->info("allocating nmb");
                            todproc.allocate_nmb(todproc.engine().cmb);
                        }

                        // clear obsnums from coadd buffer
                        todproc.engine().cmb.obsnums.clear();

                        // reset cmb exposure time
                        todproc.engine().cmb.exposure_time = 0;
                    }

                    // run the reduction for each observation
                    for (std::size_t i=0; i<co.n_inputs(); ++i) {
                        logger->info("starting reduction of observation {}/{}", i + 1, co.n_inputs());
                        // set up KIDs data proc
                        auto kidsproc =
                            KidsDataProc::from_config(citlali_config.get_config("kids"));

                        // get current rawobs
                        const auto &rawobs = co.inputs()[i];

                        // this is needed to figure out the data sample rate
                        // and number of detectors
                        logger->debug("getting rawobs kids meta info");
                        auto rawobs_kids_meta = kidsproc.get_rawobs_meta(rawobs);

                        if (co.n_inputs() > 1) {
                            // get astrometry config options
                            logger->debug("getting astrometry config");
                            todproc.engine().get_astrometry_config(rawobs.astrometry_calib_info().config());
                            // get photometry config options
                            if constexpr (std::is_same_v<todproc_t, TimeOrderedDataProc<Beammap>>) {
                                todproc.engine().get_photometry_config(rawobs.photometry_calib_info().config());

                                // if beammap with detector maps generate the apt table from the files
                                if (todproc.engine().map_grouping=="detector" || todproc.engine().map_grouping=="auto") {
                                    logger->info("making apt file from raw nc files");
                                    todproc.get_apt_from_files(rawobs);
                                }
                                else {
                                    // path to apt
                                    auto apt_path = rawobs.array_prop_table().filepath();
                                    logger->info("getting array properties table {}", apt_path);

                                    // get raw files and interfaces
                                    std::vector<std::string> raw_filenames, interfaces;
                                    for (const RawObs::DataItem &data_item : rawobs.kidsdata()) {
                                        raw_filenames.push_back(data_item.filepath());
                                        interfaces.push_back(data_item.interface());
                                    }

                                    // get and setup apt table
                                    todproc.engine().calib.get_apt(apt_path, raw_filenames, interfaces);
                                }
                            }

                            // get apt file
                            else {
                                // path to apt
                                auto apt_path = rawobs.array_prop_table().filepath();
                                logger->info("getting array properties table {}", apt_path);

                                // get raw filenames and interfaces
                                std::vector<std::string> raw_filenames, interfaces;
                                for (const RawObs::DataItem &data_item : rawobs.kidsdata()) {
                                    raw_filenames.push_back(data_item.filepath());
                                    interfaces.push_back(data_item.interface());
                                }

                                // get and setup apt table
                                todproc.engine().calib.get_apt(apt_path, raw_filenames, interfaces);
                            }

                            if (!apply_flxscale_correction(rawobs)) {
                                return EXIT_FAILURE;
                            }

                            // get sample rate
                            logger->debug("getting sample rate");
                            todproc.engine().telescope.fsmp = rawobs_kids_meta.back().get_typed<double>("fsmp");
                        }

                        // calculate downsampling factor
                        if (todproc.engine().rtcproc.run_downsample) {
                            // downsample factor must be larger than zero
                            if (todproc.engine().rtcproc.downsampler.factor <= 0) {
                                if (todproc.engine().rtcproc.downsampler.downsampled_freq_Hz <= 0) {
                                    logger->error("downsampled freq ({} Hz) must be > 0 when downsample factor <= 0",
                                                  todproc.engine().rtcproc.downsampler.downsampled_freq_Hz);
                                    return EXIT_FAILURE;
                                }
                                // need downsample frequency to be smaller than sample rate
                                if (todproc.engine().rtcproc.downsampler.downsampled_freq_Hz > todproc.engine().telescope.fsmp) {
                                    logger->error("downsampled freq ({} Hz) must be less than sample rate ({} Hz)",
                                                  todproc.engine().rtcproc.downsampler.downsampled_freq_Hz,
                                                  todproc.engine().telescope.fsmp);
                                    return EXIT_FAILURE;
                                }
                                // downsample factor = (sample rate)/(downsampled freq)
                                todproc.engine().rtcproc.downsampler.factor = std::floor(todproc.engine().telescope.fsmp /
                                                                                         todproc.engine().rtcproc.downsampler.downsampled_freq_Hz);
                            }
                            if (todproc.engine().rtcproc.downsampler.factor <= 0) {
                                logger->error("downsample factor ({}) must be > 0",
                                              todproc.engine().rtcproc.downsampler.factor);
                                return EXIT_FAILURE;
                            }

                            const double downsample_nyquist_Hz =
                                todproc.engine().telescope.fsmp /
                                (2.0 * todproc.engine().rtcproc.downsampler.factor);
                            if (todproc.engine().rtcproc.filter.freq_high_Hz > downsample_nyquist_Hz) {
                                logger->error("invalid anti-alias setup: filter freq_high_Hz ({} Hz) exceeds downsample Nyquist ({} Hz)",
                                              todproc.engine().rtcproc.filter.freq_high_Hz,
                                              downsample_nyquist_Hz);
                                return EXIT_FAILURE;
                            }
                        }

                        // calculate downsampled sample rate
                        if (todproc.engine().rtcproc.run_downsample) {
                            todproc.engine().telescope.d_fsmp = todproc.engine().telescope.fsmp/todproc.engine().rtcproc.downsampler.factor;
                        }
                        else {
                            todproc.engine().telescope.d_fsmp = todproc.engine().telescope.fsmp;
                        }

                        // get tone frequencies from raw files for flagging nearby tones
                        logger->debug("getting tone frequencies");
                        todproc.get_tone_freqs_from_files(rawobs);

                        // get adc snap data for stats file
                        if (!todproc.engine().telescope.sim_obs) {
                            logger->debug("getting adc snap data");
                            todproc.get_adc_snap_from_files(rawobs);
                        }

                        // get obsnum
                        logger->debug("getting obsnum");
                        int obsnum = rawobs_kids_meta.back().get_typed<int>("obsid");

                        // convert obsnum to string with leading zeros
                        std::stringstream ss;
                        ss << std::setfill('0') << std::setw(6) << obsnum;

                        // add obsnum to todproc for file/directory names
                        todproc.engine().obsnum = ss.str();
                        // set up obsnum directory name
                        todproc.engine().obsnum_dir_name = todproc.engine().redu_dir_name + "/" + todproc.engine().obsnum +"/";

                        // add obsnum to omb for fits headers
                        todproc.engine().omb.obsnums.clear();
                        // only add one obsnum to omb vector
                        todproc.engine().omb.obsnums.push_back(todproc.engine().obsnum);

                        if (todproc.engine().run_coadd) {
                            // add current obsnum to cmb for fits headers
                            todproc.engine().cmb.obsnums.push_back(todproc.engine().obsnum);
                        }

                        // create obsnum directory
                        logger->debug("creating obsnum directory");
                        fs::create_directories(todproc.engine().obsnum_dir_name);

                        // create raw obsnum directory
                        logger->debug("creating obsnum raw directory");
                        fs::create_directories(todproc.engine().obsnum_dir_name + "raw/");

                        // create filtered obsnum directory
                        if (!todproc.engine().run_coadd) {
                            if (todproc.engine().run_map_filter) {
                                logger->debug("creating obsnum filtered directory");
                                fs::create_directories(todproc.engine().obsnum_dir_name + "filtered/");
                            }
                        }
                        // create log directory for verbose mode
                        if (todproc.engine().verbose_mode) {
                            logger->debug("creating obsnum logs directory");
                            fs::create_directories(todproc.engine().obsnum_dir_name + "logs/");
                        }

                        // get hwpr data if polarized reduction is requested
                        if (todproc.engine().rtcproc.run_polarization) {
                            std::string hwpr_filepath;
                            // if hwpr file dict is found in config and we're not ignoring it
                            if (rawobs.hwpdata().has_value() && todproc.engine().calib.ignore_hwpr!="true") {
                                // get hwpr filepath
                                hwpr_filepath = rawobs.hwpdata()->filepath();
                                // if filepath is not null, get the hwpr data
                                if (hwpr_filepath != "null") {
                                    logger->info("getting hwpr file {}",hwpr_filepath);
                                    todproc.engine().calib.get_hwpr(hwpr_filepath, todproc.engine().telescope.sim_obs);
                                }
                                // if filepath is null, ignore hwpr
                                else {
                                    todproc.engine().calib.run_hwpr = false;
                                }
                            }
                            // if hwpr either not found or ignored
                            else {
                                todproc.engine().calib.run_hwpr = false;
                            }
                            if (!todproc.engine().calib.run_hwpr) {
                                logger->info("ignoring hwpr");
                            }
                        }

                        // get flux calibration
                        logger->info("calculating flux calibration");
                        todproc.engine().calib.calc_flux_calibration(todproc.engine().omb.sig_unit,todproc.engine().omb.pixel_size_rad);

                        // get telescope file
                        if (co.n_inputs() > 1) {
                            auto tel_path = rawobs.teldata().filepath();
                            logger->info("getting telescope file {}", tel_path);
                            todproc.engine().telescope.get_tel_data(tel_path);

                            // overwrite map center
                            if (todproc.engine().omb.crval_config[0]!=0 && todproc.engine().omb.crval_config[1]!=0) {
                                logger->info("overwriting map center to ({}, {})",todproc.engine().omb.crval_config[0],
                                             todproc.engine().omb.crval_config[1]);
                                const double map_center_ra_rad = todproc.engine().omb.crval_config[0] * DEG_TO_RAD;
                                const double map_center_dec_rad = todproc.engine().omb.crval_config[1] * DEG_TO_RAD;
                                todproc.engine().telescope.tel_header["Header.Source.Ra"].setConstant(map_center_ra_rad);
                                todproc.engine().telescope.tel_header["Header.Source.Dec"].setConstant(map_center_dec_rad);
                            }

                            // align tod
                            if (!todproc.engine().telescope.sim_obs) {
                                logger->info("aligning timestreams");
                                if (todproc.engine().interp_over_gaps) {
                                    todproc.align_timestreams_gaps(rawobs);
                                }
                                else {
                                    todproc.align_timestreams(rawobs);
                                }
                            }

                            // if simu, set start and end indices to 0
                            else {
                                todproc.engine().start_indices.clear();
                                todproc.engine().end_indices.clear();
                                // loop through data times and populate start and end indices
                                for (const RawObs::DataItem &data_item : rawobs.kidsdata()) {
                                    todproc.engine().start_indices.push_back(0);
                                    todproc.engine().start_indices.push_back(0);

                                    if (todproc.engine().calib.run_hwpr) {
                                        todproc.engine().hwpr_start_indices = 0;
                                        todproc.engine().hwpr_end_indices = 0;
                                    }
                                }
                            }

                            // calc tangent plane pointing
                            logger->info("calculating tangent plane pointing");
                            todproc.engine().telescope.calc_tan_pointing();

                            // calc pointing offsets
                            logger->info("calculating pointing offsets");
                            todproc.interp_pointing();
                        }

                        // get date time of observation
                        todproc.engine().date_obs.push_back(engine_utils::unix_to_utc(todproc.engine().telescope.tel_data["TelTime"](0)));

                        //if (save_outputs) {
                            // warning for gaps in data
                            if (todproc.engine().gaps.size() > 0) {
                                logger->warn("gaps found in obnsum {} data file timing!", todproc.engine().obsnum);
                                // write gaps.log file if in verbose mode
                                if (todproc.engine().verbose_mode) {
                                    logger->debug("writing gaps.log file");
                                    std::ofstream f;
                                    f.open(todproc.engine().obsnum_dir_name+"/logs/gaps.log");
                                    f << "Summary of timing gaps\n";
                                    for (auto const& [key, val] : todproc.engine().gaps) {
                                        logger->debug("{} gaps: {}", key, val);
                                        f << "-" + key + " gaps: " << val << "\n";
                                    }
                                    f.close();
                                }
                            }
                        //}

                        if (co.n_inputs() > 1) {
                            // calc scan indices
                            logger->info("calculating scan indices");
                            todproc.engine().telescope.calc_scan_indices();
                        }

                        // allocate observation map buffer
                        if (todproc.engine().run_mapmaking) {
                            // determine number of maps
                            logger->info("calculating number of maps");
                            todproc.calc_map_num();
                            logger->info("allocating obs map buffer");
                            todproc.allocate_omb(map_extents[i], map_coords[i]);
                            todproc.engine().configure_map_pixel_contribution_targets(
                                todproc.engine().omb, "raw_obs");

                            // make noise maps for observation map buffer
                            if (todproc.engine().run_noise &&
                                (!todproc.engine().run_coadd || todproc.engine().map_method == "jinc")) {
                                logger->info("allocating obs noise maps");
                                todproc.allocate_nmb(todproc.engine().omb);
                            }
                        }

                        // calc exposure time estimate
                        auto t0 = todproc.engine().telescope.tel_data["TelTime"](0);
                        auto tn = todproc.engine().telescope.tel_data["TelTime"](todproc.engine().telescope.tel_data["TelTime"].size()-1);

                        todproc.engine().omb.exposure_time = tn - t0;
                        // add current obs exposure time to cumulative exposure time in coadded map buffer
                        if (todproc.engine().run_coadd) {
                            todproc.engine().cmb.exposure_time = todproc.engine().cmb.exposure_time + todproc.engine().omb.exposure_time;
                        }

                        if constexpr (!std::is_same_v<todproc_t, TimeOrderedDataProc<Beammap>>) {
                            // if on first fruit loops iteration and a path is specified
                            if (todproc.engine().ptcproc.run_fruit_loops && todproc.engine().fruit_iter == 0) {
                                if (todproc.engine().ptcproc.fruit_loops_path != "null") {
                                    // path to data
                                    std::string fruit_dir;

                                    // per obsnum path
                                    if (todproc.engine().ptcproc.fruit_loops_type == "obsnum/raw") {
                                        fruit_dir = todproc.engine().ptcproc.fruit_loops_path + "/" + todproc.engine().omb.obsnums.back() + "/raw/";
                                    }
                                    // per obsnum path
                                    else if (todproc.engine().ptcproc.fruit_loops_type == "obsnum/filtered") {
                                        fruit_dir = todproc.engine().ptcproc.fruit_loops_path + "/" + todproc.engine().omb.obsnums.back() + "/filtered/";
                                    }
                                    // raw coadd path
                                    else if (todproc.engine().ptcproc.fruit_loops_type == "coadd/raw") {
                                        fruit_dir = todproc.engine().ptcproc.fruit_loops_path + "/coadded/raw/";
                                    }
                                    // filtered coadd path
                                    else if (todproc.engine().ptcproc.fruit_loops_type == "coadd/filtered") {
                                        fruit_dir = todproc.engine().ptcproc.fruit_loops_path + "/coadded/filtered/";
                                    }

                                    // set coverage region
                                    todproc.engine().ptcproc.tod_mb.cov_cut = todproc.engine().omb.cov_cut;
                                    // get map buffer from from path even if only saving last iteration
                                    todproc.engine().ptcproc.load_mb(fruit_dir, fruit_dir, todproc.engine().calib,
                                                                     todproc.engine().map_grouping,
                                                                     todproc.engine().telescope.pixel_axes,
                                                                     todproc.engine().omb.pixel_size_rad);
                                }
                            }

                            // if on iteration >0 get the maps from the previous iteration
                            if (todproc.engine().fruit_iter > 0) {
                                std::string fruit_dir;
                                // get maps from files if saving all iterations
                                if (todproc.engine().ptcproc.save_all_iters) {
                                    // get previous iteration's reduction directory
                                    std::stringstream ss_redu_dir_num_i;
                                    ss_redu_dir_num_i << std::setfill('0') << std::setw(2) << todproc.engine().redu_dir_num - 1;
                                    std::string redu_dir_name = "redu" + ss_redu_dir_num_i.str();

                                    // previous redu directory
                                    fruit_dir = todproc.engine().output_dir + "/" + redu_dir_name;

                                    // if no input path is given
                                    // if running fruit loops on each obsnum
                                    if (todproc.engine().ptcproc.fruit_loops_type == "obsnum/raw") {
                                        fruit_dir += "/" + todproc.engine().omb.obsnums.back() + "/raw/";
                                    }
                                    if (todproc.engine().ptcproc.fruit_loops_type == "obsnum/filtered") {
                                        fruit_dir += "/" + todproc.engine().omb.obsnums.back() + "/filtered/";
                                    }
                                    // if running fruit loops on the raw coadded maps
                                    else if (todproc.engine().ptcproc.fruit_loops_type == "coadd/raw") {
                                        fruit_dir += "/coadded/raw/";
                                    }
                                    // if running fruit loops on the filtered coadded maps
                                    else if (todproc.engine().ptcproc.fruit_loops_type == "coadd/filtered") {
                                        fruit_dir += "/coadded/filtered/";
                                    }
                                }
                                // otherwise use stored maps
                                else {
                                    fruit_dir = todproc.engine().redu_dir_name;
                                    logger->info("loading previous iter maps for fruit loops iteration {}", todproc.engine().fruit_iter);
                                    // if running fruit loops on each obsnum
                                    if (todproc.engine().ptcproc.fruit_loops_type == "obsnum/raw") {
                                        fruit_dir += "/" + todproc.engine().omb.obsnums.back() + "/raw/";
                                    }
                                    else if (todproc.engine().ptcproc.fruit_loops_type == "obsnum/filtered") {
                                        fruit_dir += "/" + todproc.engine().omb.obsnums.back() + "/filtered/";
                                    }
                                    // if running fruit loops on the raw coadded maps
                                    else if (todproc.engine().ptcproc.fruit_loops_type == "coadd/raw") {
                                        fruit_dir += "/coadded/raw/";
                                    }
                                    // if running fruit loops on the filtered coadded maps
                                    else if (todproc.engine().ptcproc.fruit_loops_type == "coadd/filtered") {
                                        fruit_dir += "/coadded/filtered/";
                                    }
                                }
                                // set coverage region
                                todproc.engine().ptcproc.tod_mb.cov_cut = todproc.engine().omb.cov_cut;

                                // get map buffer from reduction directory
                                logger->info("reading in {} for fruit loops iteration {}",fruit_dir, todproc.engine().fruit_iter);
                                todproc.engine().ptcproc.load_mb(fruit_dir, fruit_dir, todproc.engine().calib,
                                                                 todproc.engine().map_grouping,
                                                                 todproc.engine().telescope.pixel_axes,
                                                                 todproc.engine().omb.pixel_size_rad);
                            }
                        }

                        // setup
                        logger->info("pipeline setup");
                        todproc.engine().setup();

                        // run
                        if (todproc.engine().run_tod) {
                            logger->info("running pipeline");
                            todproc.engine().pipeline(kidsproc, rawobs);
                        }

                        if (todproc.engine().run_mapmaking &&
                            todproc.engine().run_noise_products &&
                            todproc.engine().run_noise) {
                            logger->info("calculating raw obs empirical noise products");
                            todproc.engine().omb.calc_noise_products(
                                todproc.engine().apply_empirical_noise_weights);
                        }

                        // create output map files
                        if (todproc.engine().run_mapmaking) {
                            todproc.engine().create_obs_map_files();
                        }

                        // output files
                        if (todproc.engine().run_mapmaking) {
                            logger->info("outputting raw obs files");
                            todproc.engine().template output<mapmaking::RawObs>();
                        }
                        else {
                            logger->info("mapmaking disabled; skipping raw obs map output");
                        }

                        // coadd
                        if (todproc.engine().run_coadd) {
                            logger->info("coadding");
                            if (!todproc.engine().rtcproc.run_polarization) {
                                todproc.coadd();
                            }
                        }

                        // filter obs map
                        else if (todproc.engine().run_map_filter) {
                            logger->info("filtering obs maps");
                            todproc.engine().template run_wiener_filter<mapmaking::FilteredObs>(todproc.engine().omb);

                            if (todproc.engine().run_noise_products &&
                                todproc.engine().run_noise &&
                                !todproc.engine().write_filtered_maps_partial) {
                                logger->info("calculating filtered obs empirical noise products");
                                todproc.engine().omb.calc_noise_products(
                                    todproc.engine().apply_empirical_noise_weights ||
                                    todproc.engine().wiener_filter.normalize_error);
                            }

                            // calculate filtered obs map psds
                            logger->info("calculating filtered obs map psds");
                            todproc.engine().omb.calc_map_psd();
                            // calculate filtered obs map histograms
                            logger->info("calculating filtered obs map histograms");
                            todproc.engine().omb.calc_map_hist();

                            // calculate filtered obs map median error
                            todproc.engine().omb.calc_median_err();
                            // calculate filtered obs map median rms
                            todproc.engine().omb.calc_median_rms();

                            // find filtered obs map sources
                            if (todproc.engine().run_source_finder) {
                                logger->info("finding filtered obs map sources");
                                todproc.engine().template find_sources<mapmaking::FilteredObs>(todproc.engine().omb);
                            }

                            // if pointing, fit filtered maps
                            if constexpr (std::is_same_v<todproc_t, TimeOrderedDataProc<Pointing>>) {
                                todproc.engine().fit_maps();
                            }

                            // output filtered maps only if they were not already
                            // written incrementally during Wiener filtering.
                            if (todproc.engine().write_filtered_maps_partial) {
                                logger->info("filtered obs files already written during Wiener filtering; skipping post-filter output stage");
                            }
                            else {
                                logger->info("outputting filtered obs files");
                                todproc.engine().template output<mapmaking::FilteredObs>();
                            }
                        }
                    }

                    if (todproc.engine().run_coadd) {
                        // create output coadded map files
                        logger->debug("creating cmb filenames");
                        todproc.create_coadded_map_files();

                        // normalize coadded maps
                        logger->info("normalizing coadded maps");
                        if (todproc.engine().rtcproc.run_polarization) {
                            todproc.engine().cmb.normalize_polarized_maps();
                        }
                        else {
                            todproc.engine().cmb.normalize_maps();
                        }

                        if (todproc.engine().run_noise_products &&
                            todproc.engine().run_noise) {
                            logger->info("calculating raw coadd empirical noise products");
                            todproc.engine().cmb.calc_noise_products(
                                todproc.engine().apply_empirical_noise_weights);
                        }

                        // calculate coadded map psds
                        logger->info("calculating coadded map psd");
                        todproc.engine().cmb.calc_map_psd();
                        // calculate coadded map histograms
                        logger->info("calculating coadded map histogram");
                        todproc.engine().cmb.calc_map_hist();

                        // calculate coadded map median error
                        todproc.engine().cmb.calc_median_err();
                        // calculate coadded map median rms
                        todproc.engine().cmb.calc_median_rms();

                        // output coadded maps
                        logger->info("outputting raw coadded files");
                        todproc.engine().template output<mapmaking::RawCoadd>();

                        if (todproc.engine().run_map_filter) {
                            logger->info("filtering coadded maps");
                            // filter coadded maps
                            todproc.engine().template run_wiener_filter<mapmaking::FilteredCoadd>(todproc.engine().cmb);

                            if (todproc.engine().run_noise_products &&
                                todproc.engine().run_noise &&
                                !todproc.engine().write_filtered_maps_partial) {
                                logger->info("calculating filtered coadd empirical noise products");
                                todproc.engine().cmb.calc_noise_products(
                                    todproc.engine().apply_empirical_noise_weights ||
                                    todproc.engine().wiener_filter.normalize_error);
                            }

                            // calculate filtered coadded map psds
                            logger->info("calculating filtered coadded map psds");
                            todproc.engine().cmb.calc_map_psd();
                            // calculate filtered coadded map histograms
                            logger->info("calculating filtered coadded map histograms");
                            todproc.engine().cmb.calc_map_hist();

                            // calculate coadded map median error
                            todproc.engine().cmb.calc_median_err();
                            // calculate coadded map median rms
                            todproc.engine().cmb.calc_median_rms();

                            if (todproc.engine().run_source_finder) {
                                // find coadded map sources
                                logger->info("finding filtered coadded map sources");
                                todproc.engine().template find_sources<mapmaking::FilteredCoadd>(todproc.engine().cmb);
                            }

                            // output filtered coadded maps only if they were not
                            // already written incrementally during Wiener
                            // filtering.
                            if (todproc.engine().write_filtered_maps_partial) {
                                logger->info("filtered coadded files already written during Wiener filtering; skipping post-filter output stage");
                            }
                            else {
                                logger->info("outputting filtered coadded files");
                                todproc.engine().template output<mapmaking::FilteredCoadd>();
                            }
                        }
                    }

                    todproc.engine().ptcproc.finalize_weight_validation_iteration(todproc.engine().fruit_iter);
                    todproc.engine().reduction_learning.finalize_iteration(todproc.engine().fruit_iter);
                    if (todproc.engine().reduction_learning.is_enabled() &&
                        todproc.engine().reduction_learning.diagnostics_enabled()) {
                        logger->info("reduction learning finalize: {}",
                                     todproc.engine().reduction_learning.summary_string());
                    }
                    todproc.engine().write_learning_summary();

                    logger->info("making index files");
                    // make index files for each directory recursively
                    todproc.make_index_file(todproc.engine().redu_dir_name);

                    // increment fruit loops iteration
                    todproc.engine().fruit_iter++;
                }

                logger->info("citlali is done!  going to sleep now...wake me when you need me.");
                return EXIT_SUCCESS;
            }
        },
        todproc);

    // re-enable default logger
    sink->set_level(log_level);

    return exitcode;
}

int main(int argc, char *argv[]) {
     // to do the dump_config, we need to make sure the output is
    // not contaminated with any logging message. Therefore this has
    // to go first
    bool exit_dump_config{false};
    clipp::parse(argc, argv, (
        clipp::option("--dump_config").call([&exit_dump_config] () {
            auto preamble = fmt::format(
                "# Default config.yaml of Citlali {} ({})",
                CITLALI_VERSION, "configured build"
                );
            fmt::print("{}\n{}", preamble, citlali::citlali_default_config_content);
            exit_dump_config = true;
            }),
        clipp::any_other()
    ));
    if (exit_dump_config) {
        return EXIT_SUCCESS;
    }
    // now with normal CLI interface
    try {
        tula::logging::init();
        auto rc = parse_args(argc, argv);
        SPDLOG_INFO("rc {}", rc.pformat());
        if (rc.get_node("config_file").size() > 0) {
            tula::logging::scoped_timeit TULA_X{"Citlali Process"};
            return run(rc);
        } else {
            std::cout << "Invalid argument. Type --help for usage.\n";
            return EXIT_FAILURE;
        }
    } catch (const CCfits::FitsError &e) {
        SPDLOG_CRITICAL("Unhandled CCfits::FitsError: {}", e.message());
        return EXIT_FAILURE;
    } catch (const std::exception &e) {
        SPDLOG_CRITICAL("Unhandled exception: {}", e.what());
        return EXIT_FAILURE;
    } catch (...) {
        SPDLOG_CRITICAL("Unhandled non-standard exception");
        return EXIT_FAILURE;
    }
}
