#include "rtc_binary_output.h"
#include "oof_development_scope.h"
#include "configured_point_scope.h"
#include "point_native.h"
#include "point_rtc_options.h"
#include "native_rtc_output_layout.h"
#include "native_rtc_run_report.h"
#include "point_observation_pass.h"
#include "point_cal_handoff.h"
#include "rtc_window_support.h"
#include <citlali/core/pipeline/timestream_rtc_window_integrity.h>
#include <charconv>
#include <cerrno>
#include <cstdlib>
#include <cstdio>
#include <sys/stat.h>
#include <unistd.h>
// Shared application-boundary RTC execution. Scientific owners remain the
// existing typed components; YAML and file checks stop at this boundary.
#include <citlali/core/cli/successor_development_execution.h>
#include "successor_input_bindings.h"
#include <citlali/core/compat/kidscpp_raw_timestream.h>
#include <citlali/core/pipeline/canonical_apt_bundle_v2.h>
#include <citlali/core/pipeline/observation_setup_validation.h>
#include <citlali/core/pipeline/timestream_native_paired_readout_kids_adapter.h>
#include <citlali/core/pipeline/timestream_identity_route_context.h>
#include <citlali/core/utils/sha256.h>
#include <citlali_config/gitversion.h>
#include <kidscpp_config/gitversion.h>
#include <tula_config/gitversion.h>
#include <kids/timestream/solver.h>
#include <tula/container.h>
#include <tula/datatable.h>
#include <spdlog/sinks/callback_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>
#include <yaml-cpp/yaml.h>
#include <algorithm>
#include <chrono>
#include <ctime>
#include <sys/resource.h>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <tuple>
#include <utility>
#include <variant>
#include "rtc_multidetector_bindings.h"
#include <citlali/core/pipeline/timestream_rtc_output_grid.h>
#include <citlali/core/pipeline/rtc_point_bright.h>
#include <citlali/core/pipeline/timestream_cal_rtc_source.h>
#include <citlali/core/pipeline/timestream_rtc_disturbance_exclusion.h>
#include <bit>
#include <mutex>
#include <thread>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
using namespace citlali::cli::input_bindings;
namespace apt = citlali::pipeline::canonical_apt_v2;
using namespace citlali::pipeline;
namespace caller = citlali::rtc_multidetector_tool;
struct LogCounts {
    std::size_t errors = 0;
    std::size_t criticals = 0;
};

std::pair<std::shared_ptr<spdlog::logger>, std::shared_ptr<LogCounts>>
configure_logging() {
    auto counts = std::make_shared<LogCounts>();
    auto console = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
    auto counter = std::make_shared<spdlog::sinks::callback_sink_mt>(
        [counts](const spdlog::details::log_msg &message) {
            if (message.level == spdlog::level::critical) {
                ++counts->criticals;
            } else if (message.level == spdlog::level::err) {
                ++counts->errors;
            }
        });
    std::vector<spdlog::sink_ptr> sinks{console, counter};
    auto logger = std::make_shared<spdlog::logger>(
        "citlali_logger", sinks.begin(), sinks.end());
    logger->set_level(spdlog::level::warn);
    spdlog::register_logger(logger);
    spdlog::set_default_logger(logger);
    return {std::move(logger), std::move(counts)};
}


fs::path checked_file(const YAML::Node &n) {
  const fs::path p=n["path"].as<std::string>();
  require(citlali::utils::sha256_file(p)==n["sha256"].as<std::string>(),"input digest mismatch: "+p.string());
  return p;
}
double field(const auto &row,const std::string &name) {
  auto it=row.fields.find(name);if(it==row.fields.end()) return NAN;
  if(auto value=std::get_if<double>(&it->second)) return *value;
  if(auto value=std::get_if<std::int64_t>(&it->second)) return *value;
  return NAN;
}
std::string yaml_bytes(const YAML::Node &node) {
  YAML::Emitter serialized;serialized.SetDoublePrecision(17);serialized<<node;
  require(serialized.good(),"cannot serialize required YAML");
  return std::string(serialized.c_str())+'\n';
}
void write_yaml(const fs::path &p,const YAML::Node &node,std::string *published_sha=nullptr) {
  const auto bytes=yaml_bytes(node);
  std::ofstream out(p);out<<bytes;out.close();require(bool(out),"required output failed: "+p.string());
  if(published_sha)*published_sha=citlali::utils::sha256(bytes);
}
YAML::Node range(RtcEventRange r) {YAML::Node n;n.push_back(r.first);n.push_back(r.past_last);return n;}
void write_matrix(const fs::path &p,const auto &m) {
  citlali::cli::detail::write_row_major_binary(p,m);
}
std::string native_plane_digest(const NativePairedReadoutMatrix &m) {
  citlali::utils::Sha256 hash;
  hash.update(reinterpret_cast<const std::uint8_t*>(m.data()),m.size()*sizeof(double));
  return hash.finish();
}
}
#include "rtc_receipt_stream.h"
#include "rtc_performance_trace.h"
#include "rtc_array_filter_input.h"
#include "rtc_processing_scan_input.h"
#include "rtc_common_mode_output.h"
#include "rtc_treatment_outcome_output.h"
#include "rtc_consequence_study.h"
#include "cal_pipeline_execution.h"
#include "ptc_pipeline_execution.h"
#include "map_saved_execution.h"
#include "fruit_saved_execution.h"
#include "point_weighted_execution.h"
#include "jinc_ast_execution.h"
#include "point_rtc_probe_execution.h"
#include "point_rtc_probe_scope.h"
#include "point_fixed11_input.h"
#include "rtc_quarantine_input.h"
namespace {
// One observation lifetime, prepared before workers start; only the I/O mutex
// is mutable. Numerical work and detector populations remain network-owned.
struct SharedObservationPreparation {
  const apt::VerifiedBundle &apt;
  const pipeline::CanonicalAptDetectorRelationV2 &relation;
  PreparedProcessingScans processing;
  CalObservationInput cal;
  TelescopeInput telescope;
  std::shared_ptr<const AstScanMotionProduct> motion;
  std::optional<CalObservationInput> bright_track;
  std::string bright_arm;
  citlali::cli::detail::PostNotchAssessment post_notch;
  mutable std::mutex netcdf_io;
};
}
static int execute_successor_network(const fs::path &input_path, const fs::path &output_path,
    citlali::cli::RtcInvocation invocation, std::optional<fs::path> reviewed_selection, citlali::cli::DevelopmentTerminal endpoint, citlali::cli::DevelopmentPtcRequest ptc_request,
    const SharedObservationPreparation *common=nullptr,
    const citlali::cli::NativeRtcOutputLayout::NetworkPaths *prepared_output=nullptr,
    const citlali::cli::NativePtcSetup *prepared_ptc=nullptr,
    const std::string &expected_input_sha256={},const YAML::Node *setup_request=nullptr,
    citlali::cli::detail::PointCalNetwork *point_cal=nullptr,
    citlali::pipeline::RtcWorkerTeam *worker_team=nullptr,
    citlali::cli::detail::RtcWindowSupportPass *support_pass=nullptr,
    const citlali::cli::NativeRtcOutputLayout::NetworkPaths *stable_output=nullptr,
    citlali::cli::detail::PointRtcOptions options={}) {
  using citlali::cli::RtcInvocation;using citlali::cli::DevelopmentTerminal;
  const bool development = invocation == RtcInvocation::development_default;
  std::array<std::string,4> arguments{"citlali",input_path.string(),output_path.string(),
                                   reviewed_selection ? reviewed_selection->string() : ""};
  std::array<char *,4> pointers;
  for(std::size_t i=0;i<arguments.size();++i) pointers[i]=arguments[i].data();
  char **argv=pointers.data(); const int argc=reviewed_selection ? 4 : 3;
  try {
    const auto began=std::chrono::steady_clock::now();
    require(argc==3 || argc==4,"expected input JSON, NEW output directory, optional explicit reviewed-selection YAML");
    require(std::endian::native==std::endian::little,"native binary audit requires little endian");
    std::string config_sha;
    YAML::Node local_request;
    if(setup_request) {
      require(citlali::utils::sha256_file(input_path)==expected_input_sha256,
          "successor.network_request_changed_after_setup");
      config_sha=expected_input_sha256;
    } else {
      MapFileLedger inputs;
      auto parsed=inputs.read_yaml(input_path);
      config_sha=std::move(parsed.first);local_request=std::move(parsed.second);
    }
    const auto &cfg=setup_request ? *setup_request : local_request;
    citlali::cli::detail::require_bracket_cal_route(cfg, development && endpoint==DevelopmentTerminal::cal);
    const auto checked_config_sha=[&] {
      require(citlali::utils::sha256_file(input_path)==config_sha,"successor.network_request_changed_during_execution");
      return config_sha;
    };
    const bool terminal_requested=bool(cfg["terminal_request"]);
    if(terminal_requested) require(cfg["terminal_request"].as<std::string>()=="rtc-only" && cfg["decision_apply"],
        "this bounded caller supports only an explicit RTC-only terminal, never a downstream fallback");
    require(cfg["schema"].as<std::string>()=="rtc-multidetector-experiment-v1","unexpected caller profile");
    if(development) {
      require(terminal_requested && cfg["decision_apply"] && !reviewed_selection,
          "successor.RTC_plan_incomplete: RTC-only completion and existing decision bindings are required");
      require(!cfg["declared_contaminant"] && !cfg["fixed_plan_injections"] &&
          !cfg["common_mode_census"] && !cfg["consequence_study"] &&
          (!cfg["common_mode_health"] || cfg["common_mode_health"].as<std::string>()!="full-network-learn-only"),
          "successor.unsupported_experiment: injections and census-only branches are not development reductions");
      require(!cfg["speed_support_comparison"] || cfg["speed_support_comparison"].as<std::string>()=="both",
          "successor.unsupported_support_policy: comparison masks are not the accepted RTC support policy");
      require(cfg["reassessment_selection"] &&
          cfg["reassessment_selection"]["intent"].as<std::string>()=="retain-development-candidate",
          "successor.selection_unavailable: explicit frozen-plan development selection is required");
    }
    std::optional<citlali::cli::NativePtcConfiguration> local_ptc_config;
    if(development && endpoint==DevelopmentTerminal::ptc && !prepared_ptc)
      local_ptc_config.emplace(YAML::LoadFile(checked_file(cfg["effective_config"]).string()),ptc_request);
    std::optional<citlali::cli::NativeRtcOutputLayout> local_output;
    if (!prepared_output) {
      local_output.emplace(output_path,std::vector<int>{},bool(cfg["decision_apply"]),
                           !development,endpoint);
      prepared_output=&local_output->network(0);
    }
    const fs::path &output=prepared_output->root;
    RtcPerformanceTrace performance(output);
    auto checked=[&](const std::string &key){return checked_file(cfg[key]);};
    // Resolve the PTC request from exact APT array identity before raw ingress.
    // Observation execution has already prepared every network's request.
    std::optional<apt::VerifiedBundle> local_verified;
    std::optional<pipeline::CanonicalAptDetectorRelationV2> local_relation;
    std::optional<citlali::cli::NativePtcSetup> local_ptc;
    if(local_ptc_config) {
      local_verified=apt::verify_bundle_filesystem(checked("manifest"),true);
      local_relation=pipeline::admit_canonical_apt_detector_relation_v2(*local_verified);
      const auto binding=std::find_if(local_relation->bindings().begin(),local_relation->bindings().end(),
          [&](const auto &b){return b.network==cfg["network"].as<int>();});
      require(binding!=local_relation->bindings().end(),"native network has no exact APT array binding");
      local_ptc.emplace(local_ptc_config->resolve(cfg,binding->array));
      prepared_ptc=&*local_ptc;
    }
    if(development && !common) {
      auto setup=citlali::cli::native_setup_record(cfg,endpoint,*prepared_output,prepared_ptc);
      setup["source_revision"]=std::string(CITLALI_GIT_REVISION);
      write_yaml(output/"setup.yaml",setup);
      citlali::cli::log_native_run_summary(citlali::cli::native_setup_summary(setup));
    }
    const auto raw_path = checked("raw"), tune_path = checked("tune"),
               manifest = checked("manifest");
    const bool direct=cfg["native_source"] && cfg["native_source"].as<std::string>()=="exact-raw-kids-v1";
    require(!cfg["native_source"] || direct,"unsupported native producer input");
    require(!direct || !cfg["audit_receipt"],"raw and sample receipt are competing input authorities");
    YAML::Node prior;
    if(!direct) {
    const auto prior_receipt_path = checked("audit_receipt");
    prior = YAML::LoadFile(prior_receipt_path.string());
    require(prior["raw_sha256"].as<std::string>() ==
                    citlali::utils::sha256_file(raw_path) &&
                prior["tune_sha256"].as<std::string>() ==
                    citlali::utils::sha256_file(tune_path) &&
                prior["manifest_sha256"].as<std::string>() ==
                    citlali::utils::sha256_file(manifest),
            "audit raw/Tune/APT binding mismatch");
    }
    // The ordinary CLI already owns its logger and run lifetime. Only the
    // standalone comparison entry needs the historical logging setup.
    if (!development) (void)configure_logging();
    performance.mark("input_digests_verified");
    if(!common && !local_verified)local_verified=apt::verify_bundle_filesystem(manifest,true);
    const auto &verified=common?common->apt:*local_verified;
    if(!common && !local_relation)local_relation=pipeline::admit_canonical_apt_detector_relation_v2(verified);
    const auto &relation=common?common->relation:*local_relation;
    const auto &apt_identity=citlali::cli::detail::admitted_apt_identity(verified,manifest,
        cfg["manifest"]["sha256"].as<std::string>());
    performance.mark("APT_verified_and_bound");
    // NetCDF/HDF5 readers are serialized within this process. Once closed,
    // each worker owns its numerical arrays and proceeds independently.
    std::unique_lock<std::mutex> io_lock;
    if(common)io_lock=std::unique_lock<std::mutex>(common->netcdf_io);
    netCDF::NcFile raw_file(raw_path.string(), netCDF::NcFile::read);
    const auto nw =
        read_netcdf_scalar<int>(raw_file, "Header.Toltec.RoachIndex");
    const auto obs = read_netcdf_scalar<int>(raw_file, "Header.Toltec.ObsNum");
    const auto sub =
        read_netcdf_scalar<int>(raw_file, "Header.Toltec.SubObsNum");
    const auto scan =
        read_netcdf_scalar<int>(raw_file, "Header.Toltec.ScanNum");
    require(cfg["network"].as<int>()==nw && cfg["observation"].as<int>()==obs,"requested raw scope mismatch");
    const bool reference=cfg["development_reference"] && cfg["development_reference"].as<std::string>()=="bright-point-base-v1";
    const bool configured=citlali::cli::detail::configured_map_scope(cfg,obs,sub,scan);
    if(stable_output)
      require(support_pass && point_cal && cfg["window_support"] &&
              citlali::cli::detail::configured_point_scope(cfg,obs,sub,scan),
              "RTC support: continuation requires configured POINT");
    std::optional<double> reentry_interval;
    const char *trial=std::getenv("CITLALI_POINT_REENTRY");
    if(trial && citlali::cli::detail::configured_point_scope(cfg,obs,sub,scan))
      require(std::string_view(trial)=="paired-v1" && support_pass && point_cal && cfg["window_support"],
              "POINT reentry trial needs ordinary configured acquisition screening");
    if(cfg["window_support"])
      require(support_pass && configured && common && development && endpoint==DevelopmentTerminal::cal &&
          cfg["window_support"].as<std::string>()==rtc_window_support_policy && !cfg["rtc_whole_run_quarantine"] &&
          !cfg["point_transfer_runtime_profile"] && !cfg["rtc_source_probe"],
          "unsupported RTC acquisition support policy, route or experiment");
    if(cfg["disturbance_exclusion"])require(configured && development &&
        cfg["disturbance_exclusion"].as<std::string>()==RtcDisturbanceExclusionPlan::identity &&
        !cfg["point_transfer_runtime_profile"] && !cfg["rtc_whole_run_quarantine"] && !cfg["rtc_source_probe"],
        "unsupported disturbance policy or invocation scope");
    require(!citlali::cli::detail::configured_map_request(cfg) || configured,"configured POINT acquisition differs");
    const bool oof=citlali::cli::detail::oof_network_scope(cfg,obs,sub,scan,nw);
    require(!citlali::cli::detail::oof_request(cfg) || oof,"OOF network identity outside bounded scan-1 scope");
    if(oof) require(!cfg["rtc_source_probe"] && !cfg["point_transfer_runtime_profile"] && !cfg["rtc_whole_run_quarantine"] && !cfg["rtc_point_run_selection"],"POINT-only experiment field in OOF");
    if(development) require((oof || ((reference || configured || obs==152390 || obs==152389 || (obs==152430 && (nw==11 || nw==12))) && sub==0 && scan==2 && nw>=0 && nw<13)) &&
        ((obs==152390 && nw==12) || cfg["filter_plan"]),
        "successor.unsupported_native_domain: selected POINT or 152390/0/2 requires an explicit array plan outside the preserved network12 input; no legacy fallback");
    require(obs == relation.observation().observation &&
                sub == relation.observation().subobservation &&
                scan == relation.observation().scan,
            "raw observation differs from exact APT relation");
    const auto found = std::find_if(
        relation.raw_sources().begin(), relation.raw_sources().end(),
        [&](const auto &s) { return s.network == nw; });
    require(found != relation.raw_sources().end(),
            "APT does not bind input network");
    const auto source = *found;
    verify_raw_file(raw_path, source);
    const auto rows = static_cast<std::int64_t>(
        raw_file.getVar("Data.Toltec.Is").getDim(0).getSize());
    const auto tune_digest = "sha256:" + citlali::utils::sha256_file(tune_path);
    const auto kmp = std::find_if(
        verified.sources.begin(), verified.sources.end(), [&](const auto &s) {
          return s.role == apt::SourceRole::kmp && s.network == nw;
        });
    require(kmp != verified.sources.end() &&
                kmp->content_sha256 == tune_digest &&
                kmp->byte_count == fs::file_size(tune_path),
            "Tune report differs from exact APT KMP source binding");
    const auto tune = read_tune_facts(tune_path, source.channel_count);
    require(tune.observation ==
                    read_netcdf_scalar<int>(raw_file,
                                            "Header.Toltec.TargSweepObsNum") &&
                tune.subobservation ==
                    read_netcdf_scalar<int>(
                        raw_file, "Header.Toltec.TargSweepSubObsNum") &&
                tune.scan == read_netcdf_scalar<int>(
                                 raw_file, "Header.Toltec.TargSweepScanNum") &&
                tune.network == nw,
            "Tune report differs from raw header's calibration relation");
    double fpga = 0, hz = 0;
    std::int64_t accum = 0;
    std::shared_ptr<const pipeline::NativeNetworkAlignment> timing;
    // A standalone fresh network must use the same complete timing population
    // as observation execution, including for projection back onto scan slots.
    std::optional<PreparedProcessingScans> local_clocks;
    const auto *clocks=common ? &common->processing : nullptr;
    if(!clocks && cfg["decision_apply"] && cfg["decision_apply"]["processing_request"]) {
      local_clocks.emplace(prepare_processing_scans(cfg,
          pipeline::NativeObservationScope{obs,sub,scan},verified,performance));
      clocks=&*local_clocks;
    }
    if(clocks) {
      std::tie(fpga,hz,accum)=clocks->cadence.at(nw);
      timing=clocks->native_timing.at(nw);
    } else {
      auto ts=read_timestamp_slice(raw_path,0,rows,fpga,hz,accum);
      timing=std::make_shared<const pipeline::NativeNetworkAlignment>(
          pipeline::make_native_network_alignment(nw,0,ts,fpga,0.0));
    }
    require(fpga>0 && hz>0 && accum>0 && tune.accumulation_length>0,"invalid producer cadence");
    const double duration=static_cast<double>(accum)/fpga;
    if(trial && citlali::cli::detail::configured_point_scope(cfg,obs,sub,scan))reentry_interval=duration;
    require(std::abs(duration-1/hz)<=8*std::numeric_limits<double>::epsilon()*duration,
            "producer cadence fields disagree");
    raw_file.close();
    NetworkInput input{
        source,     raw_path, tune_path, citlali::utils::sha256_file(tune_path),
        fpga,       hz,       accum,     tune.accumulation_length,
        tune.valid, timing};
    const bool full_health=cfg["common_mode_health"] && cfg["common_mode_health"].as<std::string>()=="full-network-learn-only";
    const bool census = bool(cfg["common_mode_census"]);
    if (census) {
      require(full_health && nw == 0 && (obs == 152390 || obs == 152392) && argc == 3 &&
                  !cfg["declared_contaminant"], "census is bounded original network0 Learn-only");
      const auto selection = YAML::LoadFile(checked_file(cfg["common_mode_census"]["selection"]).string());
      require(selection["schema"].as<std::string>() == "rtc-common-mode-repeatability-selection-v1" &&
                  selection["selected_before_new_health_results"].as<bool>(), "census selection was not frozen");
      std::size_t matches=0;
      for (const auto &entry : selection["observations"])
        if (entry["observation"].as<int>() == obs) {
          ++matches;
          for (const auto &key : {"raw", "tune", "manifest", "telescope"})
            require(entry[key]["sha256"].as<std::string>() == cfg[key]["sha256"].as<std::string>(),
                    "census input differs from frozen selection");
        }
      require(matches==1,"census observation absent or duplicated in selection");
    }
    require((oof || ((obs == 152390 || (development && (reference || configured || obs == 152389 || obs == 152430)) || (census && obs == 152392)) && sub == 0 && scan == 2)) &&
            (nw == 12 || (full_health && nw == 0) || (development && cfg["filter_plan"])),
            "bounded caller requires selected 152389/152390 development scope or preserved comparison scope");
    const auto network_binding=std::find_if(relation.bindings().begin(),relation.bindings().end(),
        [&](const auto &b){return b.network==nw;});
    require(network_binding!=relation.bindings().end(),"native network has no exact APT array binding");
    const int health_array=network_binding->array;
    std::optional<citlali::cli::detail::RtcArrayFilterInput> filter_input;
    if(cfg["filter_plan"]) {
      require(!cfg["fir"] && !cfg["lowpass_identity"],"explicit filter artifact and inline coefficients are competing authorities");
      filter_input=citlali::cli::detail::read_rtc_array_filter(YAML::LoadFile(checked_file(cfg["filter_plan"]).string()),health_array);
    }
    if(!direct)require(rows == prior["rows"].as<std::int64_t>() &&
                nw == prior["network"].as<int>() &&
                source.channel_count == prior["channels"].as<int>(),
            "audit shape/scope mismatch");
    std::vector<int> channels;
    std::vector<std::string> sample_hashes;
    require(cfg["detectors"].IsSequence() && cfg["detectors"].size() >= 2,
            "multi-detector caller requires explicit simultaneous columns");
    NativePairedReadoutMatrix x(rows, cfg["detectors"].size()), r(rows, cfg["detectors"].size());
    std::vector<NativeReadoutCoordinateState> xs(rows*x.cols(),
        NativeReadoutCoordinateState::measured(true,false,true,false)), rs(xs);
    if(direct) {
      for(const auto &entry:cfg["detectors"])require(!entry["samples"],"raw ingress cannot accept substitute sample files");
      auto raw=citlali::compat::kidscpp::read_raw_timestream_slice(raw_path,
          tula::container_utils::IndexSlice{0,static_cast<Eigen::Index>(rows),std::nullopt});
      if(io_lock.owns_lock())io_lock.unlock();
      TemporaryDirectory tunes;
      const auto normalized=normalized_tune_report(input,tunes.path());
      kids::TimeStreamSolver solver(kids::TimeStreamSolver::Config{
          {"fitreportfile",normalized.string()},{"exmode",std::string{"seq"}},{"extra_output",false}});
      auto solved=solver(raw);
      require(solved.data_out.xs.data.rows()==rows && solved.data_out.xs.data.cols()==source.channel_count &&
          solved.data_out.rs.data.rows()==rows && solved.data_out.rs.data.cols()==source.channel_count,
          "original paired solver shape mismatch");
      for(std::size_t d=0;d<cfg["detectors"].size();++d) {
        const int channel=cfg["detectors"][d]["channel"].as<int>();
        require(channel>=0 && channel<source.channel_count && (channels.empty() || channel>channels.back()),
                "projected channels must be unique and sorted native channels");
        channels.push_back(channel);citlali::utils::Sha256 hash;
        for(std::int64_t row=0;row<rows;++row) {
          x(row,d)=solved.data_out.xs.data(row,channel);r(row,d)=solved.data_out.rs.data(row,channel);
          const auto cell=static_cast<std::size_t>(row*x.cols()+d);
          xs[cell]=NativeReadoutCoordinateState::measured(true,tune.valid[channel] && std::isfinite(x(row,d)),true,std::isfinite(x(row,d)));
          rs[cell]=NativeReadoutCoordinateState::measured(true,tune.valid[channel] && std::isfinite(r(row,d)),true,std::isfinite(r(row,d)));
          const std::array<double,4> a{x(row,d),r(row,d),double(xs[cell].valid()),double(rs[cell].valid())};
          hash.update(reinterpret_cast<const std::uint8_t*>(a.data()),sizeof(a));
        }
        sample_hashes.push_back(hash.finish());
      }
    } else {
      if(io_lock.owns_lock())io_lock.unlock();
    for (std::size_t d=0; d<cfg["detectors"].size(); ++d) {
      const auto entry=cfg["detectors"][d];
      const int channel=entry["channel"].as<int>();
      require(channel>=0 && channel<source.channel_count &&
                  (channels.empty() || channel>channels.back()),
              "projected channels must be unique and sorted native channels");
      const auto path=checked_file(entry["samples"]);
      require(path.filename()=="samples-"+std::to_string(channel)+".f64" &&
                  fs::file_size(path)==static_cast<std::uintmax_t>(rows)*32,
              "audit column filename or size mismatch");
      channels.push_back(channel);
      sample_hashes.push_back(citlali::utils::sha256_file(path));
      std::ifstream stream(path,std::ios::binary);
      for(std::int64_t row=0; row<rows; ++row) {
        std::array<double,4> a;
        stream.read(reinterpret_cast<char*>(a.data()),32);
        require(bool(stream),"audit sample read failed");
        x(row,d)=a[0];r(row,d)=a[1];
        require((a[2]==0 || a[2]==1) && (a[3]==0 || a[3]==1),"audit state malformed");
        const auto cell=static_cast<std::size_t>(row*x.cols()+d);
        xs[cell]=NativeReadoutCoordinateState::measured(true,tune.valid[channel] && std::isfinite(a[0]),true,std::isfinite(a[0]));
        rs[cell]=NativeReadoutCoordinateState::measured(true,tune.valid[channel] && std::isfinite(a[1]),true,std::isfinite(a[1]));
        require(xs[cell].valid()==(a[2]!=0) && rs[cell].valid()==(a[3]!=0),
                "export differs from exact producer state convention");
      }
    }
    }
    performance.mark("native_samples_loaded");
    YAML::Node contaminant_record;
    if(cfg["declared_contaminant"]){
      const auto model=cfg["declared_contaminant"];
      const int channel=model["channel"].as<int>();
      const auto it=std::find(channels.begin(),channels.end(),channel);
      require(it!=channels.end(),"contaminant target outside cohort");
      const auto d=it-channels.begin();const auto row=model["native_row"].as<std::int64_t>();
      require(row>0 && row+1<rows && xs[row*x.cols()+d].valid() && rs[row*x.cols()+d].valid(),
        "contaminant requires originally usable paired support");
      const double dx=model["x_delta"].as<double>(),dr=model["r_delta"].as<double>();
      require(std::isfinite(dx) && std::isfinite(dr) && dx!=0 && dr!=0,"invalid declared paired contaminant");
      contaminant_record=YAML::Clone(model);contaminant_record["original_x"]=x(row,d);contaminant_record["original_r"]=r(row,d);
      x(row,d)+=dx;r(row,d)+=dr;
    }
    auto original_x_digest=native_plane_digest(x);const auto original_r_digest=native_plane_digest(r);
    performance.array("original_xr_values",2*x.size(),sizeof(double),2);
    performance.array("original_coordinate_states",2*xs.size(),sizeof(NativeReadoutCoordinateState),2);
    performance.array("verification_xr_digests",2*64,sizeof(char),2);
    auto config = load_runtime_config(checked("effective_config"));
    require(config.interface_offset_present[nw] &&
                config.interface_offsets_sec[nw] == 0,
            "audit and AST timing require the accepted zero network offset");
    auto mapping = std::make_shared<pipeline::NativeReadoutMappingAuthority>(
        *mapping_identity(input, config));
    mapping->applicability_domain_id =
        "observation=" + std::to_string(obs) + ":network=" + std::to_string(nw);
    mapping->event_time_epoch_meaning_id =
        "producer-native-clock+exact-effective-zero-interface-offset:accepted-"
        "AST-mapping";
    std::string projection;
    for(std::size_t d=0;d<channels.size();++d)
      projection+=std::to_string(channels[d])+":"+sample_hashes[d]+"\n";
    mapping->paired_xr_record_id += ":exact-simultaneous-column-projection:sha256:"+
        citlali::utils::sha256(projection);
    if(cfg["declared_contaminant"])mapping->paired_xr_record_id+=":declared-contaminant:"+
        checked_config_sha();
    mapping->timing_uncertainty_state_id =
        "unquantified:uniform-average-center-trial:rtc-native-readout-uniform-"
        "average-assumption-v1";
    // The owner-approved uniform-average assumption remains provisional.
    // AST uses the recovered effective zero interface offset; the readout
    // midpoint/boxcar remains the explicit provisional owner assumption.
    auto axis = occurrence_axis(input, 0, rows,
                                NativeEventTimeRole::integration_center);
    const auto runs = axis->contiguous_runs();
    if(direct) {
      double max_ulp=0;
      for(std::int64_t row=0;row<rows;++row) {
        const auto t=axis->native_identity(row).reconstructed_time_unix_sec();
        max_ulp=std::max(max_ulp,std::nextafter(t,INFINITY)-t);
      }
      prior["roundoff_bound_fraction"]=4*max_ulp/duration;
    }
    const auto all_detectors=detector_axis(relation,input);
    std::vector<NativeReadoutDetectorBinding> detectors;
    std::vector<double> factors;
    std::vector<bool> peer_good;
    std::vector<std::pair<double,double>> bright_geometry;
    for(std::size_t d=0;d<channels.size();++d) {
      auto binding=all_detectors.at(channels[d]);binding.storage_column=d;
      detectors.push_back(std::move(binding));
      const auto aptrow=std::find_if(verified.apt.rows.begin(),verified.apt.rows.end(),
          [&](const auto &a){return a.network==nw && a.channel==channels[d];});
      require(aptrow!=verified.apt.rows.end() && aptrow->array==health_array,"projection must bind exact within-network APT array rows");
      factors.push_back(field(*aptrow,"flxscale"));
      if(common && common->bright_track) {
        const auto edge=std::find_if(relation.bindings().begin(),relation.bindings().end(),
            [&](const auto &b){return b.network==nw && b.channel==channels[d];});
        require(edge!=relation.bindings().end() && edge->output_uid==aptrow->uid,"POINT crossing APT differs");
        if(edge->disposition==apt::RelationDisposition::matched && tune.valid[channels[d]])
          bright_geometry.emplace_back(field(*aptrow,"x_t"),field(*aptrow,"y_t"));
        else bright_geometry.emplace_back(NAN,NAN);
      }
      peer_good.push_back(field(*aptrow,"flag")==0 && field(*aptrow,"flag2")==0);
    }
    std::vector<bool> entering_exclusions;
    if(stable_output)
      entering_exclusions=support_pass->frozen ? support_pass->excluded : std::vector<bool>(channels.size(),false);
    if(support_pass && support_pass->frozen) {
      const auto &roster=support_pass->receipt["roster"];
      require(channels.size()==roster.size() && channels.size()==support_pass->excluded.size() &&
              support_pass->receipt["original_parent"].as<std::string>()==mapping->paired_xr_record_id &&
              support_pass->receipt["input_sha256"].as<std::string>()==checked_config_sha(),
              "RTC support: frozen acquisition differs at recomputation");
      for(std::size_t d=0;d<channels.size();++d) {
        require(roster[d]["detector_occurrence"].as<std::string>()==detectors[d].detector_occurrence_id &&
            roster[d]["channel"].as<int>()==channels[d] &&
            (roster[d]["state"].as<std::string>()=="prior_ineligible")==!tune.valid[channels[d]],
            "RTC support: frozen detector identity or upstream eligibility changed");
        if(support_pass->excluded[d]) peer_good[d]=false;
      }
    }
    std::vector<std::uint32_t> quarantine;
    std::optional<fs::path> quarantine_path;
    if(cfg["rtc_whole_run_quarantine"]) {
      require(development && common && reference && cfg["rtc_source_probe"],
              "RTC quarantine requires bounded original-input POINT route");
      quarantine_path=checked_file(cfg["rtc_whole_run_quarantine"]);
      require(citlali::utils::sha256_file(*quarantine_path)==citlali::cli::detail::rtc_quarantine_digest,
              "RTC quarantine differs from frozen pre-Q manifest");
      std::vector<std::uint32_t> bound_channels(channels.begin(),channels.end());
      std::vector<std::string> occurrences;for(const auto &d:detectors)occurrences.push_back(d.detector_occurrence_id);
      std::vector<std::pair<std::int64_t,std::int64_t>> physical_runs;
      for(const auto &r:runs)physical_runs.emplace_back(r.first_native_row,r.past_last_native_row);
      quarantine=citlali::cli::detail::read_rtc_quarantine(YAML::LoadFile(quarantine_path->string()),
          obs,sub,scan,nw,health_array,bound_channels,occurrences,physical_runs);
    }
    std::vector<NativePairedReadoutNetwork> networks;
    networks.push_back(NativePairedReadoutNetwork::admit(axis,detectors,mapping,
        std::move(x),std::move(r),std::move(xs),std::move(rs)));
    auto parent = std::make_shared<const NativePairedReadoutObservation>(
        NativePairedReadoutObservation::admit(
            NativeObservationScope{obs, sub, scan}, {nw}, std::move(networks)));
    YAML::Node source_probe_record;
    std::shared_ptr<const RtcPointRunSelectionPlan> point_rejection;
    if(cfg["point_transfer_runtime_profile"]) {
      require(cfg["point_transfer_runtime_profile"].as<std::string>()=="point-transfer-runtime-2026-09-29-v1" &&
          cfg["rtc_source_probe"] && cfg["rtc_source_probe"]["authority"].as<std::string>()=="owner-RTC-point-transfer-2026-09-28" &&
          citlali::cli::detail::point_rtc_probe_route_allowed(development,common!=nullptr,
              reference,obs,sub,scan,nw,health_array,"owner-RTC-point-transfer-2026-09-28"),
          "RTC transfer runtime profile outside approved scope");
    }
    require(!cfg["rtc_point_run_selection"] || (cfg["rtc_source_probe"] && !cfg["rtc_whole_run_quarantine"]),"RTC point rejection requires original-domain probe and no manual list");
    if(cfg["rtc_source_probe"]) {
      require(citlali::cli::detail::point_rtc_probe_route_allowed(development,common!=nullptr,
          reference,obs,sub,scan,nw,health_array,cfg["rtc_source_probe"]["authority"].as<std::string>()),
          "pre-RTC source probe outside bounded original POINT route");
      performance.mark("source_probe_start");
      auto probe=execute_point_rtc_probe(parent,cfg,verified,relation,channels,common->cal,
          common->motion,output);
      parent=std::move(probe.parent);source_probe_record=probe.receipt;point_rejection=std::move(probe.rejection);
      mapping=std::make_shared<NativeReadoutMappingAuthority>(parent->network(nw).mapping_authority());
      original_x_digest=native_plane_digest(parent->network(nw).values(NativeReadoutCoordinate::x));
      require(original_r_digest==native_plane_digest(parent->network(nw).values(NativeReadoutCoordinate::r)),
          "x-only probe changed original r");
      performance.mark("source_probe_complete");
    }
    std::optional<RtcDeclaredContaminant> declared_contaminant;
    if(cfg["declared_contaminant"]){
      const auto m=cfg["declared_contaminant"];const auto row=m["native_row"].as<std::int64_t>();
      const auto d=std::find(channels.begin(),channels.end(),m["channel"].as<int>())-channels.begin();
      const auto reference=checked_file(m["reference_receipt"]);
      const auto ref=YAML::LoadFile(reference.string());
      const auto reference_configuration=checked_file(m["reference_configuration"]);
      auto unmodified_config=YAML::Clone(cfg);unmodified_config.remove("declared_contaminant");
      require(ref["source_revision"].as<std::string>()==std::string(CITLALI_GIT_REVISION) &&
        ref["configuration_sha256"].as<std::string>()==citlali::utils::sha256_file(reference_configuration) &&
        YAML::Dump(unmodified_config)==YAML::Dump(YAML::LoadFile(reference_configuration.string())),
        "declared contaminant may not alter the untouched reference configuration");
      require(ref["Apply_performed"].as<bool>() && ref["original_pair_unchanged"].as<bool>() &&
        ref["original_parent"].as<std::string>()+":declared-contaminant:"+checked_config_sha()==mapping->paired_xr_record_id,
        "contaminant does not identify its untouched applied reference");
      declared_contaminant=RtcDeclaredContaminant{parent,nw,static_cast<std::uint32_t>(d),{row,row+1},
        "sha256:"+citlali::utils::sha256_file(reference),"one-occurrence-additive-x-and-r-test-contaminant;not-a-sky-injection"};
    }
    auto val=ValSnapshot::initial(parent);
    auto view=NativePairedReadoutView::full(parent);
    std::optional<RecoveredProcessingScans> recovered_scans;
    if(cfg["decision_apply"]) recovered_scans=recover_processing_scans(cfg,parent,verified,nw,performance,clocks);
    require(cfg["source_protection_authority"] && cfg["source_protection_authority"].IsScalar(),
        "successor.source_protection_selection_required: no observation-specific treatment selected");
    const auto protection_authority=cfg["source_protection_authority"].as<std::string>();
    if (oof) require(protection_authority==citlali::cli::detail::oof_no_mask_authority,"OOF requires explicit cold-M0 no-spatial-mask authority");
    else if (citlali::cli::detail::configured_bracket_request(cfg))
        require(configured && protection_authority=="bracket-science-m0-inherited-no-mask-v1",
                "bracket SCIENCE requires the inherited RTC no-mask treatment");
    else if (obs == 152390 || (development && (reference || configured || obs == 152389 || obs == 152430))) caller::require_no_mask_scope(parent->scope(),protection_authority,reference,configured);
    else require(census && protection_authority == "rtc-census-source-membership-unavailable",
                 "repeat source membership must remain unavailable");
    auto protection=RtcSpikeSourceProtection::admit(parent,protection_authority,
                        (oof || obs==152390 || (development && (reference || configured || obs==152389 || obs==152430))) ? RtcSpikeProtection::outside_source : RtcSpikeProtection::unavailable);
    std::shared_ptr<const AstScanMotionNetworkView> motion;
    if(argc==4 || recovered_scans){
      const auto telescope=common?common->telescope:load_telescope(checked("telescope"),parent->scope(), {
          .bounded_repeat_census = census && obs==152392,
          .bounded_point_map = development && (reference || configured || oof || obs==152389 || obs==152430),
          .configured_digest = (reference || configured || oof)?cfg["telescope"]["sha256"].as<std::string>():"",
          .bounded_oof = oof,
          .bracket_science = citlali::cli::detail::configured_bracket_request(cfg)});
      const auto motion_identity = (reference || configured || oof) ? AstScanMotionIdentityBinding{std::uint64_t(obs)*10000+1,std::uint64_t(obs)*10000+2,std::uint64_t(obs)*10000+3,std::uint64_t(obs)*10000+4} : census && obs==152392
          ? AstScanMotionIdentityBinding{1523920001,1523920002,1523920003,1523920004}
          : obs==152430 ? AstScanMotionIdentityBinding{1524300001,1524300002,1524300003,1524300004}
          : obs==152389 ? AstScanMotionIdentityBinding{1523890001,1523890002,1523890003,1523890004}
          : ast_identity_binding;
      auto ast=common?common->motion:build_ast_scan_motion_product(telescope.source,motion_identity);
      const auto accepted_ast=YAML::LoadFile(checked("ast_acceptance").string());
      if (development && (reference || configured || oof || obs == 152389 || obs == 152430)) {
        require(accepted_ast["schema"].as<std::string>()=="citlali-ast-motion-source-binding-v1" &&
          accepted_ast["authority_policy_id"].as<std::string>()==std::string(ast_scan_motion_policy_id) &&
          accepted_ast["observation"].as<int>()==obs && accepted_ast["subobservation"].as<int>()==sub &&
          accepted_ast["scan"].as<int>()==scan && accepted_ast["telescope"]["sha256"].as<std::string>()==telescope.sha256,
          "POINT AST source binding differs from actual telescope/policy/scope");
      } else if (census && obs == 152392) {
        require(accepted_ast["schema"].as<std::string>() == "citlali-wp7-rtc-filter-fixture-census-v3" &&
                    accepted_ast["source_revision"].as<std::string>() == "adbc013e2d4287fb5a32db8bc7f2b0112c1c88d7" &&
                    accepted_ast["observation"].as<int>() == obs &&
                    accepted_ast["telescope_ast"]["policy_id"].as<std::string>() == std::string(ast_scan_motion_policy_id),
                "repeat AST evidence differs from accepted scope/policy");
        std::size_t matches=0;
        for (const auto &entry : accepted_ast["inputs"])
          if (entry["role"].as<std::string>() == "telescope") {
            ++matches;
            require(entry["sha256"].as<std::string>() == telescope.sha256,
                    "repeat telescope differs from accepted motion census");
          }
        require(matches==1,"repeat AST requires one exact telescope input");
      } else require(accepted_ast["source_revision"].as<std::string>()=="adbc013e2d4287fb5a32db8bc7f2b0112c1c88d7" &&
          accepted_ast["authority_policy_id"].as<std::string>()==std::string(ast_scan_motion_policy_id) &&
          accepted_ast["observation"].as<int>()==obs &&
          accepted_ast["telescope"]["sha256"].as<std::string>()==telescope.sha256,
          "AST acceptance differs from exact telescope/policy/scope");
      motion=AstScanMotionNetworkView::admit(ast,timing);
    }
    performance.array("shared_native_occurrence_axis",axis->occurrence_count(),sizeof(NativePairedReadoutOccurrenceBinding),1);
    performance.mark("ingress_complete");
    const auto ingress_finished=std::chrono::steady_clock::now();
    double learn_seconds=0,consider_seconds=0;
    auto measure=[](double &seconds,auto operation){const auto at=std::chrono::steady_clock::now();
      auto result=operation();seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-at).count();return result;};
    performance.mark("spike_screen_start");
    auto spikes=measure(learn_seconds,[&]{return learn_rtc_spike_candidates(view,val,protection,1);});
    if(support_pass) {
      for(const auto &block:spikes->blocks())for(const auto &coordinate:block.coordinates) {
        const auto fatal=RtcSpikeNoiseCause::admitted_nonfinite | RtcSpikeNoiseCause::arithmetic_nonfinite;
        require(!(unsigned(coordinate.cause)&unsigned(fatal)), "RTC support: invalid arithmetic in original spike screen");
      }
      if(support_pass->frozen && std::any_of(support_pass->excluded.begin(),support_pass->excluded.end(),[](bool v){return v;}))
        spikes=spikes->without_event_seeds(nw,support_pass->excluded);
    }
    performance.mark("spike_screen_complete");
    std::shared_ptr<const RtcCommonModeEvidence> health;
    double health_seconds=0;
    if(cfg["common_mode_health"]) {
      require(recovered_scans.has_value() && motion,"health needs the existing processing and motion binding");
      RtcCommonModeDomain domain;domain.network=nw;domain.scans=recovered_scans->projection.binding;
      domain.motion=motion;domain.population_authority="exact-APT-flag=flag2=0-and-Tune-valid:"+apt_identity;
      domain.array=static_cast<RtcOpticalArray>(health_array);domain.nominal_interval_seconds=duration;
      domain.speed_ceiling_arcsec_per_sec=235;domain.output_factor=filter_input ? filter_input->factor : 2;
      for(std::size_t d=0;d<channels.size();++d)domain.members.push_back({detectors[d].detector_occurrence_id,peer_good[d] && tune.valid[channels[d]],factors[d]});
      health=measure(health_seconds,[&]{return RtcCommonModeEvidence::learn(spikes,std::move(domain),30);});
      if(cfg["common_mode_health"].as<std::string>()=="full-network-learn-only") {
        require(channels.size()==static_cast<std::size_t>(source.channel_count),"health replay requires full network");
        auto native=ValNativeRealization::create(parent,{ValProducer::align,1},1,ValNativeProductRole::original_input,nw);
        auto identity=RtcSpectralInputIdentity::bind(native,val,view->span(nw),RtcSpectralInputStage::original_reference,"exact-simultaneous-audit-original-projection",1);
        auto spectra=measure(learn_seconds,[&]{return RtcNativeSpectralEvidence::learn_initial(spikes,{identity},{{nw,"audit-four-epoch-ULP-arithmetic-envelope",duration,prior["roundoff_bound_fraction"].as<double>()}},18);});
        auto lines=RtcLinePowerEvidence::learn(spectra,val,RtcLinePowerProfile::initial_2_hz,19);
        std::vector<std::uint32_t> fixed_targets;
        if (census) {
          const auto selection=YAML::LoadFile(checked_file(cfg["common_mode_census"]["selection"]).string());
          for (const auto &target:selection["follow_targets"]) {
            const auto channel=target[obs==152390 ? "baseline_channel" : "repeat_channel"];
            if (channel.IsNull()) continue;
            const auto it=std::find(channels.begin(),channels.end(),channel.as<int>());
            require(it!=channels.end(),"follow target absent from exact inventory");
            fixed_targets.push_back(it-channels.begin());
          }
        }
        export_health(output/"health",health,lines,channels,cfg,argv[1],health_seconds,
                      census ? &fixed_targets : nullptr);
        if (census) export_census_reference_checks(output,health,lines,channels,cfg,argv[1],fixed_targets);
        write_yaml(output/"processing-scans.yaml",recovered_scans->receipt);
        performance.mark("health_exports_written");
        const auto &net=parent->network(nw);
        require(original_x_digest==native_plane_digest(net.values(NativeReadoutCoordinate::x)) &&
            original_r_digest==native_plane_digest(net.values(NativeReadoutCoordinate::r)),"health changed original pair");
        YAML::Node receipt;receipt["source_revision"]=std::string(CITLALI_GIT_REVISION);receipt["configuration_sha256"]=checked_config_sha();
        performance.mark("original_pair_verified_unchanged");
        receipt["original_pair_unchanged"]=true;receipt["Apply_performed"]=false;receipt["production_filtering_active"]=false;
        receipt["status"]="PASS-full-network-diagnostic-only";receipt["rows"]=rows;receipt["detectors"]=channels.size();receipt["network"]=nw;receipt["native_integration_seconds"]=duration;
        receipt["ingress_seconds"]=std::chrono::duration<double>(ingress_finished-began).count();receipt["existing_learn_seconds"]=learn_seconds;
        receipt["total_seconds"]=std::chrono::duration<double>(std::chrono::steady_clock::now()-began).count();write_yaml(output/"receipt.yaml",receipt);
        std::cout<<"PASS-full-network-diagnostic-only"<<std::endl;return 0;
      }
      require(cfg["common_mode_health"].as<std::string>()=="report-and-continue","unknown bounded health mode");
    }
    std::vector<RtcEventPeerEligibility> peers;
    for(std::uint32_t d=0;d<channels.size();++d)
      peers.push_back({nw,d,detectors[d].detector_occurrence_id,
                       peer_good[d] && tune.valid[channels[d]]});
    auto peer_authority="exact-projected-APT-population:flag=flag2=0:Tune-valid:"+apt_identity;
    if(support_pass && (support_pass->frozen || stable_output)) {
      std::string exclusions;
      // A first-pass fixed point also needs the final, empty-mask identity.
      for(std::size_t d=0;d<support_pass->excluded.size();++d)if(support_pass->excluded[d])
        exclusions+=detectors[d].detector_occurrence_id+"\n";
      peer_authority+=":window-support:"+citlali::utils::sha256(exclusions);
    }
    auto peer=RtcEventPeerPopulation::admit(spikes,peer_authority,std::move(peers));
    const bool ordinary_point = point_cal && support_pass &&
        citlali::cli::detail::configured_point_scope(cfg,obs,sub,scan);
    const bool transient_trial = ordinary_point && options.trace;
    const std::string_view treatment = ordinary_point ? options.transient : "full";
    const bool format_reports = treatment=="full";
    RtcPeerExecution peer_execution{worker_team};
    peer_execution.collect_correlations = treatment!="compact";
    auto event_evidence=measure(learn_seconds,[&]{return learn_rtc_event_assessment(spikes,peer,2,&peer_execution);});
    performance.detector_peer_work(peer_execution.detector_jobs,peer_execution.peak_active_detectors);
    if (transient_trial) {
      performance.transient_work(treatment,spikes->candidates().size(),event_evidence->events().size(),
                                 peer_execution.correlation_seconds,peer_execution.grouping_seconds);
      performance.mark("POINT_event_assessment_complete");
    }
    auto events=measure(consider_seconds,[&]{return RtcEventAssessmentDecision::consider(event_evidence,val,3);});
    auto amplitude=measure(consider_seconds,[&]{return RtcJumpAmplitudeDecision::consider(events,val,4);});
    auto short_evidence=measure(learn_seconds,[&]{return RtcJumpConsistencyEvidence::learn(amplitude,5);});
    auto consistency=measure(consider_seconds,[&]{return RtcJumpConsistencyDecision::consider(short_evidence,val,6);});
    auto transition_request=measure(consider_seconds,[&]{return RtcJumpTransitionRequest::consider(consistency,val,7);});
    auto transition=measure(learn_seconds,[&]{return RtcJumpTransitionEvidence::learn(transition_request,8);});
    auto support=measure(learn_seconds,[&]{return RtcJumpSupportEvidence::learn(transition,9);});
    auto refit_request=measure(consider_seconds,[&]{return RtcJumpRefitRequest::consider(support,val,10);});
    auto refit=measure(learn_seconds,[&]{return RtcJumpRefitEvidence::learn(refit_request,11);});
    auto remeasure_request=measure(consider_seconds,[&]{return RtcJumpRemeasureRequest::consider(refit,val,12);});
    auto remeasurement=measure(learn_seconds,[&]{return RtcJumpReassessmentEvidence::learn(remeasure_request,13);});
    auto reassessment=measure(consider_seconds,[&]{return RtcJumpReassessmentDecision::consider(remeasurement,val,14);});
    auto admitted=measure(consider_seconds,[&]{return RtcJumpAdmissionDecision::consider(reassessment,val,15);});
    if (support_pass) {
      for (std::size_t i=0; i<event_evidence->events().size(); ++i) {
        const auto &event=event_evidence->events()[i];
        for (std::size_t c=0; c<2; ++c) {
          require_finite_window_background(event.background[c], event.recovery[c]);
          require_finite_window_short_fit(short_evidence->coordinates().at(i)[c]);
          require(amplitude->coordinates().at(i)[c].cause!=RtcJumpAmplitudeCause::arithmetic_nonfinite &&
                  consistency->coordinates().at(i)[c].cause!=RtcJumpConsistencyCause::arithmetic_nonfinite &&
                  transition->coordinates().at(i)[c].cause!=RtcJumpTransitionCause::nonfinite,
                  "RTC window support: nonfinite jump decision or transition");
        }
      }
      for (std::size_t i=0; i<refit->coordinates().size(); ++i) {
        for (std::size_t c=0; c<2; ++c) {
          const auto &fit=refit->coordinates()[i][c];
          require_finite_window_background(fit.primary, fit.recovery);
          require_finite_window_short_fit(fit.shorter);
          require(remeasurement->coordinates().at(i)[c].transition.cause!=RtcJumpTransitionCause::nonfinite,
                  "RTC window support: nonfinite remeasured transition");
        }
      }
    }
    performance.mark("transient_assessment_complete");
    const auto transients_finished=std::chrono::steady_clock::now();
    auto native=ValNativeRealization::create(parent,{ValProducer::align,1},1,ValNativeProductRole::original_input,nw);
    auto identity=RtcSpectralInputIdentity::bind(native,val,view->span(nw),
        RtcSpectralInputStage::original_reference,"exact-simultaneous-audit-original-projection",1);
    const std::vector<RtcSpectralCadenceDomain> cadence{{nw,"audit-four-epoch-ULP-arithmetic-envelope",
        duration,prior["roundoff_bound_fraction"].as<double>()}};
    auto spectral=measure(learn_seconds,[&]{return RtcNativeSpectralEvidence::learn_initial(spikes,{identity},cadence,18);});
    if(cfg["fixed11"]) {
      const auto selection=YAML::LoadFile(checked_file(cfg["fixed11"]["applicability"]).string());
      const auto design=YAML::LoadFile(checked_file(selection["design"]).string());
      std::vector<std::pair<std::int64_t,std::int64_t>> physical;
      for(const auto &run:runs)physical.emplace_back(run.first_native_row,run.past_last_native_row);
      citlali::cli::detail::validate_point_fixed11(cfg,selection,design,nw,
        spectral->network(nw).interval_seconds,physical,detectors,channels);
    }

    performance.mark("initial_spectra_complete");
    auto lines=measure(learn_seconds,[&]{return RtcLinePowerEvidence::learn(spectral,val,RtcLinePowerProfile::initial_2_hz,19);});
    if (support_pass) for (const auto &coord:lines->coordinates())
      require(coord.cause!=RtcLinePowerCause::arithmetic_unavailable,"RTC window support: nonfinite line power");
    auto joint=measure(consider_seconds,[&]{return RtcLinePowerConsideration::rank(lines,
        RtcSpectralTransientConsideration::consider(spectral,val,events,val,20),21);});
    performance.mark("initial_learn_complete");
    performance.array("spike_evidence",spikes->logical_owned_bytes(),1,0);
    if(motion) {
      performance.array("AST_shared_motion",motion->raw_product_handle()->memory_evidence().logical_owned_bytes(),1,0);
      performance.array("ALIGN_mapped_motion",motion->memory_evidence().logical_owned_bytes(),1,0);
    }
    performance.array("initial_spectral_evidence",spectral->logical_owned_bytes(),1,0);
    const auto learn_finished=std::chrono::steady_clock::now();
    if(health)export_health(output/"health",health,lines,channels,cfg,argv[1],health_seconds);
    // The immutable configuration includes exact content hashes for every
    // scientific input. A changed code/config/VAL requires a new selection.
    const auto binding=citlali::utils::sha256(std::string(CITLALI_GIT_REVISION)+"\n"+
        checked_config_sha()+"\nVAL-generation=0\n"+mapping->paired_xr_record_id);
    if(point_cal) {
      require(recovered_scans.has_value(),"POINT requires realized processing scans");
      point_cal->scans=recovered_scans->receipt;
      point_cal->processing_sha=citlali::utils::sha256(yaml_bytes(point_cal->scans));
      point_cal->native_times.reserve(rows);
      for(auto row=axis->first_native_row();row<axis->past_last_native_row();++row)
        point_cal->native_times.push_back(axis->native_identity(row).reconstructed_time_unix_sec());
    } else {
      if(recovered_scans) write_yaml(output/"processing-scans.yaml",recovered_scans->receipt);
      std::ofstream native_times(output/"native-time.f64",std::ios::binary);
      for(auto row=axis->first_native_row();row<axis->past_last_native_row();++row){
        double t=axis->native_identity(row).reconstructed_time_unix_sec();
        native_times.write(reinterpret_cast<const char*>(&t),8);
      }
      native_times.close();require(bool(native_times),"native time export failed");
    }
    YAML::Node receipt;
    if(source_probe_record)receipt["rtc_source_probe"]=source_probe_record;
    if(quarantine_path) {
      receipt["whole_run_quarantine"]["manifest"]=cfg["rtc_whole_run_quarantine"];
      receipt["whole_run_quarantine"]["detectors"]=quarantine;
      receipt["whole_run_quarantine"]["owner"]="RtcNotchRecoveryDomain.reject; paired rejection; complete plan rejects donor reuse";
    }
    if(declared_contaminant)receipt["declared_contaminant"]=contaminant_record;
    receipt["schema"]="rtc-multidetector-learning-v1";
    receipt["source_revision"]=std::string(CITLALI_GIT_REVISION);
    receipt["configuration_sha256"]=checked_config_sha();
    if(recovered_scans)receipt["processing_scans_sha256"]=point_cal?point_cal->processing_sha:citlali::utils::sha256_file(output/"processing-scans.yaml");
    if(filter_input) {
      receipt["explicit_array_lowpass"]=YAML::Clone(cfg["filter_plan"]);
      receipt["explicit_array_lowpass"]["array"]=health_array;
      receipt["explicit_array_lowpass"]["factor"]=filter_input->factor;
      receipt["explicit_array_lowpass"]["production_certified"]=false;
    }
    receipt["learning_binding"]=binding;receipt["VAL_generation"]=0;
    receipt["observation"]=obs;receipt["network"]=nw;receipt["rows"]=rows;
    receipt["source_protection_authority"]=protection_authority;
    receipt["source_protection"]="explicit-empty-protected-region";
    if(common && common->bright_track)receipt["point_event_treatment_trial"]=common->bright_arm;
    receipt["astronomical_signal_retained"]=true;
    receipt["original_parent"]=mapping->paired_xr_record_id;
    receipt["automatic_spike_admission"]=false;receipt["production_filtering_active"]=false;
    receipt["Apply_performed"]=false;
    receipt["candidate_count"]=spikes->candidates().size();
    receipt["event_count"]=events->evidence_handle()->events().size();
    std::size_t jump_count=0;
    for(const auto &g:admitted->groups())jump_count+=g.admitted();
    receipt["admitted_jump_groups"]=jump_count;
    receipt["existing_scan_binding_required"]=jump_count!=0;
    receipt["event_selection_state"]="unavailable-until-explicit-review";
    receipt["stable_support_state"]="unavailable-until-explicit-review";
    receipt["spectral_estimator"]=std::string(RtcInitialSpectralPolicy::estimator);
    receipt["spectral_conventions"]=std::string(RtcInitialSpectralPolicy::conventions);
    receipt["native_integration_seconds"]=duration;
    receipt["cadence_interval_seconds"]=spectral->network(nw).interval_seconds;
    receipt["physical_runs"]=runs.size();
    if(cfg["fixed11"])receipt["fixed11_applicability"]=cfg["fixed11"];
    receipt["native_time_sha256"]=point_cal?citlali::cli::detail::PointCalChannel::digest(point_cal->native_times):citlali::utils::sha256_file(output/"native-time.f64");
    receipt["native_epoch"]=clocks ? clocks->epochs.at(nw).record() : "unreconciled-historical-or-isolated";
    for(const auto &run:runs)receipt["native_runs"].push_back(range({run.first_native_row,run.past_last_native_row}));
    for(std::size_t d=0;d<channels.size();++d){
      YAML::Node entry;entry["detector"]=d;entry["channel"]=channels[d];
      entry["occurrence"]=detectors[d].detector_occurrence_id;
      entry["array_association"]=detectors[d].detector_association_record_id;
      entry["samples_sha256"]=sample_hashes[d];entry["peer_eligible"]=peer->eligible(nw,d);
      entry["prior_flxscale"]=factors[d];entry["factor_authority"]=apt_identity;
      entry["factor_unit"]="mJy/beam/xs";
      receipt["detectors"].push_back(entry);
    }
    if (transient_trial) performance.mark("POINT_event_report_start");
    if (format_reports) {
      YAML::Node event_table(YAML::NodeType::Sequence);
      for(std::size_t i=0;i<events->evidence_handle()->events().size();++i){
        const auto &e=events->evidence_handle()->events()[i];const auto &review=events->event_reviews()[i];
        const auto &seed=spikes->candidates()[e.seed];YAML::Node entry;
        entry["event"]=i;entry["channel"]=channels[e.detector];entry["detector"]=e.detector;
        entry["seed_earlier_row"]=seed.earlier_row;entry["trial_exclusion"]=range(e.trial_exclusion);
        entry["origin_unix_seconds"]=e.origin;entry["time_scale_seconds"]=e.time_scale;
        entry["review_disposition"]=static_cast<int>(review.disposition);
        entry["health_concern"]=review.health_concern;entry["refinement_limited"]=e.refinement_limited;
        entry["hard_spike_accepted"]=false;entry["jump_admitted"]=admitted->groups().at(i).admitted();
        for(const auto &r:e.neighbor_exclusions)entry["neighbor_exclusions"].push_back(range(r));
        for(std::size_t c=0;c<2;++c){
          const auto &b=e.background[c];const auto &recovery=e.recovery[c];const auto &context=e.peers[c];
          YAML::Node coordinate;coordinate["seeded"]=e.seeded[c];coordinate["background_available"]=b.available();
          coordinate["background_cause"]=static_cast<int>(b.support_cause);
          coordinate["recovery_cause"]=static_cast<int>(recovery.cause);
          coordinate["affected"]=range(recovery.affected);coordinate["confirmation"]=range(recovery.confirmation);
          coordinate["examined"]=range(recovery.examined);coordinate["scale"]=b.cubic.scale;
          for(auto v:b.cubic.coefficients)coordinate["cubic"].push_back(v);
          for(auto v:b.cubic_with_offset.coefficients)coordinate["cubic_with_offset"].push_back(v);
          coordinate["offset"]=b.cubic_with_offset.offset;
          for(const auto &side:b.support){YAML::Node s;s["usable"]=side.usable;
            s["rows"]=range({side.first_used,side.last_used+1});coordinate["fit_support"].push_back(s);}
          coordinate["usable_peers"]=context.usable_peers;
          coordinate["strongest_peer_channel"]=channels.at(context.strongest_peer);
          coordinate["strongest_level_correlation"]=context.strongest_level_correlation;
          coordinate["strongest_difference_correlation"]=context.strongest_difference_correlation;
          entry["coordinates"].push_back(coordinate);
        }
        event_table.push_back(entry);
      }
      if(!point_cal) {
        write_yaml(output/"events.yaml",event_table);
        receipt["events_sha256"]=citlali::utils::sha256_file(output/"events.yaml");
      }
    }
    if (transient_trial) performance.mark("POINT_event_report_end");
    // Diagnostic-only publication of the immutable Learn/Consider chain.
    // Original and reassessed facts remain separate, with explicit causes.
    if(!point_cal) {
      YAML::Node step_chain(YAML::NodeType::Sequence);
      auto step_transition = [&](const RtcJumpTransition &t) {
        YAML::Node n; n["available"]=t.available(); n["cause"]=static_cast<int>(t.cause);
        n["affected"]=range(t.affected); n["examined"]=range(t.examined);
        if(t.affected.present()){n["physical_begin_unix"]=t.physical_bound.begin_unix_sec;n["physical_end_unix"]=t.physical_bound.end_unix_sec;}
        n["frozen_residual_scale"]=t.frozen_residual_scale;
        n["invalid_rows"]=t.invalid_rows; n["excluded_rows"]=t.excluded_rows;
        n["observation_truncated"]=t.observation_truncated;
        n["acquisition_truncated"]=t.acquisition_truncated;
        for(const auto &q:t.confirmations){YAML::Node x;x["rows"]=range(q.rows);
          if(q.rows.present()){x["physical_begin_unix"]=q.physical.begin_unix_sec;x["physical_end_unix"]=q.physical.end_unix_sec;}
          x["also_matches_other_reference"]=q.also_matches_other_reference;n["confirmations"].push_back(x);}
        return n;
      };
      for(std::size_t i=0;i<event_evidence->events().size();++i){
        const auto &e=event_evidence->events()[i];YAML::Node row;
        row["event"]=i;row["network"]=nw;row["detector"]=e.detector;
        row["candidate_indices"]=e.candidates;
        for(auto j:e.candidates){const auto &v=spikes->candidates()[j];YAML::Node q;
          q["index"]=j;q["earlier_row"]=v.earlier_row;q["later_row"]=v.later_row;
          q["coordinate"]=v.coordinate==NativeReadoutCoordinate::x?"x":"r";
          q["noise_block"]=v.noise_block_index;q["difference"]=v.difference;q["centered_difference"]=v.centered_difference;
          q["absolute_score"]=v.absolute_score;row["candidates"].push_back(q);
        }
        for(std::size_t c=0;c<2;++c){YAML::Node n;
          const auto &amp=amplitude->coordinates()[i][c];
          const auto &shortfit=short_evidence->coordinates()[i][c];
          const auto &ad=admitted->groups()[i].coordinates[c];
          n["amplitude_cause"]=static_cast<int>(amp.cause);n["sigma_delta"]=amp.sigma_delta;
          n["offset_sigma"]=amp.offset_sigma;n["primary_pre_scale"]=e.background[c].pre_scale_fit.scale;
          n["short_fit_cause"]=static_cast<int>(shortfit.cause);n["short_offset"]=shortfit.cubic_with_offset.offset;
          n["consistency_cause"]=static_cast<int>(consistency->coordinates()[i][c].cause);
          n["transition_request_cause"]=static_cast<int>(transition_request->coordinates()[i][c]);
          n["original_transition"]=step_transition(transition->coordinates()[i][c]);
          n["admission_cause"]=static_cast<int>(ad.cause);n["admitted"]=ad.admitted();
          n["reassessed"]=ad.reassessed;n["admitted_affected"]=range(ad.affected);
          n["reassessment_available"]=false;
          for(std::size_t j=0;j<support->audits().size();++j)if(support->audits()[j].event==i){
            n["reassessment_available"]=true;
            n["reassessment_cause"]=static_cast<int>(reassessment->coordinates()[j][c]);
            n["refit_requested"]=refit_request->selections()[j].requested;
            n["remeasure_requested"]=remeasure_request->selections()[j][c].requested;
            for(auto r:refit_request->selections()[j].paired_mask)n["paired_refit_mask"].push_back(range(r));
            n["refit_primary_available"]=refit->coordinates()[j][c].primary.available();
            n["refit_short_available"]=refit->coordinates()[j][c].shorter.available();
            for(const auto &side:refit->coordinates()[j][c].shorter.support){YAML::Node q;q["usable"]=side.usable;q["rows"]=range({side.first_used,side.last_used+1});n["refit_short_support"].push_back(q);}
            n["refit_primary_offset"]=refit->coordinates()[j][c].primary.cubic_with_offset.offset;
            n["refit_short_offset"]=refit->coordinates()[j][c].shorter.cubic_with_offset.offset;
            n["refit_consistency_cause"]=static_cast<int>(remeasure_request->selections()[j][c].consistency);
            for(const auto &side:refit->coordinates()[j][c].primary.support){YAML::Node q;q["usable"]=side.usable;q["rows"]=range({side.first_used,side.last_used+1});n["refit_support"].push_back(q);}
            n["refit_recovery_cause"]=static_cast<int>(refit->coordinates()[j][c].recovery.cause);
            n["reassessed_transition"]=step_transition(remeasurement->coordinates()[j][c].transition);
          }
          row["coordinates"].push_back(n);
        }
        step_chain.push_back(row);
      }
      write_yaml(output/"step-evidence.yaml",step_chain);
    }
    if(support_pass && support_pass->frozen)
      receipt["window_support_sha256"]=citlali::utils::sha256(yaml_bytes(support_pass->receipt));
    unsigned rtc_export_files=0;
    std::vector<std::pair<std::string,fs::path>> receipt_sections;
    if(point_cal) {
      for(const auto *key:{"configuration_sha256","original_parent","native_time_sha256","native_epoch","rows","network",
                           "observation","detectors","native_runs","learning_binding","processing_scans_sha256"})
        point_cal->learning[key]=receipt[key];
    } else {
      receipt_sections.emplace_back("spectra",output/"original-spectra.yaml");
      std::ofstream original_spectra(receipt_sections.front().second);
      std::ofstream psd(output/"original-psd.f64",std::ios::binary);
      for(const auto &s:spectral->spectra()){
        psd.write(reinterpret_cast<const char*>(s.psd.data()),s.psd.size()*8);
        rtc_spectrum_record(original_spectra,s,channels[s.detector],false);
      }
      psd.close();require(bool(psd),"original spectrum output failed");
      original_spectra.close();require(bool(original_spectra),"original spectrum metadata output failed");
      // Preserve the learning product even if subsequent explicit Consider
      // refuses missing required scan/support bindings. This is not Apply success.
      rtc_yaml_map(output/"learning-receipt.yaml",receipt,receipt_sections);
    }
    performance.mark("initial_evidence_publication_complete");
    if(argc==4 || recovered_scans){
      const auto considered_at=std::chrono::steady_clock::now();
      require(!(argc==4 && recovered_scans),"automatic decisions cannot consume manual selections");
      caller::ReviewedInputs selected;
      if(argc==4){
      const auto selections=YAML::LoadFile(argv[3]);
      selected=caller::read_review(selections,binding,events->evidence_handle(),channels,factors,nw,
                                             apt_identity);
      } else {
        require(cfg["decision_apply"]["policy"].as<std::string>()==
            "existing-authorities-with-unavailable-isolated-admission-v1","unknown decision policy");
        selected.scans=recovered_scans->projection.binding;
      }
      // RTC distinguishes known outside-science support from an unavailable
      // relation. Acquisition ScanNum never substitutes for a processing scan.
      auto jumps=RtcJumpExclusionPlan::consider(admitted,selected.scans,val,22);
      YAML::Node jump_record;
      jump_record["schema"]="rtc-jump-processing-support-v1";
      jump_record["method"]=std::string(RtcJumpExclusionPlan::processing_support_method);
      jump_record["exclusion_policy"]=std::string(RtcJumpAdmissionPolicy::identity);
      jump_record["original_parent"]=mapping->paired_xr_record_id;
      jump_record["VAL_generation"]=val->generation().value;
      jump_record["native_rows"]="zero-based-half-open;exact-original-parent";
      jump_record["complete_processing_domain"]=selected.scans && bool(selected.scans->processing_domain());
      if(selected.scans)jump_record["processing_generation"]=selected.scans->processing_generation();
      for(const auto &r:jumps->processing_support()) {
        const auto &g=admitted->groups().at(r.original_group);YAML::Node n;
        n["group"]=r.original_group;n["coordinate"]=r.coordinate;n["channel"]=channels.at(g.detector);
        n["affected"]=range(g.coordinates[r.coordinate].affected);
        n["science_scans"]=r.science_scans;n["context_scans"]=r.context_scans;
        n["outside_science"]=YAML::Node(YAML::NodeType::Sequence);
        for(auto rows:r.outside_science)n["outside_science"].push_back(range(rows));
        jump_record["coordinates"].push_back(n);
      }
      for(const auto &d:jumps->detectors()) {
        YAML::Node n;n["channel"]=channels.at(d.detector);n["whole_observation"]=d.whole_observation;
        n["admitted_groups"]=d.original_groups;n["science_scans"]=d.scans;
        for(auto rows:d.rows)n["paired_exclusions"].push_back(range(rows));
        jump_record["detectors"].push_back(n);
      }
      std::string jump_evidence_sha;
      if(point_cal) {
        jump_evidence_sha=citlali::utils::sha256(yaml_bytes(jump_record));
      } else {
        write_yaml(output/"jump-exclusions.yaml",jump_record,&jump_evidence_sha);
        receipt["jump_processing_support_file"]="jump-exclusions.yaml";
        receipt["jump_processing_support_sha256"]=jump_evidence_sha;
      }
      auto transient=RtcTransientExclusionPlan::consider(events->original_screening_handle(),jumps,val,23);
      std::vector<std::vector<std::shared_ptr<const RtcDonorFillPlan>>> donors(channels.size());
      for(const auto &event:selected.events){
        auto donor=RtcDonorFillPlan::consider(event,selected.facts,transient,val,24+event.event);
        if (support_pass) require(donor->cause()!=RtcDonorFillCause::arithmetic_nonfinite,
                                  "RTC window support: nonfinite donor estimate");
        donors[donor->event().detector].push_back(donor);
      }
      std::shared_ptr<const RtcEventTreatmentDecision> decision;
      std::optional<point_bright::Schedule> bright_schedule;
      if(recovered_scans){
        std::vector<RtcDonorDetectorFacts> factor_facts;
        const auto &authority=apt_identity;
        for(std::uint32_t d=0;d<channels.size();++d){
          RtcDonorDetectorFacts f;f.network=nw;f.detector=d;
          f.detector_occurrence_id=detectors[d].detector_occurrence_id;
          f.factor_identity=authority+":channel="+std::to_string(channels[d]);
          f.factor_convention="mJy/beam/xs";
          if(std::isfinite(factors[d]) && factors[d]!=0)f.prior_flxscale=factors[d];
          f.factor_support={axis->first_native_row(),axis->past_last_native_row()};
          factor_facts.push_back(std::move(f));
        }
        std::optional<point_bright::Plan> bright;
        if(common && common->bright_track) {
          require(support_pass && citlali::cli::detail::configured_point_scope(cfg,obs,sub,scan),
                  "Bright trial requires configured POINT window support");
          const auto &track=*common->bright_track;
          bright_schedule=point_bright::schedule(*track.trajectory,*track.offsets,
              axis->first_native_row(),axis->past_last_native_row(),
              [&](auto row){return axis->native_identity(row).reconstructed_time_unix_sec();});
          const auto mode=common->bright_arm=="standard"?point_bright::Arm::standard:
                          common->bright_arm=="spatial"?point_bright::Arm::spatial:point_bright::Arm::optical;
          bright=point_bright::consider(mode,*transient,*event_evidence,nw,*bright_schedule,
              bright_geometry,weighted_source_radii.at(health_array),weighted_beams.at(health_array),
              rtc_event_assessment_detail::merge(recovered_scans->projection.native_outside_processing));
        }
        decision=RtcEventTreatmentDecision::consider(events,transient,std::move(factor_facts),authority,
          "mJy/beam/xs",{{nw,recovered_scans->projection.native_outside_processing}},val,2000,declared_contaminant,point_rejection,
          reentry_interval,bright?&*bright:nullptr);
        selected.facts=decision->facts_handle();
        // Donor admission and integrity checks are required even without YAML.
        for (const auto &r:decision->records()) {
          if (!r.donor) continue;
          const auto cause = r.donor->cause();
          if (support_pass)
            require(cause!=RtcDonorFillCause::arithmetic_nonfinite,
                    "RTC window support: nonfinite donor estimate");
          if (cause==RtcDonorFillCause::ready) donors[r.detector].push_back(r.donor);
        }
        if (transient_trial) performance.mark("POINT_decision_reports_start");
        if (format_reports) {
          YAML::Node decisions(YAML::NodeType::Sequence);
          for(const auto &r:decision->records()){
            YAML::Node n;n["event"]=r.event;n["channel"]=channels[r.detector];n["network"]=r.network;
            n["seed_earlier_row"]=spikes->candidates()[events->evidence_handle()->events()[r.event].seed].earlier_row;
            n["origin_unix_seconds"]=events->evidence_handle()->events()[r.event].origin;
            constexpr std::array names{"isolated-admission-unavailable","admitted-level-shift",
              "no-resolved-excursion","unresolved-extent","accepted-declared-contaminant","retained-point-crossing"};
            n["class"]=names.at(static_cast<std::size_t>(r.disposition));
            n["affected"]=range(r.affected);n["operation_unavailable"]=range(r.operation_unavailable);
            n["seeded_excursion"]=r.seeded_excursion;n["recovered"]=r.recovered;n["background_available"]=r.background_available;
            n["source_outside"]=r.source_outside;n["target_domain_available"]=r.target_domain_available;
            n["cohort_coincident_events"]=r.cohort_coincident_events;
            n["proposed_isolation_prerequisites"]=r.proposed_isolation_prerequisites;
            n["donor_admission_available"]=bool(r.donor);
            if(r.donor)n["donor_cause"]=static_cast<int>(r.donor->cause());
            decisions.push_back(n);
          }
          if(!point_cal)write_yaml(output/"event-decisions.yaml",decisions);
          YAML::Node domains;
          for(const auto &f:selected.facts->detectors()){
            YAML::Node d;d["channel"]=channels[f.detector];d["factor_identity"]=f.factor_identity;
            for(auto r:f.stable_segments)d["stable_domains"].push_back(range(r));
            for(auto r:f.contaminated)d["donor_contaminated"].push_back(range(r));
            domains["detectors"].push_back(d);
          }
          domains["authority"]=selected.facts->segmentation_authority();
          for(const auto &d:transient->detectors()){
            YAML::Node n;n["channel"]=channels[d.detector];
            for(auto r:d.rows)n["excluded"].push_back(range(r));
            domains["transient_exclusions"].push_back(n);
          }
          if(!point_cal)write_yaml(output/"support-decisions.yaml",domains);
        }
        if (transient_trial) performance.mark("POINT_decision_reports_end");
      }
      receipt["event_selection_state"]=decision ? "runtime-all-event-dispositions;natural-isolated-policy-unavailable" : "explicit-reviewed-selection";
      receipt["stable_support_state"]=decision ? "runtime-original-evidence-boundary-and-support-resolution" : "explicit-reviewed-support";
      receipt["transient_excluded_pair_cells"]=transient->counts().union_pair_cells;
      receipt["Consider_connection_seconds"]=std::chrono::duration<double>(std::chrono::steady_clock::now()-considered_at).count();
      performance.mark("transient_support_decisions_complete");
      const auto *destination=stable_output ? stable_output : prepared_output;
      const auto &root_output=destination->root;
      for(bool continuity : (decision && !development ? std::vector<bool>{false,true} : std::vector<bool>{true})){
      const auto &treatment_output=destination->treatment(continuity);
      const auto &output=treatment_output.root;
      YAML::Node arm;
      const auto planning_at=std::chrono::steady_clock::now();
      std::vector<std::shared_ptr<const RtcNotchRecoveryPlan>> plans;
      for(std::uint32_t d=0;d<channels.size();++d){
        RtcLineTransferSpecification s;s.identity="multidetector-explicit-finite-plan";
        if(filter_input) filter_input->require_cadence(duration,spectral->network(nw).interval_seconds);
        s.lowpass_identity=filter_input ? filter_input->identity : cfg["lowpass_identity"].as<std::string>();
        s.state_support_identity="two-centered-finite-FIRs;complete-native-footprints;no-padding;ordered-binary64-FMA;fixed-native-phase0";
        s.input_interval_seconds=spectral->network(nw).interval_seconds;s.factor=filter_input ? filter_input->factor : 2;
        s.centered_lowpass=filter_input ? filter_input->coefficients : cfg["fir"].as<std::vector<double>>();
        const auto operation=cfg["detectors"][d]["filter"].as<std::string>();
        require(operation=="lowpass" || operation=="w1-t3","unapproved experiment design");
        require(!filter_input || filter_input->array==RtcOpticalArray::a2000 || operation=="lowpass",
                "new-array development plans authorize low-pass only; no notch is selected");
        if(operation=="w1-t3"){
          s.finite_notch_identity=cfg["finite_notch_identity"].as<std::string>();
          s.centered_notch=cfg["finite_notch"].as<std::vector<double>>();
        }
        RtcNotchRecoveryDomain domain;domain.identity=filter_input ? filter_input->identity : "152390-a2000-235arcsec-s-experiment-only";
        domain.reject=std::find(quarantine.begin(),quarantine.end(),d)!=quarantine.end() ||
            (support_pass && support_pass->frozen && support_pass->excluded[d]);
        if(point_rejection)for(auto r:point_rejection->rejected_runs(d))
          domain.rejected_physical_runs.push_back({r.first,r.past_last});
        domain.detector_array_association=detectors[d].detector_association_record_id;
        domain.motion=motion;domain.array=filter_input ? filter_input->array : RtcOpticalArray::a2000;
        domain.speed_ceiling_arcsec_per_sec=filter_input ? filter_input->speed_ceiling : 235;domain.nominal_interval_seconds=duration;
        const auto speed_comparison=cfg["speed_support_comparison"] ? cfg["speed_support_comparison"].as<std::string>() : "both";
        require(speed_comparison=="control" || speed_comparison=="low-only" || speed_comparison=="high-only" || speed_comparison=="both","unknown bounded speed-support comparison");
        domain.speed_support = speed_comparison=="control" ? RtcSpeedSupportTreatment::comparison_reject_both :
            speed_comparison=="low-only" ? RtcSpeedSupportTreatment::comparison_low_only :
            speed_comparison=="high-only" ? RtcSpeedSupportTreatment::comparison_high_only :
            RtcSpeedSupportTreatment::original_paired_measurements;
        arm["speed_support_comparison"]=speed_comparison;
        arm["speed_support_authority"]="rtc-fixed-filter-original-speed-support-2026-09-16";
        auto candidate=RtcLineTransferCandidate::bind(lines,nw,d,s);
        auto assessment=RtcLineTransferAssessment::consider(candidate,joint,val,100+d);
        if (support_pass) for (const auto &coord:assessment->coordinates())
          require(coord.cause!=RtcLineTransferCause::arithmetic_unavailable,
                  "RTC window support: nonfinite line transfer");
        plans.push_back(RtcNotchRecoveryPlan::consider(assessment,transient,val,domain,200+d,continuity ? donors[d] : std::vector<std::shared_ptr<const RtcDonorFillPlan>>{},decision,continuity));
      }
      performance.mark("detector_plans_complete");
      if(quarantine_path)require(citlali::utils::sha256_file(*quarantine_path)==citlali::cli::detail::rtc_quarantine_digest,
          "RTC frozen quarantine changed during processing");
      auto complete=RtcPipelinePlan::consider(plans,joint->joint_handle(),1000+continuity);
      arm["Consider_plan_seconds"]=std::chrono::duration<double>(std::chrono::steady_clock::now()-planning_at).count();
      const std::array partitions{view};
      const auto applied_at=std::chrono::steady_clock::now();
      performance.mark("RTC_apply_start");
      auto result=RtcPipelineResult::apply(complete,view,val,partitions);
      performance.mark("RTC_apply_complete");
      std::shared_ptr<const RtcNativeSpectralEvidence> cached_final_spectral;
      std::shared_ptr<const RtcTreatmentOutcomeEvidence> cached_final_outcome;
      if(support_pass) {
        cached_final_spectral=RtcNativeSpectralEvidence::learn_conditioned(result->native_product(true,val),val,cadence,1010);
        cached_final_outcome=RtcTreatmentOutcomeEvidence::learn(spectral,cached_final_spectral,1011);
        const auto &grid=spectral->network(nw);
        auto &pass=*support_pass;
        auto &report=pass.receipt;
        const auto audit_current_pass=[&](bool final) {
          if(bright_schedule) {
            require(decision && bright_schedule->sky,"Missing native POINT trial track or decisions");
            auto audit=report["bright_point_v1"][final?"final":"initial"];
            audit["arm"]=common->bright_arm;
            audit["radius_arcsec"]=weighted_source_radii.at(health_array);
            audit["fwhm_arcsec"]=weighted_beams.at(health_array);
            audit["events"]=decision->records().size();
            std::array<std::size_t,point_bright::reasons.size()> counts{};
            std::size_t kept=0;
            for(const auto &ev:decision->records()) {
              ++counts.at(static_cast<std::size_t>(ev.bright_reason));
              if(ev.disposition==RtcEventTreatmentClass::retained_point_crossing)++kept;
            }
            for(std::size_t j=0;j<counts.size();++j)audit[point_bright::reasons[j]]=counts[j];
            audit["retained_events"]=kept;
          }
          if(reentry_interval) {
            require(bool(decision),"POINT reentry trial lacks event decisions");
            auto audit=report["paired_reentry_v1"];
            audit["interval_sec"]=*reentry_interval;
            YAML::Node rows(YAML::NodeType::Sequence);
            for(const auto &r:decision->records())if(r.reentry) {
              const auto &z=*r.reentry;
              const auto &filtered=*result->detector_results().at(r.detector);
              for(auto i=z.mask.first;i<z.mask.past_last;++i)
                for(auto c:{NativeReadoutCoordinate::x,NativeReadoutCoordinate::r})
                  require(!filtered.coordinate_stage_available(c,i,true),
                          "POINT unresolved event contributed a filtered sample");
              YAML::Node row;
              row["channel"]=channels.at(r.detector);
              row["seed"]=spikes->candidates()[events->evidence_handle()->events()[r.event].seed].earlier_row;
              row["first"]=z.mask.first;row["past_last"]=z.mask.past_last;
              row["left"]=z.left;row["right"]=z.right;row["incompatible"]=z.incompatible;
              rows.push_back(row);
            }
            audit[final?"final":"first_screen"]=rows;
          }
        };
        if(!pass.frozen || pass.final_run) audit_current_pass(pass.final_run);
        if(!pass.frozen) {
          report["schema"]="point-science-window-support/v1";report["policy"]=rtc_window_support_policy;
          report["observation"]=obs;report["subobservation"]=sub;report["scan"]=scan;
          report["network"]=nw;report["band"]=health_array;report["interval"]="acquisition";
          report["input_sha256"]=checked_config_sha();report["effective_config_sha256"]=cfg["effective_config"]["sha256"];
          report["original_parent"]=mapping->paired_xr_record_id;report["native_time_sha256"]=receipt["native_time_sha256"];
          report["fft_samples"]=grid.fft_samples;report["minimum_windows"]=RtcInitialSpectralPolicy::minimum_windows;
          report["first_native_row"]=axis->first_native_row();report["past_last_native_row"]=axis->past_last_native_row();
          pass.excluded.assign(channels.size(),false);
        } else {
          require(report["native_time_sha256"].as<std::string>()==receipt["native_time_sha256"].as<std::string>() &&
              report["fft_samples"].as<std::size_t>()==grid.fft_samples,"RTC support: changed native times or grid during recomputation");
        }
        YAML::Node added(YAML::NodeType::Sequence);
        for(std::size_t d=0;d<channels.size();++d) {
          auto row=citlali::cli::detail::rtc_window_support_row(*cached_final_outcome,nw,d,channels[d],
              detectors[d].detector_occurrence_id,tune.valid[channels[d]],runs);
          if(pass.excluded[d]) {
            const auto &column=*result->detector_results().at(d);
            for(auto i=axis->first_native_row();i<axis->past_last_native_row();++i)
              for(auto c:{NativeReadoutCoordinate::x,NativeReadoutCoordinate::r})
                require(!column.coordinate_stage_available(c,i,true),"RTC support: excluded detector retained sample");
          }
          if(!pass.final_run && !pass.proofs.contains({nw,static_cast<std::uint32_t>(d)}) &&
             row["state"].as<std::string>()!="retained") {
            auto proof=RtcScreenedWindowExclusion::consider(*cached_final_outcome,nw,d,!tune.valid[channels[d]]);
            pass.proofs.emplace(std::pair{nw,static_cast<std::uint32_t>(d)},std::move(proof));
          }
          pass.record(d,std::move(row),added);
        }
        if(!pass.final_run) {
          pass.finish_screen(added);
          write_yaml(prepared_output->root/"screened-support.yaml",report);
          if(!stable_output || !pass.continue_stable(nw,entering_exclusions))
            return 0; // changed membership always requires fresh peers and donors
          require(report["input_sha256"].as<std::string>()==checked_config_sha(),
                  "RTC support: request changed before stable continuation");
          audit_current_pass(true);
          performance.mark("POINT_stable_screen_continued");
        }
        std::string support_sha;
        write_yaml(root_output/"window-support.yaml",support_pass->receipt,&support_sha);
        receipt["window_support_sha256"]=support_sha;
        if(point_cal)
          point_cal->learning["window_support_sha256"]=support_sha;
        if(ordinary_point && options.trace) {
          // The generation embeds the output directory via the effective
          // configuration. Compare the actual assignments without changing
          // either live parent or the publication receipts.
          auto scans=YAML::Clone(point_cal->scans);
          auto jumps_for_comparison=YAML::Clone(jump_record);
          scans.remove("generation");
          jumps_for_comparison.remove("processing_generation");
          YAML::Node check;
          check["continued"]=bool(stable_output);
          check["scans"]=citlali::utils::sha256(yaml_bytes(scans));
          check["jumps"]=citlali::utils::sha256(yaml_bytes(jumps_for_comparison));
          check["x"]=original_x_digest;check["r"]=original_r_digest;
          write_yaml(root_output/"screen-comparison.yaml",check);
        }
      }
      if(cfg["disturbance_exclusion"]) {
        require(configured && development && decision && !cfg["point_transfer_runtime_profile"] &&
            !cfg["rtc_whole_run_quarantine"] && !cfg["rtc_source_probe"] &&
            cfg["disturbance_exclusion"].as<std::string>()==RtcDisturbanceExclusionPlan::identity,
            "disturbance policy requires the configured POINT natural-event route");
        YAML::Node drops;
        drops["schema"]="citlali-detector-drops-network-v1";
        drops["policy"]=RtcDisturbanceExclusionPlan::identity;
        drops["observation"]=obs;drops["network"]=nw;drops["array"]=health_array;
        drops["evaluation_state"]="incomplete";drops["application_state"]="not_applied";
        drops["input_detectors"]=channels.size();
        write_yaml(root_output/"detector-drops.yaml",drops);
        if(!cached_final_spectral) {
          cached_final_spectral=RtcNativeSpectralEvidence::learn_conditioned(result->native_product(true,val),val,cadence,1010);
          cached_final_outcome=RtcTreatmentOutcomeEvidence::learn(spectral,cached_final_spectral,1011);
        }
        const auto exclusion=RtcDisturbanceExclusionPlan::consider(result,cached_final_outcome,jumps);
        std::size_t empty=0,dropped=0;
        drops["detectors"]=YAML::Node(YAML::NodeType::Sequence);
        for(const auto &r:exclusion->records()) {
          empty+=r.previously_unavailable;dropped+=r.dropped;
          if(!r.dropped)continue;
          YAML::Node row;row["network"]=r.network;row["channel"]=channels.at(r.detector);
          row["detector_occurrence"]=detectors.at(r.detector).detector_occurrence_id;
          row["array_association"]=detectors.at(r.detector).detector_association_record_id;
          row["reason"]="repeated_level_shifts_unassessable_remainder";
          row["assessment_cause"]="fixed_grid_unavailable";
          row["assessment_samples_x"]=r.assessment_samples[0];row["assessment_samples_r"]=r.assessment_samples[1];
          for(auto [event,scan_id]:r.event_scans){YAML::Node e;e["event"]=event;e["science_scan"]=scan_id;row["event_scans"].push_back(e);}
          drops["detectors"].push_back(row);
        }
        drops["evaluation_state"]="complete";drops["previously_unavailable"]=empty;
        drops["evaluated_detectors"]=channels.size()-empty;
        drops["selected_for_exclusion"]=dropped;
        drops["retained_after_decision"]=channels.size()-empty-dropped;
        drops["initial_attempt"]=complete->attempt();
        drops["jump_evidence_sha256"]=jump_evidence_sha;
        write_yaml(root_output/"detector-drops.yaml",drops);
        if(exclusion->has_drops()) {
          // One frozen membership decision, then one original-input application.
          // No repeated rejection or fallback after subsequent assessment failures.
          complete=exclusion->replacement_plan(1002);
          result=RtcPipelineResult::apply(complete,view,val,partitions);
          cached_final_spectral.reset();cached_final_outcome.reset();
          for(std::size_t d=0;d<exclusion->records().size();++d)if(exclusion->records()[d].dropped) {
            const auto &r=*result->detector_results().at(d);
            for(Eigen::Index i=0;i<r.filtered_native_pair().rows();++i)
              require(!r.coordinate_stage_available(NativeReadoutCoordinate::x,r.plan_handle()->first_native_row()+i,true) &&
                      !r.coordinate_stage_available(NativeReadoutCoordinate::r,r.plan_handle()->first_native_row()+i,true),
                      "excluded detector retained numerical output");
          }
        }
        drops["application_state"]="applied";drops["newly_dropped"]=dropped;
        drops["final_attempt"]=complete->attempt();
        write_yaml(root_output/"detector-drops.yaml",drops);
        receipt["detector_drops_file"]="detector-drops.yaml";
        receipt["detector_drops_sha256"]=citlali::utils::sha256_file(root_output/"detector-drops.yaml");
      }
      RtcNotchRecoveryResult::OperationSeconds operation_seconds;
      for(const auto &detector:result->detector_results()) {
        const auto &t=detector->operation_seconds();operation_seconds.transient+=t.transient;
        operation_seconds.allocation_and_donors+=t.allocation_and_donors;
        operation_seconds.gather_notch+=t.gather_notch;
        operation_seconds.lowpass_support_output+=t.lowpass_support_output;
      }
      arm["Apply_operation_seconds"]["transient_partition_validation"]=operation_seconds.transient;
      arm["Apply_operation_seconds"]["allocation_and_donors"]=operation_seconds.allocation_and_donors;
      arm["Apply_operation_seconds"]["gather_and_notch"]=operation_seconds.gather_notch;
      arm["Apply_operation_seconds"]["lowpass_support_output"]=operation_seconds.lowpass_support_output;
      arm["Apply_operation_seconds"]["scope"]="sum over sequential detector applications within network; network intervals overlap";

      performance.array("RTC_conditioned_and_filtered_xr",4*rows*channels.size(),sizeof(double),2*channels.size());
      performance.array("RTC_plan_cause_and_speed_planes",3*rows*channels.size(),sizeof(std::uint8_t),3*channels.size());
      performance.array("RTC_result_cause_and_state_planes",2*rows*channels.size(),sizeof(std::uint8_t),2*channels.size());
      std::shared_ptr<const RtcPipelineDecision> final_decision;
      arm["Apply_seconds"]=std::chrono::duration<double>(std::chrono::steady_clock::now()-applied_at).count();
      receipt["Apply_performed"]=true;
      std::shared_ptr<const RtcOutputGrid> prepared_grid;
      if(cfg["prepare_output_grid"] && cfg["prepare_output_grid"].as<bool>()) {
        const auto start=std::chrono::steady_clock::now();
        auto ast_views=AstScanMotionNetworkViews::admit(parent->scope(),
            motion->raw_product_handle(),{axis->native_timing_handle()});
        auto align=IdentityRouteAlignContext::admit(parent,ast_views,val);
        auto grid=RtcOutputGrid::prepare(result,align);
        prepared_grid=grid;
        YAML::Node record;
        record["state"]="prepared-RTC-occurrences-only";
        record["terminal_publication_performed"]=false;
        record["CAL_admission_performed"]=false;
        record["AST_detector_coordinate_parent"]="unavailable-not-bound-by-this-diagnostic";
        record["output_VAL_target_binding"]="exact-RTC-grid-slot-and-coordinate";
        record["output_VAL_publication"]="not-performed-before-complete-handoff";
        record["descriptor_bytes"]=grid->owned_descriptor_bytes();
        for(std::size_t d=0;d<grid->detectors().size();++d){
          YAML::Node column;const auto &g=grid->detectors()[d];
          column["channel"]=channels[d];column["scheduled_slots"]=g.scheduled_count;
          std::size_t x_available=0,r_available=0,replaced=0,influence=0;
          for(std::size_t slot=0;slot<g.scheduled_count;++slot){
            auto fact=grid->state(d,slot);
            x_available+=fact.x_available;r_available+=fact.r_available;
            replaced+=fact.representative_replaced;influence+=fact.replacement_influence;
            require(grid->native_row(d,slot)==g.first+static_cast<TimestreamNativeRow>(slot*g.factor),
                "prepared output occurrence changed native phase");
          }
          column["x_available"]=x_available;column["r_available"]=r_available;
          column["representative_replaced"]=replaced;column["replacement_influence"]=influence;
          record["detectors"].push_back(column);
        }
        record["prepare_and_inspect_seconds"]=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        arm["output_grid"]=record;
      }
      performance.mark("output_grid_inspection_complete");
      if(prepared_grid) {
        performance.array("RTC_grid_descriptors",prepared_grid->detectors().size(),sizeof(RtcOutputGrid::DetectorGrid),1);
        performance.array("RTC_grid_shared_time_axes",prepared_grid->owned_time_bytes(),1,prepared_grid->time_axes().size());
      }
      // Diagnostic overlays bind to this already frozen complete plan. They
      // never enter Learn/Consider or modify its masks/coefficients/decisions.
      for(const auto &probe:cfg["fixed_plan_injections"]){
        const auto id=probe["identity"].as<std::string>();
        require(!id.empty() && id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_")==std::string::npos,"invalid fixed-plan injection identity");
        require(probe["detectors"].size()==channels.size(),"injection must bind complete paired cohort");
        std::vector<RtcRecoveryInjection> injections;
        for(std::size_t d=0;d<channels.size();++d){
          const auto bound=probe["detectors"][d];
          require(bound["channel"].as<int>()==channels[d],"injection detector order differs");
          const auto path=checked_file(bound);
          require(fs::file_size(path)==std::uintmax_t(rows)*16,"injection paired shape differs");
          RtcRecoveryInjection injection{plans[d],id,Eigen::Matrix<double,Eigen::Dynamic,2>(rows,2)};
          std::ifstream stream(path,std::ios::binary);
          for(Eigen::Index i=0;i<rows;++i)for(int c=0;c<2;++c)stream.read(reinterpret_cast<char*>(&injection.delta(i,c)),8);
          require(bool(stream)&&injection.delta.allFinite(),"invalid paired injection");
          injections.push_back(std::move(injection));
        }
        const auto injected=RtcPipelineResult::apply(complete,view,val,partitions,injections);
        const auto directory=output/("injection-"+id);fs::create_directories(directory);
        for(std::size_t d=0;d<channels.size();++d){
          const auto &a=*injected->detector_results()[d];const auto &b=*result->detector_results()[d];
          require(a.output_native_rows()==b.output_native_rows()&&a.causes()==b.causes(),"paired injection changed frozen support");
          const auto difference=(a.filtered_native_pair()-b.filtered_native_pair()).eval();
          write_matrix(directory/(std::to_string(channels[d])+"-delta.f64"),difference);
        }
        arm["fixed_plan_injections"].push_back(probe);
      }
      if(argc==4)receipt["review_sha256"]=citlali::utils::sha256_file(argv[3]);
      for(std::size_t d=0;d<channels.size();++d){
        const auto &r=*result->detector_results()[d];const auto stem=std::to_string(channels[d]);
        std::size_t replaced=0,excluded=0;
        if(!point_cal) {
          write_matrix(output/(stem+"-conditioned.f64"),r.conditioned_native_pair());
          write_matrix(output/(stem+"-filtered.f64"),r.filtered_native_pair());
          std::vector<std::uint8_t> states,centers,support,speed,causes;
          states.reserve(rows);centers.reserve(rows);support.reserve(rows);speed.reserve(rows);causes.reserve(rows);
          for(auto row=axis->first_native_row();row<axis->past_last_native_row();++row){
            std::uint8_t b=0;
            if(r.coordinate_stage_available(NativeReadoutCoordinate::x,row,true))b|=1;
            if(r.coordinate_stage_available(NativeReadoutCoordinate::r,row,true))b|=2;
            if(r.representative_replaced(row)){b|=4;++replaced;}
            if(r.requires_representative_exclusion(row)){b|=8;++excluded;}
            if(r.replacement_influence(row,true))b|=16;
            if(r.unrepaired_influence(row,true))b|=32;
            states.push_back(b);centers.push_back(r.map_center_admitted(row));
          }
          for(std::size_t i=0;i<plans[d]->input_causes().size();++i){
            support.push_back(static_cast<std::uint8_t>(plans[d]->support_causes()[i]));
            speed.push_back(static_cast<std::uint8_t>(plans[d]->speed_restrictions()[i]));
          }
          for(auto cause:r.causes())causes.push_back(static_cast<std::uint8_t>(cause));
          using citlali::cli::detail::write_native_binary;
          write_native_binary<std::uint8_t>(output/(stem+"-state.u8"),states);
          write_native_binary<std::uint8_t>(output/(stem+"-map-center.u8"),centers);
          write_native_binary<std::uint8_t>(output/(stem+"-support-causes.u8"),support);
          write_native_binary<std::uint8_t>(output/(stem+"-speed-evidence.u8"),speed);
          write_native_binary<std::uint8_t>(output/(stem+"-causes.u8"),causes);
          write_native_binary<TimestreamNativeRow>(output/(stem+"-rows.i64"),r.output_native_rows());
          std::ofstream inputs(output/(stem+"-input-causes.u8"),std::ios::binary);
          for(auto cause:plans[d]->input_causes()){const auto c=static_cast<std::uint8_t>(cause);inputs.write(reinterpret_cast<const char*>(&c),1);}
          inputs.close();require(bool(inputs),"input cause output failed");
          rtc_export_files+=9;
        }
        if(point_cal) {
          YAML::Node column;column["channel"]=channels[d];
          column["factor"]=filter_input ? filter_input->factor : 2;column["phase_native_rows"]=0;
          arm["realized_detectors"].push_back(column);
          continue;
        }
        YAML::Node record;record["channel"]=channels[d];record["replaced_rows"]=replaced;
        record["representative_excluded_rows"]=excluded;
        record["output_rows"]=r.output_native_rows().size();record["factor"]=filter_input ? filter_input->factor : 2;record["phase_native_rows"]=0;
        std::size_t center_count=0;for(auto row:r.output_native_rows())center_count+=r.map_center_admitted(row);
        record["direct_map_center_admitted_rows"]=center_count;
        record["map_route_authorized"]=false;
        const auto &spec=plans[d]->assessment_handle()->candidate_handle()->specification();
        record["lowpass_FIR"]=spec.centered_lowpass;record["finite_notch_FIR"]=spec.centered_notch;
        record["sampling_speed_limit_arcsec_per_sec"]=plans[d]->sampling_speed_limit_arcsec_per_sec();
        record["AST_source"]=motion->raw_product_handle()->source_handle()->metadata().source_artifact_identity;
        for(const auto &run:plans[d]->runs())record["admitted_runs"].push_back(range(run));
        for(const auto &donor:donors[d]){YAML::Node dr;dr["event"]=donor->selection().event;
          dr["included_in_arm"]=continuity;dr["cause"]=static_cast<int>(donor->cause());dr["affected"]=range(donor->selection().affected);
          for(const auto &m:donor->medians()){YAML::Node cell;cell["native_row"]=m.row;cell["value"]=m.value;
            for(auto id:m.eligible)cell["eligible_channels"].push_back(channels[id]);
            for(std::size_t i=0;i<m.central_count;++i)cell["central_channels"].push_back(channels[m.central[i]]);
            dr["median_population"].push_back(cell);}
          record["donors"].push_back(dr);}
        arm["realized_detectors"].push_back(record);
      }
      performance.mark(point_cal?"RTC_arrays_in_memory":"RTC_arrays_exported");
      std::vector<std::shared_ptr<const RtcConsequenceEvidence>> consequences;
      if(cfg["consequence_study"]) {
        consequences=run_consequence_study(cfg["consequence_study"],output/"purpose-study",channels,result);
        arm["purpose_consequence_evidence_products"]=consequences.size();
      }
      const auto relearned_path=output/"relearned-stages.yaml";
      std::ofstream relearned_stream;
      if(!point_cal)relearned_stream.open(relearned_path);
      const auto relearn_at=std::chrono::steady_clock::now();
      using citlali::cli::detail::PostNotchAssessment;
      const auto post_notch=common ? common->post_notch : PostNotchAssessment::publish;
      const auto reassess_stage=[&](bool lowpass) {
        auto conditioned=(lowpass && cached_final_spectral) ? cached_final_spectral : RtcNativeSpectralEvidence::learn_conditioned(result->native_product(lowpass,val),val,cadence,1100+lowpass,
            cfg["point_transfer_runtime_profile"] ? RtcConditionedSpectralGrid::padded_short_stretches : RtcConditionedSpectralGrid::require_full_stretch);
        performance.mark(lowpass?"post_lowpass_learned":"post_notch_learned");
        performance.array(lowpass?"post_lowpass_spectral_evidence":"post_notch_spectral_evidence",conditioned->logical_owned_bytes(),1,0);
        performance.array("conditioned_review_state_and_speed",2*rows*channels.size(),sizeof(std::uint8_t),2*channels.size());
        performance.array("conditioned_review_admission_bits",(rows*channels.size()+7)/8,1,channels.size());
        auto considered=RtcSpectralTransientConsideration::consider(conditioned,val,events,val,1200+lowpass);
        const auto outcome_started=std::chrono::steady_clock::now();
        const auto outcome=(lowpass && cached_final_outcome) ? cached_final_outcome : RtcTreatmentOutcomeEvidence::learn(spectral,conditioned,1250+lowpass);
        performance.mark(lowpass?"post_lowpass_matched_outcome":"post_notch_matched_outcome");
        performance.array(lowpass?"post_lowpass_matched_evidence":"post_notch_matched_evidence",outcome->logical_owned_bytes(),1,0);
        const auto outcome_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-outcome_started).count();
        const auto reassessment=RtcPipelineReassessment::consider(result,considered,(consequences.empty()?1300:9000)+lowpass,outcome,
            lowpass?consequences:std::vector<std::shared_ptr<const RtcConsequenceEvidence>>{});
        const bool publish_stage=lowpass ? !point_cal : post_notch==PostNotchAssessment::publish;
        if(publish_stage) {
          YAML::Node stage;stage["conditioned_grid_policy"]=conditioned->grid_policy_identity();stage["after_lowpass"]=lowpass;stage["producer_attempt"]=complete->attempt();
          const auto stage_path=output/(lowpass ? "post-lowpass-psd.f64" : "post-notch-psd.f64");
          std::ofstream stage_psd(stage_path,std::ios::binary);
          stage["classification_authorized"]=reassessment->classification_authorized;
          const auto outcome_name=lowpass ? "post-lowpass-outcome" : "post-notch-outcome";
          write_treatment_outcome(output,outcome_name,*reassessment->outcome_handle(),channels);
          performance.mark(lowpass?"post_lowpass_outcome_exported":"post_notch_outcome_exported");
          stage["matched_outcome_file"]=std::string(outcome_name)+".yaml";
          stage["matched_outcome_seconds"]=outcome_seconds;
          const auto spectra_path=output/(lowpass?"post-lowpass-spectra.yaml":"post-notch-spectra.yaml");
          std::ofstream metadata(spectra_path);
          for(const auto &s:conditioned->spectra()) {
            stage_psd.write(reinterpret_cast<const char*>(s.psd.data()),s.psd.size()*8);
            rtc_spectrum_record(metadata,s,channels[s.detector],true);
          }
          metadata.close();stage_psd.close();require(bool(metadata)&&bool(stage_psd),"conditioned spectrum output failed");
          stage["numerical_psd_sha256"]=citlali::utils::sha256_file(stage_path);
          if(point_cal) {
            // The targeted SCIENCE diagnostic uses resident CAL. Reference its
            // files directly without assembling the full saved replay receipt.
            stage["original_parent"]=mapping->paired_xr_record_id;
            stage["numerical_psd_file"]=stage_path.filename().string();
            stage["spectra_file"]=spectra_path.filename().string();
            write_yaml(output/"post-notch-reassessment.yaml",stage);
          } else {
            relearned_stream<<"-\n";rtc_yaml_node(relearned_stream,stage,2);
            relearned_stream<<"  spectra:\n";rtc_yaml_file(relearned_stream,spectra_path,4);
          }
        }
        if(lowpass) {
          // Explicit offline owner selection. No config entry means unavailable,
          // never an implicit retain based on a scalar residual or empty list.
          const auto decision_started=std::chrono::steady_clock::now();
          std::optional<RtcPipelineSelection> selection;
          if(const auto supplied=cfg["reassessment_selection"]) {
            const auto intent=supplied["intent"].as<std::string>();
            require(intent=="retain-development-candidate" || intent=="require-scientific-qualification",
                    "real-data replay does not authorize an automatic revision");
            selection=RtcPipelineSelection{reassessment,
                intent=="retain-development-candidate" ? RtcPipelineSelectionIntent::retain_development_candidate :
                                                        RtcPipelineSelectionIntent::require_scientific_qualification,
                supplied["authority"].as<std::string>(),supplied["purpose"].as<std::string>(),
                supplied["positive_rationale"].as<std::string>(),{},0};
            if(development)selection->outcome_requirement=support_pass ?
                RtcOutcomeRequirement::frozen_window_support : RtcOutcomeRequirement::available_detector_outputs;
            if(support_pass) selection->support_exclusions=support_pass->proofs;
          }
          const auto disposition=RtcPipelineDecision::consider(reassessment,val,selection,consequences.empty()?1400:9100);
          const auto decision_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-decision_started).count();
          const auto advance_started=std::chrono::steady_clock::now();
          const auto advanced=RtcPipelineResult::advance(result,disposition,view,val,partitions);
          const auto advance_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-advance_started).count();
          result=advanced.candidate;
          final_decision=advanced.decision;
          receipt["RTC_scientific_qualification"]="unresolved";
          std::cout<<"RTC reassessment plan="<<complete->attempt()<<" disposition="
                   <<rtc_pipeline_disposition_name(disposition->disposition())
                   <<" qualification=unresolved revision_executed="<<advanced.revision_executed<<'\n';
          arm["reassessment"]=write_reassessment_decision(output,advanced);
          arm["reassessment"]["Consider_decision_seconds"]=decision_seconds;
          arm["reassessment"]["advance_seconds"]=advance_seconds;
          require(!advanced.revision_executed && result->plan_handle().get()==complete.get(),
                  "bounded real-data disposition must preserve the frozen baseline");
        }
      };
      if (post_notch == PostNotchAssessment::skip) {
        performance.mark("post_notch_reassessment_skipped");
      } else {
        reassess_stage(false);
      }
      reassess_stage(true); // Final evaluation and decision before RTC hands off to CAL.
      performance.mark("relearning_complete");
      if(!point_cal) {relearned_stream.close();require(bool(relearned_stream),"relearning metadata output failed");}
      arm["conditioned_relearning_seconds"]=std::chrono::duration<double>(std::chrono::steady_clock::now()-relearn_at).count();
      if(terminal_requested) {
        const auto started=std::chrono::steady_clock::now();
        require(bool(final_decision),"requested terminal requires the final reassessment decision");
        if(!prepared_grid || prepared_grid->applied_handle().get()!=result.get()) {
          auto ast_views=AstScanMotionNetworkViews::admit(parent->scope(),motion->raw_product_handle(),{axis->native_timing_handle()});
          auto align=IdentityRouteAlignContext::admit(parent,ast_views,val);
          prepared_grid=RtcOutputGrid::prepare(result,align);
        }
        auto grid=prepared_grid;
        RtcPipelineTerminalSlot slot;
        auto terminal=finalize_rtc_only({complete->attempt()},grid,slot,final_decision);
        require(terminal.complete(),"required RTC terminal failed: "+terminal.reason);
        performance.mark("RTC_finalized");
        const auto cal_source=CalRtcSource::bind(terminal.product);
        if(development && endpoint!=DevelopmentTerminal::rtc_only) {
          Eigen::VectorXd offset_support;
          if(recovered_scans) {
            offset_support.resize(2);
            offset_support << recovered_scans->receipt["grid_first_unix_seconds"].as<double>(),
                recovered_scans->receipt["grid_last_unix_seconds"].as<double>();
          }
          const auto cal=execute_connected_cal(cal_source,cfg,verified,relation,channels,treatment_output.cal,performance,
              common?&common->cal:nullptr,offset_support.size()==2?&offset_support:nullptr,point_cal);
          receipt["CAL"]=cal.receipt;
          if(endpoint==DevelopmentTerminal::ptc) {
            require(bool(recovered_scans),"successor.PTC_scan_binding_unavailable");
            performance.mark("PTC_start");
            require(prepared_ptc!=nullptr,"successor.PTC_setup_unavailable");
            receipt["PTC"]=execute_connected_ptc(cal.source,recovered_scans->projection,*prepared_ptc,treatment_output);
          }
        }
        performance.mark("downstream_complete");
        const auto &f=terminal.product->finalization();
        YAML::Node record;
        record["request"]="rtc-only";record["state"]="complete-logical-RTC-terminal";
        record["scheduled_slots"]=f.scheduled_slots;record["x_available"]=f.x_available;record["r_available"]=f.r_available;
        record["directly_excluded"]=f.directly_excluded;record["replacement_influenced"]=f.replacement_influenced;
        record["input_VAL_generation"]=val->generation().value;
        record["output_VAL_generation"]=terminal.product->val_snapshot_handle()->generation().value;
        record["VAL_fact_block_bytes"]=terminal.product->val_snapshot_handle()->committed_rtc_output_facts_handle()->owned_bytes();
        record["VAL_facts"]="complete-exact-RTC-grid-producer-facts;immutable-reference";
        record["AST_motion"]="consumed-exact-input";record["AST_detector_coordinates"]="not-requested";
        record["complete_x_response"]="unavailable-complete-conditioned-response-not-realized";
        record["complete_r_response"]="unavailable-complete-conditioned-response-not-realized";
        record["covariance"]="unavailable-no-admitted-covariance";
        record["CAL_source"]="bound-exact-conditioned-x-and-RTC-parents";
        record["CAL_science_admission"]="not-requested";record["CAL_executed"]=false;
        record["PTC_executed"]=false;record["MAP_executed"]=false;
        record["science_qualified"]=false;record["production_authorized"]=false;
        record["final_decision_attempt"]=terminal.product->final_decision_handle()->attempt();
        record["calibration_applied"]=cal_source.calibrated;
        record["finalize_publish_bind_seconds"]=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
        arm["terminal"]=record;
      }
      arm["attempt"]=result->plan_handle()->attempt();arm["original_parent"]=mapping->paired_xr_record_id;
      if(point_cal) {
        for(const auto *key:{"original_parent","attempt","realized_detectors","output_grid"})
          point_cal->apply[key]=arm[key];
        point_cal->apply_sha=citlali::utils::sha256(yaml_bytes(point_cal->apply));
        receipt["donor_continuity"]["terminal"]=arm["terminal"];
      } else {
        rtc_yaml_map(output/"apply-receipt.yaml",arm,{{"relearned",relearned_path}});
        receipt_sections.emplace_back(continuity?"donor_continuity":"exclusion_control",output/"apply-receipt.yaml");
        receipt[continuity ? "donor_continuity" : "exclusion_control"]=arm;
      }
      }
    }
    performance.mark("arm_receipts_written");
    const auto &net=parent->network(nw);
    require(original_x_digest==native_plane_digest(net.values(NativeReadoutCoordinate::x)) &&
        original_r_digest==native_plane_digest(net.values(NativeReadoutCoordinate::r)),"original pair changed");
    performance.mark("original_pair_verified_unchanged");
    receipt["original_pair_unchanged"]=true;receipt["admitted_parent_unchanged"]=true;
    receipt["ingress_seconds"]=std::chrono::duration<double>(ingress_finished-began).count();
    receipt["Learn_seconds"]=learn_seconds;receipt["Consider_evidence_seconds"]=consider_seconds;
    receipt["transient_seconds"]=std::chrono::duration<double>(transients_finished-ingress_finished).count();
    receipt["spectral_seconds"]=std::chrono::duration<double>(learn_finished-transients_finished).count();
    receipt["total_seconds"]=std::chrono::duration<double>(std::chrono::steady_clock::now()-began).count();
    if(development) {
      require(receipt["donor_continuity"]["terminal"]["state"].as<std::string>()=="complete-logical-RTC-terminal",
              "successor.RTC_incomplete: no complete terminal was produced");
      receipt["development_route"]="timestream-successor";
      receipt["development_Apply_performed"]=true;
      receipt["legacy_fallback_performed"]=false;
      receipt["completed_through"]=endpoint==DevelopmentTerminal::ptc?"PTC":endpoint==DevelopmentTerminal::cal?"CAL":"RTC";
      receipt["next_stage"]=endpoint==DevelopmentTerminal::ptc?"MAP":endpoint==DevelopmentTerminal::cal?"PTC":"CAL";
      receipt["next_stage_state"]=endpoint==DevelopmentTerminal::ptc?"not-implemented":"not-requested";
      std::cout<<"Timestream Successor: RTC complete; "<<(endpoint==DevelopmentTerminal::ptc?"CAL and PTC executed (see availability); MAP not implemented.":endpoint==DevelopmentTerminal::cal?"CAL executed; PTC not requested.":"CAL not requested.")<<" No legacy fallback.\n";
    }
    receipt["status"]=recovered_scans ? "PASS-runtime-decision-Apply;natural-isolated-policy-unavailable" : argc==4 ? "PASS-explicit-reviewed-Apply" : "PASS-Learn-awaiting-explicit-selections";
    if(development && endpoint!=DevelopmentTerminal::rtc_only && receipt["CAL"]["available"].as<std::size_t>()==0)
      receipt["status"]="UNAVAILABLE-no-calibrated-output;RTC-complete";
    if(development && endpoint==DevelopmentTerminal::ptc &&
        (receipt["PTC"]["failed_fits"].as<std::size_t>() || !receipt["PTC"]["available"].as<std::size_t>()))
      receipt["status"]="UNAVAILABLE-PTC-fit-or-output;upstream-preserved";
    if(configured && endpoint==DevelopmentTerminal::cal)receipt["rtc_detector_export_files"]=rtc_export_files;
    if(point_cal) {
      require(receipt["completed_through"].as<std::string>()=="CAL" && !receipt["legacy_fallback_performed"].as<bool>()
              && point_cal->learning["original_parent"].as<std::string>()==point_cal->apply["original_parent"].as<std::string>(),
              "POINT handoff has incomplete RTC/CAL parents");
      point_cal->rtc_export_files=rtc_export_files;
      point_cal->generation_sha=citlali::utils::sha256(point_cal->input_sha+"\n"+
          citlali::utils::sha256(yaml_bytes(point_cal->learning))+"\n"+point_cal->apply_sha+"\n"+
          point_cal->receipt_sha+"\n"+point_cal->processing_sha);
    } else {
      rtc_yaml_map(output/"receipt.yaml",receipt,receipt_sections);
    }
    performance.mark(point_cal?"point_handoff_sealed":"root_receipt_written");
    if(development)citlali::cli::log_native_run_summary(citlali::cli::native_result_summary(nw,receipt));
    std::cout<<receipt["status"].as<std::string>()<<" detectors="<<channels.size()<<" events="<<event_evidence->events().size()<<" jumps="<<jump_count<<'\n';
    if(development && endpoint!=DevelopmentTerminal::rtc_only && receipt["CAL"]["available"].as<std::size_t>()==0) {
      fs::path diagnostic=output/"donor-continuity/cal/receipt.yaml";
      if(point_cal) {
        diagnostic=point_cal->root/"cal-unavailable.yaml";
        std::string sha;
        write_yaml(diagnostic,point_cal->unavailable_report(receipt["donor_continuity"]["terminal"]),&sha);
        point_cal->unavailable_receipt["path"]=diagnostic.string();
        point_cal->unavailable_receipt["sha256"]=sha;
      }
      if(support_pass) {
        bool independent_survivor=false;
        for(const auto &r:support_pass->receipt["roster"])
          independent_survivor|=r["state"].as<std::string>()=="retained";
        // The band/interval authority receives the full network alongside its
        // zero-support CAL arrays. Unrelated CAL failures keep the normal error.
        if(!independent_survivor) return 0;
      }
      std::cerr<<"successor.CAL_no_calibrated_output: no sample has supported calibration; inspect "<<diagnostic<<'\n';
      return 2;
    }
    if(development && endpoint==DevelopmentTerminal::ptc &&
        (receipt["PTC"]["failed_fits"].as<std::size_t>() || !receipt["PTC"]["available"].as<std::size_t>()))return 2;
    return 0;
  } catch(const std::exception &e){std::cerr<<"RTC multi-detector caller FAIL: "<<e.what()<<'\n';return 1;}
}

namespace {
int execute_successor_observation(const YAML::Node &request,const fs::path &output,
    citlali::cli::DevelopmentTerminal terminal,citlali::cli::DevelopmentPtcRequest ptc,unsigned workers,
    PreparedPointCal *point_cal=nullptr) {
  const bool reference=request["development_reference"] && request["development_reference"].as<std::string>()=="bright-point-base-v1";
  const bool configured=citlali::cli::detail::configured_map_scope(request,request["observation"].as<int>(),request["subobservation"].as<int>(),request["scan"].as<int>());
  require(!citlali::cli::detail::configured_map_request(request) || configured,"configured POINT acquisition differs");
  const bool oof=citlali::cli::detail::oof_scope(request,request["observation"].as<int>(),request["subobservation"].as<int>(),request["scan"].as<int>());
  require(!citlali::cli::detail::oof_request(request) || oof,"OOF observation identity outside bounded scan-1 scope");
  const bool science=citlali::cli::detail::configured_science_request(request);
  citlali::cli::detail::PointRtcOptions point_options;
  citlali::cli::detail::require_bracket_cal_route(request,terminal==citlali::cli::DevelopmentTerminal::cal);
  require(workers>=1 && workers<=(science?32u:12u),"successor.network_worker_budget_outside_profile");
  require(request["schema"].as<std::string>()=="citlali-observation-networks-v1" &&
          (oof || ((reference || configured || request["observation"].as<int>()==152390 || request["observation"].as<int>()==152389 || request["observation"].as<int>()==152430) && request["subobservation"].as<int>()==0 &&
          request["scan"].as<int>()==2)),"successor.observation_scope_unsupported");
  require(request["networks"].IsSequence() && request["networks"].size()>0,"successor.empty_network_request");
  std::vector<fs::path> inputs;std::vector<int> ids;std::vector<YAML::Node> configs;
  std::vector<std::string> input_digests; // Parse YAML before any worker starts.
  for(const auto &entry:request["networks"]) {
    const int nw=entry["network"].as<int>();
    require((reference || configured || request["observation"].as<int>()!=152430 || nw==11 || nw==12) && nw>=0 && nw<13 && (ids.empty() || nw>ids.back()),"successor.network_order_duplicate_or_invalid");
    const fs::path path=entry["input"]["path"].as<std::string>();
    MapFileLedger input_ledger;
    const auto cfg=input_ledger.read_yaml(path,entry["input"]["sha256"].as<std::string>()).second;
    require(!oof || (citlali::cli::detail::oof_network_scope(cfg,request["observation"].as<int>(),0,1,nw) &&
        cfg["development_reference"].as<std::string>()==request["development_reference"].as<std::string>()),"OOF observation/network identity differs");
    require(!reference || (cfg["development_reference"] && cfg["development_reference"].as<std::string>()=="bright-point-base-v1"),"reference network scope differs");
    require(!configured || (citlali::cli::detail::configured_map_scope(cfg,request["observation"].as<int>(),0,2) &&
            cfg["development_reference"].as<std::string>()==request["development_reference"].as<std::string>()),"configured POINT network scope differs");
    require(cfg["network"].as<int>()==nw && cfg["observation"].as<int>()==request["observation"].as<int>() &&
            cfg["decision_apply"] && cfg["filter_plan"],"successor.network_binding_incomplete");
    if(!configs.empty()) {
      for(const auto *key:{"manifest","telescope","effective_config","ast_acceptance","decision_apply"})
        require(YAML::Dump(cfg[key])==YAML::Dump(configs.front()[key]),std::string("successor.shared_input_mismatch: ")+key);
    }
    ids.push_back(nw);inputs.push_back(path);configs.push_back(cfg);
    input_digests.push_back(entry["input"]["sha256"].as<std::string>());
  }
  std::optional<citlali::cli::NativePtcConfiguration> ptc_config;
  auto post_notch=citlali::cli::detail::PostNotchAssessment::publish;
  if(point_cal) {
    const auto cfg=configs.front()["effective_config"];
    MapFileLedger admission;
    const auto effective=admission.read_yaml(cfg["path"].as<std::string>(),cfg["sha256"].as<std::string>()).second;
    const auto profile=effective["successor"];
    require(configured && terminal==citlali::cli::DevelopmentTerminal::cal && point_cal->producer_networks().empty() &&
            profile["schema"].as<std::string>()==(citlali::cli::detail::configured_bracket_request(request) ?
                citlali::cli::detail::bracket_schema : science?"citlali-science-compact-v1":"citlali-point-v2") &&
            !profile["products"]["retain_intermediates"].as<bool>() &&
            !profile["weight_comparison"].as<bool>(false) && effective["runtime"]["n_threads"].as<unsigned>()==workers,
            "POINT memory handoff requires ordinary weighted CAL without retained intermediates");
    if (!science)
      point_options=citlali::cli::detail::point_rtc_options(
          configured && bool(configs.front()["window_support"]),effective["runtime"]["verbose"].as<bool>(false),
          std::getenv("CITLALI_POINT_STABLE_SCREEN"),std::getenv("CITLALI_POINT_TRANSIENT_TRIAL"));
    post_notch=citlali::cli::detail::resident_post_notch_assessment(science,profile["products"]);
  }
  if(terminal==citlali::cli::DevelopmentTerminal::ptc)
    ptc_config.emplace(YAML::LoadFile(checked_file(configs.front()["effective_config"]).string()),ptc);
  const auto budget=citlali::cli::detail::point_execution_budget(workers,science?32u:12u);
  const auto effective_workers=configured?budget.execution.workers:workers;
  const citlali::cli::NativeRtcOutputLayout output_layout(output,ids,true,false,terminal);
  std::cout<<"Native observation setup: requested_workers="<<workers
           <<" effective_workers="<<(configured?effective_workers:std::min<std::size_t>(workers,ids.size()))
           <<" network_worker_limit="<<std::min<std::size_t>(effective_workers,ids.size())
           <<" terminal="<<citlali::cli::native_terminal_name(terminal)
           <<" output="<<std::quoted(output_layout.root().string())<<'\n';
  // Set once before concurrent work. No worker mutates library-wide controls.
  Eigen::setNbThreads(1);
#ifdef _OPENMP
  omp_set_dynamic(0);omp_set_num_threads(1);
#endif
  const auto began=std::chrono::steady_clock::now();
  RtcPerformanceTrace trace(output_layout.root());
  const auto &cfg=configs.front();const NativeObservationScope scope{request["observation"].as<int>(),request["subobservation"].as<int>(),request["scan"].as<int>()};
  std::optional<citlali::cli::detail::SavedMapApt> local_apt;
  const auto manifest=cfg["manifest"];
  const auto &selected_apt=point_cal ?
      point_cal->admit_setup_apt(manifest["path"].as<std::string>(),manifest["sha256"].as<std::string>()) :
      local_apt.emplace(checked_file(manifest));
  const auto &verified=selected_apt.files.verified();
  const auto &relation=selected_apt.relation;
  require(relation.observation().observation==scope.observation && relation.observation().subobservation==scope.subobservation && relation.observation().scan==scope.scan,"observation/APT scope mismatch");
  std::vector<citlali::cli::NativePtcSetup> ptc_setups;
  if(ptc_config) {
    for(std::size_t i=0;i<ids.size();++i) {
      const auto binding=std::find_if(relation.bindings().begin(),relation.bindings().end(),
          [&](const auto &b){return b.network==ids[i];});
      require(binding!=relation.bindings().end(),"native network has no exact APT array binding");
      ptc_setups.push_back(ptc_config->resolve(configs[i],binding->array));
    }
  }
  // Every network's PTC configuration is resolved before any shared scientific
  // preparation or worker starts. These are intended settings, not results.
  for(std::size_t i=0;i<ids.size();++i) {
    auto setup=citlali::cli::native_setup_record(configs[i],terminal,output_layout.network(i),
        ptc_config?&ptc_setups[i]:nullptr);
    setup["source_revision"]=std::string(CITLALI_GIT_REVISION);
    write_yaml(output_layout.network(i).root/"setup.yaml",setup);
    citlali::cli::log_native_run_summary(citlali::cli::native_setup_summary(setup));
  }
  auto processing=prepare_processing_scans(cfg,scope,verified,trace);
  auto telescope=load_telescope(checked_file(cfg["telescope"]),scope, {
      .bounded_repeat_census = false,
      .bounded_point_map = reference || configured || oof || scope.observation==152389 || scope.observation==152430,
      .configured_digest = (reference || configured || oof)?cfg["telescope"]["sha256"].as<std::string>():"",
      .bounded_oof = oof,
          .bracket_science = citlali::cli::detail::configured_bracket_request(cfg)});
  auto motion=build_ast_scan_motion_product(telescope.source,(reference || configured || oof) ? AstScanMotionIdentityBinding{std::uint64_t(scope.observation)*10000+1,std::uint64_t(scope.observation)*10000+2,std::uint64_t(scope.observation)*10000+3,std::uint64_t(scope.observation)*10000+4} : scope.observation==152430
      ? AstScanMotionIdentityBinding{1524300001,1524300002,1524300003,1524300004} : scope.observation==152389
      ? AstScanMotionIdentityBinding{1523890001,1523890002,1523890003,1523890004} : ast_identity_binding);
  auto cal=prepare_cal_observation(cfg,scope,false,&processing.grid);
  if(terminal==citlali::cli::DevelopmentTerminal::prepare) {
    require(oof,"metadata-only preparation requires explicit OOF cold-M0 scope");
    YAML::Node record;record["schema"]="citlali-oof-native-preparation-v1";
    record["source_revision"]=std::string(CITLALI_GIT_REVISION);
    record["observation"]=scope.observation;record["subobservation"]=scope.subobservation;record["scan"]=scope.scan;
    record["mode"]="OOF";record["detector_signal_processed"]=false;record["reduction_started"]=false;
    record["APT_manifest"]=cfg["manifest"];record["telescope"]=cfg["telescope"];
    record["AST_goal"]=telescope.source->metadata().dcs_observation_goal;
    record["AST_program"]=telescope.source->metadata().dcs_observation_program;
    const auto &center=cal.sky_center.value();
    record["AST_offset_identity"]=cal.offset_identity;record["AST_center_ra_rad"]=center.ra_rad;record["AST_center_dec_rad"]=center.dec_rad;
    record["processing_grid_rows"]=processing.grid.size();record["processing_segments"]=processing.indices.cols();
    record["context_inner"]=processing.inner_context;record["context_outer"]=processing.outer_context;
    record["input_signal_unit"]="raw I/Q; not read or solved";
    record["calibration_realized"]=false;
    record["flxscale_unit"]="mJy/beam/xs";record["detector_geometry_unit"]="arcsec";
    if(cal.opacity.tau225)record["telescope_tau225"]=*cal.opacity.tau225;
    for(const auto &[name,unit]:std::array<std::pair<std::string,std::string>,3>{{{"flxscale","mJy/beam/xs"},{"x_t","arcsec"},{"y_t","arcsec"}}}) {
      const auto f=std::find_if(verified.fields.begin(),verified.fields.end(),[&](const auto &f){return f.name==name;});
      require(f!=verified.fields.end() && f->unit==unit,"OOF APT field convention differs");
    }
    for(std::size_t i=0;i<ids.size();++i) {
      const auto &n=configs[i];const auto nw=ids[i];YAML::Node row;
      require(n["source_protection_authority"].as<std::string>()==citlali::cli::detail::oof_no_mask_authority,"OOF source policy mismatch");
      require(!n["rtc_source_probe"] && !n["point_transfer_runtime_profile"] && !n["rtc_whole_run_quarantine"] && !n["rtc_point_run_selection"],"POINT-only experiment field in OOF");
      const auto source=std::find_if(relation.raw_sources().begin(),relation.raw_sources().end(),[&](const auto &s){return s.network==nw;});
      require(source!=relation.raw_sources().end(),"OOF raw source missing");
      verify_raw_file(checked_file(n["raw"]),*source);
      const auto tune_path=checked_file(n["tune"]);const auto tune=read_tune_facts(tune_path,source->channel_count);
      const auto kmp=std::find_if(verified.sources.begin(),verified.sources.end(),[&](const auto &s){return s.role==apt::SourceRole::kmp && s.network==nw;});
      require(kmp!=verified.sources.end() && kmp->content_sha256=="sha256:"+citlali::utils::sha256_file(tune_path) && kmp->byte_count==fs::file_size(tune_path),"OOF KMP source mismatch");
      netCDF::NcFile raw(checked_file(n["raw"]).string(),netCDF::NcFile::read);
      require(tune.network==nw && tune.observation==read_netcdf_scalar<int>(raw,"Header.Toltec.TargSweepObsNum") && tune.subobservation==read_netcdf_scalar<int>(raw,"Header.Toltec.TargSweepSubObsNum") && tune.scan==read_netcdf_scalar<int>(raw,"Header.Toltec.TargSweepScanNum"),"OOF Tune association mismatch");
      row["network"]=nw;row["array"]=citlali::cli::detail::oof_array(n);row["raw"]=n["raw"];row["tune"]=n["tune"];
      row["rows"]=processing.native_timing.at(nw)->row_count();row["channels"]=source->channel_count;
      row["nominal_interval_seconds"]=1/std::get<1>(processing.cadence.at(nw));
      std::set<int> channels;
      for(const auto &d:n["detectors"]) {
        const int ch=d["channel"].as<int>();require(ch>=0 && ch<source->channel_count && channels.insert(ch).second,"OOF duplicate/foreign detector channel");
        const auto b=std::find_if(relation.bindings().begin(),relation.bindings().end(),[&](const auto &b){return b.network==nw && b.channel==ch;});
        require(b!=relation.bindings().end() && b->array==citlali::cli::detail::oof_array(n),"OOF detector/APT identity mismatch");
        YAML::Node det;det["channel"]=ch;det["output_uid"]=b->output_uid;det["raw_source_uid"]=b->raw_source_uid;det["relation_uid"]=b->relation_uid;
        const auto apt_row=std::find_if(verified.apt.rows.begin(),verified.apt.rows.end(),[&](const auto &r){return r.uid==b->output_uid;});
        require(apt_row!=verified.apt.rows.end(),"OOF child APT row absent");
        det["matched"]=b->disposition==apt::RelationDisposition::matched;
        for(const auto *name:{"flxscale","x_t","y_t"}) {
          const double v=field(*apt_row,name);if(std::isfinite(v))det[name]=v;else det[name]=YAML::Node(YAML::NodeType::Null);
        }
        row["detectors"].push_back(det);
      }
      require(channels.size()==source->channel_count,"OOF requires all selected-network detector identities");
      (void)citlali::cli::detail::read_rtc_array_filter(YAML::LoadFile(checked_file(n["filter_plan"]).string()),citlali::cli::detail::oof_array(n));
      record["networks"].push_back(row);
    }
    write_yaml(output_layout.root()/"PREPARED.yaml",record);return 0;
  }
  std::optional<CalObservationInput> bright_track;
  std::string bright_arm;
  if(const char *arm=std::getenv("CITLALI_POINT_BRIGHT_TRIAL");
      arm && citlali::cli::detail::configured_point_scope(cfg,scope.observation,scope.subobservation,scope.scan)) {
    bright_arm=arm;
    const char *bound=std::getenv("CITLALI_POINT_BRIGHT_OBS");
    require(bound && std::to_string(scope.observation)==bound,"POINT crossing trial observation mismatch");
    require(bright_arm=="standard" || bright_arm=="spatial" || bright_arm=="optical",
            "Unknown POINT crossing treatment");
    bright_track=prepare_cal_observation(cfg,scope,true,&processing.grid);
  }
  SharedObservationPreparation common{verified,relation,std::move(processing),
      std::move(cal),std::move(telescope),std::move(motion),std::move(bright_track),std::move(bright_arm),post_notch};
  trace.mark("shared_observation_preparation_complete");
  if(point_cal) {
    for(std::size_t i=0;i<ids.size();++i) {
      auto &product=point_cal->producer_networks().try_emplace(ids[i]).first->second;
      product.root=output_layout.network(i).root;
      product.input_path=inputs[i];
      product.input_sha=input_digests[i];
    }
  }
  const double preparation=std::chrono::duration<double>(std::chrono::steady_clock::now()-began).count();
  std::vector<int> codes(ids.size(),-1);std::vector<double> seconds(ids.size());
  auto execute_network=[&](std::size_t i, RtcWorkerTeam *team) {
    const auto start=std::chrono::steady_clock::now();
    std::optional<citlali::cli::detail::RtcWindowSupportPass> support;
    if(configs[i]["window_support"]) {
      support.emplace();
      while(!support->stable) {
        // Every nonterminal screening pass retires at least one distinct
        // entering detector. Retired members never participate again.
        require(support->rounds<=configs[i]["detectors"].size(),"RTC support: exhausted native detector roster");
        const auto name="support-screening-"+std::to_string(support->rounds+1);
        const auto provisional=output_layout.network(i).root/name;
        citlali::cli::NativeRtcOutputLayout screening(provisional,{},true,false,terminal);
        citlali::cli::detail::PointCalNetwork scratch;
        const auto *target=point_options.reuse ? &output_layout.network(i) : nullptr;
        scratch.root=target ? target->root : provisional;
        scratch.input_path=inputs[i];scratch.input_sha=input_digests[i];
        codes[i]=execute_successor_network(inputs[i],provisional,citlali::cli::RtcInvocation::development_default,
            {},terminal,ptc,&common,&screening.network(0),nullptr,input_digests[i],&configs[i],&scratch,team,&*support,target,point_options);
        if(target && support->final_run) {
          // One physical execution, one trace. Keep unavailable CAL and
          // failures terminal as well. Never retry a downstream failure.
          fs::rename(provisional/"performance.jsonl",target->root/"performance.jsonl");
          if(codes[i]==0 || codes[i]==2)
            point_cal->producer_networks().at(ids[i])=std::move(scratch);
          seconds[i]=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
          return;
        }
        if(codes[i]!=0 || !support->frozen) {
          codes[i]=1;seconds[i]=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();return;
        }
      }
      support->final_run=true;
    }
    codes[i]=execute_successor_network(inputs[i],output_layout.network(i).root,
        citlali::cli::RtcInvocation::development_default,{},terminal,ptc,&common,
        &output_layout.network(i),ptc_config?&ptc_setups[i]:nullptr,input_digests[i],&configs[i],
        point_cal?&point_cal->producer_networks().at(ids[i]):nullptr,team,support?&*support:nullptr,nullptr,point_options);
    seconds[i]=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
  };
  citlali::utils::ParallelWorkReport work_report;
  RtcObservationWorkReport rtc_work;
  if(configured) {
    rtc_work=RtcWorkerTeam::run_networks(ids.size(),budget.execution,[&](std::size_t i, RtcWorkerTeam &team) {
        execute_network(i,&team);
    });
    work_report=rtc_work.networks;
  } else {
    // Preserve the established other-mode scheduling boundary.
    std::vector<std::jthread> threads;
    for(unsigned w=0;w<std::min<std::size_t>(workers,ids.size());++w)threads.emplace_back([&,w]{
#ifdef _OPENMP
      omp_set_num_threads(1);
#endif
      for(std::size_t i=w;i<ids.size();i+=workers)execute_network(i,nullptr);
    });
    for(auto &thread:threads)thread.join();
    work_report={ids.size(),static_cast<unsigned>(threads.size()),0};
  }
  trace.mark("all_networks_finished");
  YAML::Node record;record["schema"]="citlali-observation-networks-result-v1";
  record["source_revision"]=std::string(CITLALI_GIT_REVISION);
  record["observation"]=scope.observation;record["subobservation"]=scope.subobservation;record["scan"]=scope.scan;
  if(citlali::cli::detail::configured_bracket_request(request)) {
    auto astrometry=record["bracket_astrometry"];
    astrometry["model"]=common.cal.offset_identity;
    astrometry["telescope"]=cfg["telescope"];
    const auto &support=common.cal.offsets->support_times_unix_sec();
    Eigen::Vector2d times(common.processing.grid[0],common.processing.grid[common.processing.grid.size()-1]);
    const auto endpoints=common.cal.offsets->evaluate_at(support);
    const auto applied=common.cal.offsets->evaluate_at(times);
    for(int i=0;i<2;++i) {
      astrometry["support_unix_sec"].push_back(support[i]);
      astrometry["processing_bounds_unix_sec"].push_back(times[i]);
      for(const char *axis:{"az","alt"}) {
        astrometry["endpoint_arcsec"][axis].push_back(endpoints.at(axis)[i]);
        astrometry["at_processing_bounds_arcsec"][axis].push_back(applied.at(axis)[i]);
      }
    }
  }
  record["requested_network_workers"]=workers;record["observed_Eigen_threads"]=Eigen::nbThreads();
  record["started_network_workers"]=work_report.started_workers;
  if(configured) {
    auto execution=record["execution"];
    execution["requested_workers"]=workers;
    execution["effective_workers"]=effective_workers;
    execution["available_workers"]=budget.available.available_threads;
    execution["availability_source"]=budget.available.source;
    execution["started_workers"]=rtc_work.team_workers;
    execution["peak_active_jobs"]=rtc_work.peak_active_jobs;
    execution["peak_active_networks"]=work_report.peak_active_jobs;
    execution["numerical_library_threads_requested"]=1;
  }
  record["requested_internal_threads"]=1;
  record["numerical_backend_observation"]="Eigen reports its setting; other backend counts not asserted";
  record["shared_preparation_count"]=1;record["shared_preparation_seconds"]=preparation;
  record["assignment"]=configured?"shared workers for networks and RTC detector peer comparisons; ordered receipts":"sorted-network round-robin by worker index";
  record["shared_state"]="read-only APT, native clocks, processing-slot grid, TEL trajectory, AST motion, CAL headers; per-network numerical ownership";
  record["NetCDF_IO"]="serialized; numerical work concurrent; no shared open handles";
  record["timing_scope"]="per-network wall intervals overlap; process CPU and memory reported only as aggregate";
  int exit=0;
  for(std::size_t i=0;i<ids.size();++i) {
    YAML::Node n;n["network"]=ids[i];n["exit_code"]=codes[i];
    n["native_epoch"]=common.processing.epochs.at(ids[i]).record();
    if(!configured)n["worker_index"]=i%workers;
    n["job_index"]=i;
    n["wall_seconds"]=seconds[i];n["output"]=output_layout.network(i).root.string();
    n["input"]=request["networks"][i]["input"];
    n["state"]=codes[i]==0?"completed":codes[i]==2?"partial-or-unavailable-preserved":"failed-preserved";
    if(point_cal && codes[i]==0) {
      const auto &product=point_cal->producer_networks().at(ids[i]);
      n["point_handoff"]=product.binding();
      if (product.cal["AST_center_status"]) {
        auto summary=n["CAL_astrometry"];
        for (const auto *key : {"AST_frame", "AST_method", "AST_center_status",
                                "AST_coordinate_unit", "AST_telescope"})
          summary[key]=product.cal[key];
        summary["has_celestial_center"]=bool(product.cal["AST_center_ra_rad"] || product.cal["AST_center_dec_rad"]);
      }
      n["rtc_detector_export_files"]=product.rtc_export_files;
      n["cal_sha256"]=product.receipt_sha;n["processing_sha256"]=product.processing_sha;
      n["learning_binding"]=product.learning["learning_binding"];n["original_parent"]=product.learning["original_parent"];
      n["native_time_sha256"]=product.learning["native_time_sha256"];
      n["channels"]=product.channels.size();
      n["selected_child_APT"]=product.cal["selected_child_APT"];
      // Ordered ASCII records are reproducible directly from saved CAL declarations.
      std::string inventory;
      for(const auto &det:product.cal["detectors"]) {
        const auto channel=det["channel"].as<int>();const auto stem="channel-"+std::to_string(channel);
        inventory+=std::to_string(channel)+" "+det["selected_row"].as<std::string>()+" "+det["available"].as<std::string>();
        for(const auto *suffix:{"-value.f64","-slot.i64","-causes.u16"})inventory+=" "+det["files"][stem+suffix].as<std::string>();
        inventory+='\n';
      }
      n["cal_payload_inventory_sha256"]=citlali::utils::sha256(inventory);
    } else if(point_cal && codes[i]==2) {
      n["unavailable_receipt"]=point_cal->producer_networks().at(ids[i]).unavailable_receipt;
    }
    record["networks"].push_back(n);
    if(codes[i]==1 || codes[i]<0)exit=1;else if(codes[i]==2 && !exit)exit=2;
  }
  const bool assess_support=std::any_of(configs.begin(),configs.end(),
      [](const YAML::Node &n){return bool(n["window_support"]);});
  // Preserve the original network failure and its receipt. An incomplete
  // roster cannot produce a scientific continue/stop decision.
  if (assess_support && exit==0) {
    MapFileLedger receipts;
    YAML::Node report;
    report["schema"]="point-science-acquisition-band-support/v1";
    report["policy"]=std::string(point_window_support_policy);
    report["observation"]=scope.observation;report["subobservation"]=scope.subobservation;report["scan"]=scope.scan;
    report["effective_config_sha256"]=cfg["effective_config"]["sha256"];
    for (const auto &name:weighted_arrays) report["bands"][name]["networks"]=YAML::Node(YAML::NodeType::Sequence);
    std::vector<AcquisitionSupportNetwork> populations;
    for (std::size_t i=0;i<ids.size();++i) {
      const auto &root=output_layout.network(i).root;
      const auto learning=point_cal ? point_cal->producer_networks().at(ids[i]).learning
          : map_selected_fields(root/"learning-receipt.yaml","",{"window_support_sha256"});
      YAML::Node terminal;
      if (!point_cal) terminal=map_selected_fields(root/"receipt.yaml","",{"window_support_sha256"});
      const auto [digest,receipt]=citlali::cli::detail::read_acquisition_support_receipt(
          receipts,root,learning,point_cal ? nullptr : &terminal);
      require(configs[i]["window_support"] && configs[i]["window_support"].as<std::string>()==point_window_support_policy,
              "RTC support observation has a mixed or unknown policy");
      const auto n=citlali::cli::detail::acquisition_support_network(receipt,configs[i],input_digests[i],ids[i]);
      populations.push_back(n);
      YAML::Node row;row["network"]=n.network;row["receipt_sha256"]=digest;
      citlali::cli::detail::write_support_counts(row,n.counts);
      report["bands"][weighted_arrays.at(n.band)]["networks"].push_back(row);
    }
    const auto bands=acquisition_support_decisions(populations);
    for (std::size_t i=0;i<bands.size();++i) {
      auto row=report["bands"][weighted_arrays[i]];
      citlali::cli::detail::write_support_counts(row,bands[i].counts);
      const auto decision=bands[i].decision;
      row["decision"]=decision==BandWindowDecision::proceed ? "continue" :
                       decision==BandWindowDecision::unavailable ? "unavailable" : "stop";
      if (decision!=BandWindowDecision::proceed) exit=2;
    }
    receipts.verify();
    std::string digest;
    const auto path=output_layout.root()/"acquisition-window-support.yaml";
    write_yaml(path,report,&digest);
    record["acquisition_window_support"]["path"]=path.string();
    record["acquisition_window_support"]["sha256"]=digest;
    if (exit) std::cerr<<"RTC band window support stopped the observation; inspect "<<path<<'\n';
  }
  record["wall_seconds"]=std::chrono::duration<double>(std::chrono::steady_clock::now()-began).count();
  record["exit_code"]=exit;
  write_yaml(output_layout.root()/"observation-receipt.yaml",record);trace.mark("observation_receipt_written");
  std::cout<<"Native observation result: exit_code="<<exit
           <<" started_workers="<<(configured?rtc_work.team_workers:work_report.started_workers)
           <<" started_network_workers="<<work_report.started_workers<<" networks="<<ids.size()
           <<" receipt="<<std::quoted((output_layout.root()/"observation-receipt.yaml").string())<<'\n';
  return exit;
}
}
int citlali::cli::run_successor_rtc(const fs::path &input,const fs::path &output,
    RtcInvocation invocation,std::optional<fs::path> reviewed_selection,
    DevelopmentTerminal terminal,DevelopmentPtcRequest ptc,unsigned network_workers) {
  const auto request=YAML::LoadFile(input.string());
  if(request["schema"] && request["schema"].as<std::string>()=="citlali-observation-networks-v1") {
    require(invocation==RtcInvocation::development_default && !reviewed_selection,"successor.observation_requires_development_route");
    return execute_successor_observation(request,output,terminal,ptc,network_workers);
  }
  require(network_workers==1,"successor.network_workers_require_observation_request");
  require(terminal!=DevelopmentTerminal::prepare,"preparation requires an observation request");
  return execute_successor_network(input,output,invocation,reviewed_selection,terminal,ptc);
}

namespace citlali::cli {
point::LoopResult native_point::execute(const fs::path &work, unsigned workers,
                                       const std::string &observation_sha, const Reduce &reduce) {
    PreparedPointCal cal(true);
    detail::MapFileLedger originals;
    const auto input = work / "inputs/observation.json";
    const auto request = originals.read_yaml(input, observation_sha).second;
    require(execute_successor_observation(request, work / "upstream/products",
            DevelopmentTerminal::cal, {}, workers, &cal) == 0, "POINT calibration failed");
    originals.verify();
    int next = 0;
    auto result = reduce([&](int index, const fs::path &file, const fs::path &output,
                             const std::string &digest) {
        require(index == next, "POINT health or cycle out of order");
        require(execute_weighted_point(file, output, workers, &cal, index, digest) == 0,
                "POINT health or map failed");
        ++next;
    });
    require(next == result.last + 2, "POINT final cycle mismatch");
    originals.verify();
    cal.verify_at_publication(true);
    YAML::Node seal;
    seal["schema"] = "citlali-point-final-originals-v1";
    seal["observation_request_sha256"] = observation_sha;
    seal["health_request_sha256"] = cal.first_request_sha();
    seal["last_cycle_index"] = result.last;
    std::string sha;
    write_yaml(work / "final-originals.yaml", seal, &sha);
    return result;
}

int run_point_observation_session(const fs::path &first_request,const fs::path &first_output,
                                  unsigned workers,const std::string &initial_sha,bool start_at_cal) {
    const auto work=first_output.parent_path().parent_path();
    const auto expected_input=work/(start_at_cal ? "inputs/observation.json" : "health-request.json");
    const auto expected_output=work/(start_at_cal ? "upstream/products" : "health/products");
    require(work.is_absolute() && first_request==expected_input && first_output==expected_output,
            "POINT session needs its bound observation root");
    const char *fd_text=std::getenv("CITLALI_POINT_REPLY_FD");
    require(fd_text!=nullptr,"POINT session requires the coordinator reply pipe");
    const std::string_view descriptor=fd_text;
    int fd=-1;
    const auto parsed=std::from_chars(descriptor.data(),descriptor.data()+descriptor.size(),fd);
    struct stat pipe_status{};
    require(parsed.ec==std::errc{} && parsed.ptr==descriptor.data()+descriptor.size() &&
            fd>=3 && ::fstat(fd,&pipe_status)==0 && S_ISFIFO(pipe_status.st_mode),
            "POINT session reply descriptor is invalid");
    const auto next_command=[] {
        char frame[66]{};
        require(bool(std::cin.getline(frame,sizeof frame)) && !std::cin.eof(),
                "POINT session control stream ended without a complete command");
        return std::string(frame,static_cast<std::size_t>(std::cin.gcount()-1));
    };
    const auto acknowledge=[fd](const std::string &command) {
        std::cout.flush();std::cerr.flush();std::fflush(stdout);std::fflush(stderr);
        const auto reply=command+"\n";
        ssize_t written;
        do {written=::write(fd,reply.data(),reply.size());} while(written<0 && errno==EINTR);
        require(written==static_cast<ssize_t>(reply.size()),"POINT session reply failed");
    };
    PreparedPointCal cal(start_at_cal);
    detail::MapFileLedger observation_files;
    if(start_at_cal) {
        const auto command=next_command();
        const auto pass=detail::read_point_stage({work/"upstream/development.yaml",first_request,first_output,{}},
                                                 "cal",workers,command,initial_sha);
        const auto observation=observation_files.read_yaml(pass.request,pass.request_sha).second;
        const int code=execute_successor_observation(observation,pass.output,DevelopmentTerminal::cal,{},workers,&cal);
        if(code)return code;
        observation_files.verify();
        acknowledge(command);
    }
    bool sealed=false;
    for(unsigned index=0;;++index) {
        const auto command=next_command();
        if(command=="finish") {
            require(index>=2 && (!start_at_cal || sealed),"POINT session finished before M0 or final input check");
            return 0;
        }
        require(!sealed,"POINT session already sealed");
        if(start_at_cal && command=="verify-originals") {
            require(index>=2,"POINT session input check before M0");
            detail::PointPhaseClock clock;
            const auto before=cal.original_files().io;
            const auto apt_files=cal.apt().retained_file_reads(),apt_bytes=cal.apt().retained_file_bytes();
            observation_files.verify();
            cal.verify_at_publication(true);
            YAML::Node check;
            check["schema"]="citlali-point-final-originals-v1";
            check["observation_request_sha256"]=initial_sha;
            check["health_request_sha256"]=cal.first_request_sha();
            check["last_cycle_index"]=index-2;
            check["original_files"]=cal.original_files().io.files-before.files;
            check["original_bytes"]=cal.original_files().io.bytes-before.bytes;
            check["apt_member_reads"]=cal.apt().retained_file_reads()-apt_files;
            check["apt_member_bytes"]=cal.apt().retained_file_bytes()-apt_bytes;
            check["wall_seconds"]=clock.wall_seconds();
            check["process_cpu_seconds"]=clock.cpu_seconds();
            std::string receipt_sha;
            write_yaml(work/"final-originals.yaml",check,&receipt_sha);
            sealed=true;
            acknowledge(receipt_sha);
            continue;
        }
        const auto pass=detail::read_point_observation_pass(work,index,workers,command,start_at_cal ? "" : initial_sha);
        const int code=execute_weighted_point(pass.request,pass.output,workers,&cal,
            static_cast<int>(index),pass.request_sha);
        if(code) return code;
        // Logs and protocol traffic have independent descriptors. Make the
        // stage's diagnostics visible to the coordinator before acknowledging it.
        acknowledge(command);
    }
}
int run_successor_saved_fruit(const std::filesystem::path &input,const std::filesystem::path &output,bool validate_only) {
    return execute_saved_fruit(input,output,validate_only);
}
int run_successor_saved_map(const std::filesystem::path &input,const std::filesystem::path &output,unsigned workers) {
    const auto request=YAML::LoadFile(input.string());
    if(request["schema"] && (request["schema"].as<std::string>()=="citlali-configured-weighted-point-v1" || request["schema"].as<std::string>()=="citlali-configured-weighted-science-v1"))return execute_weighted_point(input,output,workers);
    require(workers==1,"successor.saved_MAP_requires_serial_execution_for_this_profile");
    if(request["schema"] && (request["schema"].as<std::string>()=="point-152389-jinc-ast-v1" || request["schema"].as<std::string>()=="oof-a2000-altaz-ast-v1"))return execute_jinc_ast(input,output);
    return execute_saved_map(input,output);
}
}
