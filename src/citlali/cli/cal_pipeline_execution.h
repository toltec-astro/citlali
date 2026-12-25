#include "oof_development_scope.h"
// Private application adapter. YAML/NetCDF/APT parsing stays outside CAL/AST.
#include <citlali/core/pipeline/timestream_cal_pipeline.h>
#include "cal_opacity_header.h"
#include "cal_pointing_offsets.h"
#include "cal_ast_frame.h"
#include "point_saved_apt.h"
#include <citlali/core/pipeline/timestream_ptc_cal_source.h>

namespace {
struct CalObservationInput {
    std::shared_ptr<const RawTelescopeTrajectory> trajectory;
    std::shared_ptr<const NativePointingOffsetModel> offsets;
    std::optional<citlali::cli::detail::CalSkyCenter> sky_center;
    std::string offset_identity;
    citlali::cli::detail::CalOpacityHeader opacity;
    PointAtmosphere atmosphere = PointAtmosphere::standard;
};
CalObservationInput prepare_cal_observation(const YAML::Node &cfg,const NativeObservationScope &scope,bool source_offset_altaz=false,
    const Eigen::VectorXd *common_offset_support=nullptr,const YAML::Node *saved_cal=nullptr) {
    const auto telescope_path=checked_file(cfg["telescope"]);
    netCDF::NcFile tel(telescope_path.string(),netCDF::NcFile::read);
    require(read_netcdf_scalar<int>(tel,"Header.Dcs.ObsNum")==scope.observation &&
        read_netcdf_scalar<int>(tel,"Header.Dcs.SubObsNum")==scope.subobservation &&
        read_netcdf_scalar<int>(tel,"Header.Dcs.ScanNum")==scope.scan,
        "AST/CAL telescope observation mismatch");
    require(read_netcdf_scalar<double>(tel,"Header.Source.Epoch")==2000 &&
        read_netcdf_scalar<int>(tel,"Header.Source.CoordSys")==0,
        "AST bounded V2 adapter requires declared J2000 radec source frame");
    auto series=[&](const std::string &name,const std::string &unit) {
        const auto var=tel.getVar(name);require(!var.isNull() && var.getDimCount()==1,"AST telescope series absent: "+name);
        std::string actual;const auto attr=var.getAtt("units");require(!attr.isNull(),"AST telescope series unit absent: "+name);attr.getValues(actual);
        require(actual==unit,"AST telescope series unit differs: "+name);
        Eigen::VectorXd values(var.getDim(0).getSize());var.getVar(values.data());return values;
    };
    const auto effective_path=checked_file(cfg["effective_config"]);const auto effective=YAML::LoadFile(effective_path.string());
    const bool horizontal_point=citlali::cli::detail::allows_horizontal_point_cal(
        cfg,scope.observation,scope.subobservation,scope.scan,effective);
    const auto sky_center=citlali::cli::detail::cal_sky_center(
        series("Header.Source.Ra","rad"),series("Header.Source.Dec","rad"),horizontal_point);
    NativeTelescopeData data;
    data["TelTime"]=series("Data.TelescopeBackend.TelTime","sec");
    for(const auto *key:{"TelAzAct","TelElAct","TelElCor"})
        data[key]=series("Data.TelescopeBackend."+std::string(key),"rad");
    if(sky_center) {
        data["TelRa"]=series("Data.TelescopeBackend.SourceRaAct","rad");
        data["TelDec"]=series("Data.TelescopeBackend.SourceDecAct","rad");
        data["ActParAng"]=series("Data.TelescopeBackend.ActParAng","rad");
    }
    if(source_offset_altaz || !sky_center) {
        for(const auto *key:{"SourceAz","SourceEl","TelAzCor"})
            data[key]=series("Data.TelescopeBackend."+std::string(key),"rad");
        // Apply the same telescope-support unwrap in live CAL and saved MAP,
        // before either interpolates the source track at native network times.
        for(const auto *key:{"TelAzAct","TelElAct","TelAzCor","TelElCor","SourceAz","SourceEl"})
            engine_utils::fix_periodic_boundary(data.at(key),M_PI,1.99*M_PI,2*M_PI);
    }
    YAML::Node selected;
    const std::string input_name=std::to_string(scope.observation)+"_"+std::to_string(scope.subobservation)+"_"+std::to_string(scope.scan);
    unsigned matches=0;
    for(const auto &input:effective["inputs"])if(input["meta"]["name"].as<std::string>()==input_name) {
        for(const auto &cal:input["cal_items"])if(cal["type"].as<std::string>()=="astrometry") {selected=YAML::Clone(cal);++matches;}
    }
    require(matches==1,"AST pointing requires one exact observation's astrometry item");
    if (citlali::cli::detail::configured_bracket_request(cfg)) {
        const auto profile = effective["successor"];
        require(profile["schema"].as<std::string>() == citlali::cli::detail::bracket_schema &&
                !profile["feedback"]["enabled"].as<bool>() && !effective["coadd"]["enabled"].as<bool>(),
                "bracket SCIENCE requires individual M0 execution");
        const auto grid = profile["map"]["target_grid"];
        require(sky_center && grid["center_ra_rad"].as<double>() == sky_center->ra_rad &&
                grid["center_dec_rad"].as<double>() == sky_center->dec_rad,
                "requested TAN grid center differs from the acquisition tangent center");
        const auto entries = selected["pointing_offsets"];
        require(entries.size() == 3, "bracket SCIENCE requires azimuth, elevation and MJD epochs");
        for (const auto &entry : entries) {
            if (const auto epochs = entry["modified_julian_date"]) {
                require(epochs.size() == 2 && epochs[0].as<double>() > 0 &&
                        epochs[1].as<double>() > epochs[0].as<double>(),
                        "bracket SCIENCE requires two increasing actual MJD epochs");
            } else {
                require(entry["value_arcsec"].size() == 2, "bracket SCIENCE requires two offsets per axis");
            }
        }
    }
    auto offsets=std::make_shared<const NativePointingOffsetModel>(
        saved_cal ? citlali::cli::detail::read_saved_cal_pointing_offsets(
            selected["pointing_offsets"],data.at("TelTime"),*saved_cal) :
        citlali::cli::detail::read_cal_pointing_offsets(
            selected["pointing_offsets"],data.at("TelTime"),common_offset_support));
    return {std::make_shared<const RawTelescopeTrajectory>(std::move(data)),offsets,sky_center,
        "sha256:"+citlali::utils::sha256_file(effective_path)+":inputs:"+input_name+":astrometry",
        citlali::cli::detail::read_cal_opacity_header(tel)};
}
struct ConnectedCal { YAML::Node receipt; PtcCalSource source; };
ConnectedCal execute_connected_cal(const CalRtcSource &source,const YAML::Node &cfg,
    const apt::VerifiedBundle &verified,const pipeline::CanonicalAptDetectorRelationV2 &relation,
    const std::vector<int> &channels,const fs::path &destination,RtcPerformanceTrace &performance,
    const CalObservationInput *common=nullptr,
    const Eigen::VectorXd *common_offset_support=nullptr,
    citlali::cli::detail::PointCalNetwork *point_cal=nullptr) {
    performance.mark("CAL_start");
    const auto started=std::chrono::steady_clock::now();
    const auto grid=source.rtc_terminal_handle()->grid_handle();const auto scope=grid->align_handle()->scope();
    const auto telescope_path=checked_file(cfg["telescope"]);
    const std::string telescope_identity="sha256:"+citlali::utils::sha256_file(telescope_path);
    const auto &apt_identity=citlali::cli::detail::admitted_apt_identity(verified,checked_file(cfg["manifest"]),
        cfg["manifest"]["sha256"].as<std::string>());
    require(scope.observation==relation.observation().observation &&
            scope.subobservation==relation.observation().subobservation && scope.scan==relation.observation().scan,
            "CAL selected APT belongs to another observation");
    for(const auto &[name,unit]:std::array<std::pair<std::string,std::string>,3>{{
        {"flxscale","mJy/beam/xs"},{"x_t","arcsec"},{"y_t","arcsec"}}}) {
        const auto it=std::find_if(verified.fields.begin(),verified.fields.end(),[&](const auto &f){return f.name==name;});
        require(it!=verified.fields.end() && it->unit==unit,"CAL/AST selected APT field convention differs: "+name);
    }
    std::vector<CalDetectorFactor> factors;std::vector<AstRtcDetectorGeometry> geometry;
    for(std::size_t d=0;d<grid->detectors().size();++d) {
        const auto &g=grid->detectors()[d];const auto channel=channels.at(d);
        const auto &binding=grid->align_handle()->paired_handle()->network(g.network).detector(g.detector);
        const auto &mapping=grid->align_handle()->paired_handle()->network(g.network).mapping_authority();
        require(mapping.x.meaning_id=="kidscpp:gainlintrend:x:meaning" && mapping.x.unit_or_scale_id=="dimensionless" &&
            mapping.producer_interface_id==native_paired_xr_producer_interface_id,
            "CAL ordinary-xs admission does not support this producer's measured-channel convention");
        const auto edge=std::find_if(relation.bindings().begin(),relation.bindings().end(),[&](const auto &b){return b.network==g.network && b.channel==channel;});
        require(edge!=relation.bindings().end(),"CAL target-to-source relation absent");
        const auto row=std::find_if(verified.apt.rows.begin(),verified.apt.rows.end(),[&](const auto &r){return r.uid==edge->output_uid;});
        require(row!=verified.apt.rows.end() && row->network==g.network && row->channel==channel && row->array==edge->array,
                "CAL selected child row identity differs from RTC acquisition");
        const auto row_identity=apt_identity+":row="+std::to_string(row->uid);
        const double f=field(*row,"flxscale");
        factors.push_back({binding,row_identity,static_cast<int>(row->array),edge->disposition==apt::RelationDisposition::matched,
                           std::isfinite(f)?std::optional<double>{f}:std::nullopt});
        geometry.push_back({binding,row_identity,field(*row,"x_t"),field(*row,"y_t"),static_cast<int>(row->array)});
    }
    std::optional<CalObservationInput> local;
    if(!common)local=prepare_cal_observation(cfg,scope,false,common_offset_support);
    const auto &observation=common?*common:*local;
    const auto &center=observation.sky_center;
    const auto &offsets=observation.offsets;
    const auto &opacity_header=observation.opacity;
    performance.mark("CAL_AST_start");
    auto ast=center ? AstRtcCoordinates::realize_v2(grid,scope,telescope_identity,observation.trajectory,
        center->ra_rad,center->dec_rad,observation.offset_identity,offsets,std::move(geometry))
        : AstRtcCoordinates::realize_source_offset_altaz(grid,scope,telescope_identity,observation.trajectory,
            observation.offset_identity,offsets,std::move(geometry));
    performance.mark("CAL_AST_complete");
    performance.array("AST_output_pointing_and_shared_elevation",ast->logical_owned_numeric_bytes(),1,grid->detectors().size()+grid->time_axes().size());
    // Owner 2026-09-18: one observation-associated reading is constant over
    // that observation. Preserve the header's actual update text; do not
    // manufacture a sampled series or assert an unverified time conversion.
    double observation_first=std::numeric_limits<double>::infinity(),observation_last=-observation_first;
    for(auto network:grid->align_handle()->participant_network_ids()) {
        const auto &axis=grid->align_handle()->paired_handle()->network(network).occurrence_axis();
        observation_first=std::min(observation_first,grid->align_handle()->occurrence_assignment(network,axis.first_native_row()).assigned_time_unix_sec);
        observation_last=std::max(observation_last,grid->align_handle()->occurrence_assignment(network,axis.past_last_native_row()-1).assigned_time_unix_sec);
    }
    std::vector<CalWvrRecord> opacity_records;
    if(opacity_header.tau225)
        opacity_records.push_back({telescope_identity+":Header.Radiometer.Tau",std::nullopt,*opacity_header.tau225,true,NAN,NAN});
    auto wvr=CalWvrEvidence::learn(scope,telescope_identity,
        "ALIGN:exact-RTC-occurrence-integration-midpoint:Unix-seconds",std::move(opacity_records),
        CalWvrObservationInterval{observation_first,observation_last});
    auto evidence=CalEvidence::learn(source,ast,wvr,CalAtmosphereSurface::frozen(),apt_identity,std::move(factors));
    performance.mark("CAL_learn_complete");
    const auto learned=std::chrono::steady_clock::now();
    auto plan=CalPlan::consider(evidence,source.val_snapshot_handle(),1,observation.atmosphere);
    performance.mark("CAL_plan_complete");
    performance.array("CAL_plan_entries",source.rtc_terminal_handle()->finalization().scheduled_slots,sizeof(CalPlan::Entry),grid->detectors().size());
    const auto considered=std::chrono::steady_clock::now();
    auto signal=CalAppliedSignal::apply(plan,source,source.val_snapshot_handle());
    auto val=ValSnapshot::commit_cal_output(source.val_snapshot_handle(),ValCalOutputFacts::preserve(signal));
    performance.mark("CAL_apply_complete");
    performance.array("CAL_output_cells",signal->logical_owned_cell_bytes(),1,grid->detectors().size());
    const auto applied=std::chrono::steady_clock::now();
    YAML::Node record;record["schema"]="citlali-cal-output-v1";
    record["state"]=signal->available_count()?"calibrated-development-signal":"no-calibrated-output";
    record["available"]=signal->available_count();record["scheduled"]=source.rtc_terminal_handle()->finalization().scheduled_slots;
    record["input_RTC_attempt"]=grid->applied_handle()->plan_handle()->attempt();record["CAL_plan"]=plan->instance();
    record["input_VAL_generation"]=source.val_snapshot_handle()->generation().value;record["output_VAL_generation"]=val->generation().value;
    record["unit"]=std::string(signal->unit);record["observable"]=std::string(signal->observable);
    record["reference_frequency_GHz"]=std::vector<int>{272,214,150};record["reference_alpha"]=0;record["X_ref"]=0;
    record["selected_child_APT"]=apt_identity;record["factor_application"]="selected-child-flxscale-once;no-parent-or-embodied-rescale-reapplication";
    record["application_counts_on_available_samples"]["selected_flxscale"]=1;
    const bool omitted=plan->atmosphere_policy()!=PointAtmosphere::standard;
    record["application_counts_on_available_samples"]["target_atmosphere"]=omitted ? 0 : 1;
    if(omitted) {
        record["point_extinction_omitted"]=true;
        record["point_use"]="astrometry-only";
        record["point_atmosphere_reason"]=plan->atmosphere_policy()==PointAtmosphere::outside_domain ?
            "outside-domain" : "forced-control";
    }
    record["application_counts_on_available_samples"]["target_unit_identity"]=1;
    record["application_counts_on_available_samples"]["parent_factors_or_embodied_rescales"]=0;
    record["atmosphere_operator"]=std::string(CalAtmosphereSurface::operator_id);
    record["atmosphere_contract_sha256"]=std::string(CalAtmosphereSurface::contract_sha256);
    record["atmosphere_nodes_sha256"]=std::string(CalAtmosphereSurface::nodes_sha256);
    record["passband_sha256"]=std::string(CalAtmosphereSurface::passband_sha256);
    record["WVR_source"]=wvr->source_identity();record["WVR_method"]=std::string(wvr->method_id());
    record["WVR_policy"]=std::string(wvr->policy);record["WVR_records"]=wvr->records().size();
    record["WVR_cause"]=std::string(cal_wvr_cause_name(wvr->at(observation_first).cause));
    record["WVR_single_reading_constant"]=wvr->single_reading();
    record["WVR_observation_first_unix_sec"]=observation_first;record["WVR_observation_last_unix_sec"]=observation_last;
    record["WVR_source_update_text"]=opacity_header.update_text;
    record["WVR_source_time_mapping"]=wvr->single_reading()?"not-required-for-singleton;raw-header-update-preserved":"unavailable-no-reading";
    record["WVR_variability_measured"]=false;
    record["WVR_input_limitation"]=wvr->single_reading()?
        "one observation-associated opacity reading; within-observation variability is unmeasured; atmosphere correction still uses each sample's elevation":
        "no opacity reading supplied; CAL remains unavailable";
    if(wvr->single_reading()) {
        record["WVR_record_identity"]=wvr->records().front().identity;
        record["WVR_constant_tau225"]=wvr->records().front().tau225;
        record["WVR_admission"]="owner-approved-observation-header;no-producer-invalid-flag-supplied;numeric-validity-checked-by-CAL";
    }
    record["opacity_quality_method"]=std::string(wvr->quality_method);
    record["opacity_quality"]=std::string(cal_opacity_quality_name(evidence->opacity_quality().classification));
    record["quality_window_first_unix_sec"]=evidence->opacity_quality().first;record["quality_window_last_unix_sec"]=evidence->opacity_quality().last;
    record["quality_cause"]=evidence->opacity_quality().cause;
    record["quality_summary_available"]=evidence->opacity_quality().summary_available;
    if(evidence->opacity_quality().summary_available) {
        record["quality_mean_tau225"]=evidence->opacity_quality().mean;
        record["quality_min_tau225"]=evidence->opacity_quality().minimum;
        record["quality_max_tau225"]=evidence->opacity_quality().maximum;
    }
    citlali::cli::detail::write_cal_ast_frame(record,ast->fk5_center());
    record["AST_telescope"]=ast->telescope_identity();record["AST_pointing_offset"]=ast->offset_identity();
    for(const auto time:offsets->support_times_unix_sec())
        record["AST_pointing_offset_support_unix_sec"].push_back(time);
    record["AST_pointing_offset_epoch_conversion"]="OG-whole-Unix-seconds-v1";
    record["AST_angle_filtering_applied"]=false;record["r_calibrated"]=false;
    record["conditional_and_total_uncertainty"]=std::string(signal->uncertainty);
    record["literal_peak_response_qualified"]=false;record["science_qualified"]=false;
    record["PTC_executed"]=false;record["MAP_executed"]=false;
    record["numerical_layout"]="supported slots only: slot.i64 and value.f64; causes.u16 covers every original RTC slot, little endian";
    if(point_cal)record["payload_storage"]="observation-memory";
    record["cause_bits"]["rtc_unavailable"]=1;record["cause_bits"]["direct_replacement_or_exclusion"]=2;
    record["cause_bits"]["invalid_factor"]=4;record["cause_bits"]["outside_supported_calibration"]=8;
    record["cause_bits"]["invalid_atmosphere"]=16;record["cause_bits"]["pointing_unavailable"]=32;record["cause_bits"]["numeric_failure"]=64;
    for(std::size_t d=0;d<grid->detectors().size();++d) {
        const auto stem="channel-"+std::to_string(channels[d]);
        citlali::cli::detail::PointCalChannel payload{channels[d],{},{},{}};
        YAML::Node detector;detector["channel"]=channels[d];detector["selected_row"]=evidence->factors()[d].selected_row_identity;
        if(!std::isfinite(ast->geometry()[d].x_t_arcsec) || !std::isfinite(ast->geometry()[d].y_t_arcsec))
            detector["AST_coordinate_cause"]="missing-detector-geometry:selected-APT-offset-unavailable";
        detector["array"]=evidence->factors()[d].array;detector["uniquely_matched"]=evidence->factors()[d].uniquely_matched;
        if(evidence->factors()[d].flxscale_mJy_beam_per_x)detector["selected_flxscale"]=*evidence->factors()[d].flxscale_mJy_beam_per_x;
        std::map<std::uint16_t,std::size_t> counts;
        payload.causes.reserve(grid->detectors()[d].scheduled_count);
        for(std::size_t s=0;s<grid->detectors()[d].scheduled_count;++s) {
            const auto cause=val->committed_cal_output_facts_handle()->at(signal,d,s);++counts[cause];
            payload.causes.push_back(cause);
            if(const auto value=signal->value(d,s)) {
                payload.slots.push_back(static_cast<std::int64_t>(s));
                payload.values.push_back(*value);
            }
        }
        detector["available"]=payload.values.size();
        for(const auto &[cause,count]:counts)detector["joint_cause_counts"][std::to_string(cause)]=count;
        if(point_cal) {
            detector["files"]=payload.declarations();
            point_cal->channels.push_back(std::move(payload));
        } else {
            citlali::cli::detail::write_native_binary<double>(destination/(stem+"-value.f64"),payload.values);
            citlali::cli::detail::write_native_binary<std::int64_t>(destination/(stem+"-slot.i64"),payload.slots);
            citlali::cli::detail::write_native_binary<std::uint16_t>(destination/(stem+"-causes.u16"),payload.causes);
            for(const auto *suffix:{"-value.f64","-slot.i64","-causes.u16"})
                detector["files"][stem+suffix]=citlali::utils::sha256_file(destination/(stem+suffix));
        }
        record["detectors"].push_back(detector);
    }
    record["Learn_seconds"]=std::chrono::duration<double>(learned-started).count();
    record["Consider_seconds"]=std::chrono::duration<double>(considered-learned).count();
    record["Apply_VAL_seconds"]=std::chrono::duration<double>(applied-considered).count();
    if(point_cal) {
        point_cal->cal=record;
        point_cal->receipt_sha=citlali::utils::sha256(yaml_bytes(record));
    } else {
        write_yaml(destination/"receipt.yaml",record);
    }
    performance.mark("CAL_publication_complete");return {record,PtcCalSource::bind(signal,val)};
}
} // namespace
