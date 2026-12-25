// Private configured POINT boundary. Only parsing, exact persisted-domain
// joins and stage orchestration live here; AST/health/PTC/FRUIT/MAP own science.
#include <citlali/core/pipeline/point_optical_response.h>
#include <citlali/core/pipeline/ptc_inverse_noise.h>
#include <citlali/core/pipeline/ptc_empirical_map_handoff.h>
#include <citlali/core/pipeline/val_empirical_map_handoff.h>
#include <cstdlib>
#include "point_native_schedule.h"
#include "point_weighted_bindings.h"
#include "point_band_support.h"
#include "point_local_window.h"
#include "point_a1400_policy.h"
#include "point_partial_window.h"
#include <citlali/core/pipeline/staged_output_directory.h>
#include <citlali/core/utils/fits_handle.h>
#include "point_recovery_bindings.h"
#include "point_execution_budget.h"
#include "point_cal_sources.h"
#include "point_optical_reports.h"
namespace {
const std::array<std::string,3> weighted_arrays{"a1100","a1400","a2000"};
const std::array<double,3> weighted_beams{5.,7.5,10.}, weighted_source_radii{35.,42.5,50.};
std::string point_support_digest(const PtcMask &mask) {
    citlali::utils::Sha256 hash;
    hash.update(std::to_string(mask.rows())+":"+std::to_string(mask.cols())+":row-major-binary:");
    std::vector<std::uint8_t> row(mask.cols());
    for(Eigen::Index t=0;t<mask.rows();++t) {
        for(Eigen::Index d=0;d<mask.cols();++d)row[d]=mask(t,d)!=0;
        hash.update(row.data(),row.size());
    }
    return hash.finish();
}
using citlali::cli::detail::point_number;
double point_number(const YAML::Node &node,const char *key) {
    return node[key] && !node[key].IsNull()?node[key].as<double>():NAN;
}
PointOpticalInterval point_interval(const YAML::Node &n) {
    return {n["available"].as<bool>(),point_number(n,"lower"),point_number(n,"upper"),
        n["informative_blocks"].as<std::size_t>(),n["resamples"].as<std::size_t>(),n["seed"].as<std::uint64_t>(),n["reason"].as<std::string>()};
}
std::shared_ptr<const PointOpticalPlan> point_restore_health(const YAML::Node &record,double threshold) {
    require(record["schema"].as<std::string>()=="citlali-point-optical-health-v2" &&
        record["method"].as<std::string>()==std::string(PointOpticalEvidence::method) &&
        record["bootstrap_seed_policy"].as<std::string>()==std::string(PointOpticalEvidence::seed_policy) &&
        record["min_relative_response"].as<double>()==threshold,"POINT frozen health method/threshold differs");
    PointOpticalRequest request;request.min_relative_response=threshold;
    request.a2000_cross_band_advisory=record["a2000_cross_band_advisory"].as<bool>(false);
    request.a1400_cross_band_advisory=record["a1400_cross_band_advisory"].as<bool>(false);
    require(record["bin_seconds"].as<double>()==request.bin_seconds && record["confidence_level"].as<double>()==request.confidence_level &&
        record["bootstrap_samples"].as<std::size_t>()==request.bootstrap_samples,"POINT frozen uncertainty method differs");
    std::vector<PointOpticalNetworkEvidence> evidence;
    for(const auto &n:record["networks"]) {
        PointOpticalNetworkEvidence e;e.observation_identity=n["observation_identity"].as<std::string>();
        e.cal_identity=n["cal_identity"].as<std::string>();e.source_mask_identity=n["source_mask_identity"].as<std::string>();
        e.array=n["array"].as<int>();e.network=n["network"].as<int>();e.detector_ids=n["detector_ids"].as<std::vector<std::string>>();
        e.reference_networks=n["reference_networks"].as<std::vector<int>>();e.reference_available=n["reference_available"].as<bool>();
        e.cross_array_required=n["cross_array_required"].as<bool>();e.cross_array_corroborated=n["cross_array_corroborated"].as<bool>();
        e.reference_reason=n["reference_reason"].as<std::string>();e.response_normalization=point_number(n,"response_normalization");
        for(const auto &v:n["detectors"]) {
            PointOpticalDetectorEvidence d;d.detector_id=v["detector_id"].as<std::string>();d.available_samples=v["available_samples"].as<std::size_t>();
            d.source_free_samples=v["source_free_samples"].as<std::size_t>();d.binned_samples=v["binned_samples"].as<std::size_t>();
            d.relative_response=point_number(v,"relative_response");d.correlation=point_number(v,"correlation");d.binned_residual_rms=point_number(v,"binned_residual_rms");
            d.interval=point_interval(v["interval"]);require(v["checks"].size()==6,"POINT incomplete conditional intervals");
            for(std::size_t j=0;j<6;++j)d.checks[j]=point_interval(v["checks"][j]);e.detectors.push_back(std::move(d));
        }
        evidence.push_back(std::move(e));
    }
    auto plan=PointOpticalPlan::consider(PointOpticalEvidence::restore_verified(request,std::move(evidence),
        record["bootstrap_seed_identity"].as<std::string>()));
    for(std::size_t i=0;i<plan->decisions().size();++i)for(std::size_t d=0;d<plan->decisions()[i].size();++d)
        citlali::cli::detail::validate_point_health_decision(record["networks"][i]["detectors"][d],point_optical_state_name(plan->decisions()[i][d].state),plan->decisions()[i][d].reason);
    return plan;
}
using PointSlotRange=std::pair<std::int64_t,std::int64_t>;
struct WeightedPointSegment {
    std::int64_t scan;
    std::vector<std::int64_t> slots;
    PointSlotRange native{}, common{};
};
// Only fields actually consumed by later passes outlive CAL preparation.
struct WeightedCalDomain {
    std::string observation_identity,cal_sha,rtc_identity;
    int network,array;
    std::vector<int> channels;
    std::vector<std::string> detectors;
    std::vector<std::vector<std::uint16_t>> cal_causes;
};
struct WeightedPointNetwork {
    WeightedCalDomain saved;PtcMatrix coordinates;
    std::optional<citlali::cli::detail::CalSkyCenter> sky_center;
    std::string telescope_identity;
    bool extinction_omitted=false;
    std::vector<WeightedPointSegment> segments;std::string processing_identity;
    std::map<std::int64_t,PointSlotRange> scan_windows;
    std::vector<bool> rtc_retained, cal_shortage;
    bool support_entrant(std::size_t d,const PointOpticalDecision &health) const {
        return rtc_retained.at(d) && (health.retained() ||
            (health.state==PointOpticalState::prior_unavailable && cal_shortage.at(d)));
    }
    std::vector<int> rtc_losses;
    std::string rtc_support_sha;
    double grid_epoch=0., grid_tolerance=0.;
    std::int64_t native_first=0, native_stride=1;
};
WeightedPointNetwork point_load_cal(const YAML::Node &binding,MapFileLedger &ledger,const std::string &config_sha,
                                    citlali::cli::detail::PointStageApt &stage_apt, PointOpticalNetwork &o,
                                    const citlali::cli::detail::PointCalNetwork *point_cal=nullptr,bool science=false,bool support=false) {
    WeightedPointNetwork n;
    auto s=load_saved_map_network(binding,ledger,true,true,&stage_apt,point_cal);
    require(science ? citlali::cli::detail::configured_science_scope(s.input,s.obsnum,0,2) :
            !citlali::cli::detail::configured_science_request(s.input),"configured map/network mode differs");
    require(s.input["effective_config"]["sha256"].as<std::string>()==config_sha,"POINT network effective config differs");
    std::string processing_sha;
    YAML::Node scans,published;
    if(point_cal) {
        processing_sha=point_cal->processing_sha;
        scans=point_cal->scans;published=point_cal->learning;
    } else {
        const auto processing=s.root/"processing-scans.yaml";
        auto parsed=ledger.read_yaml(processing,binding["processing_sha256"].as<std::string>());
        processing_sha=std::move(parsed.first);scans=std::move(parsed.second);
        published=map_selected_fields(s.root/"receipt.yaml","",{"processing_scans_sha256","window_support_sha256"});
    }
    n.processing_identity="sha256:"+processing_sha;
    n.native_first=s.first; n.native_stride=s.factor;
    const auto intervals=citlali::cli::detail::validate_point_processing_binding(published,s.input,scans,processing_sha,processing_sha,s.native_times.size(),support);
    std::map<std::pair<std::int64_t,std::int64_t>,PointSlotRange> common_ranges;
    if (support) {
        const auto learning=point_cal ? point_cal->learning
            : map_selected_fields(s.root/"learning-receipt.yaml","",{"window_support_sha256"});
        const auto [digest,report]=citlali::cli::detail::read_acquisition_support_receipt(
            ledger,s.root,learning,point_cal ? nullptr : &published);
        n.rtc_support_sha=digest;
        require(report["policy"].as<std::string>()==point_window_support_policy &&
                report["schema"].as<std::string>()=="point-science-window-support/v1" &&
                report["roster_state"].as<std::string>()=="stable" &&
                report["interval"].as<std::string>()=="acquisition" &&
                report["native_time_sha256"].as<std::string>()==s.learn["native_time_sha256"].as<std::string>() &&
                report["network"].as<int>()==s.network && report["band"].as<int>()==s.array &&
                report["observation"].as<int>()==s.obsnum &&
                report["subobservation"].as<int>()==s.input["subobservation"].as<int>() &&
                report["scan"].as<int>()==s.input["scan"].as<int>() &&
                report["original_parent"].as<std::string>()==s.learn["original_parent"].as<std::string>() &&
                report["effective_config_sha256"].as<std::string>()==config_sha &&
                report["input_sha256"].as<std::string>()==binding["input"]["sha256"].as<std::string>(),
                "PTC support requires the bound acquisition roster");
        std::map<int,std::pair<std::string,std::string>> states;
        for (const auto &row:report["roster"]) {
            const auto ch=row["channel"].as<int>();
            const auto state=row["state"].as<std::string>();
            require((state=="prior_ineligible" || state=="support_excluded" || state=="retained") &&
                    states.emplace(ch,std::pair{row["detector_occurrence"].as<std::string>(),state}).second,
                    "PTC RTC support duplicate channel or unknown state");
            if (state=="support_excluded") n.rtc_losses.push_back(ch);
        }
        require(states.size()==s.channels.size(),"PTC RTC support cohort differs from CAL");
        for (std::size_t d=0; d<s.channels.size(); ++d) {
            const auto &entry=states.at(s.channels[d]);
            require(entry.first==s.learn["detectors"][d]["occurrence"].as<std::string>(),
                    "PTC support native detector identity differs");
            n.rtc_retained.push_back(entry.second=="retained");
        }
        n.grid_epoch=scans["grid_first_unix_seconds"].as<double>();
        n.grid_tolerance=scans["association_tolerance_seconds"].as<double>();
        require(std::isfinite(n.grid_epoch) && std::isfinite(n.grid_tolerance) && n.grid_tolerance>0,
                "PTC support common scan relation invalid");
        for (const auto &scan:scans["scans"]) {
            const auto id=scan["scan"].as<std::int64_t>();
            const auto scope=scan["science_slots"].as<std::vector<std::int64_t>>();
            require(scope.size()==2 && scope[0]>=0 && scope[0]<scope[1],"PTC support scan scope invalid");
            n.scan_windows.emplace(id,PointSlotRange{scope[0],scope[1]});
            const auto spans=scan["support_window_slots"], native=scan["science_native"];
            require(spans.IsSequence() && spans.size()==(native ? native.size() : 0),"PTC support native span binding missing");
            auto end=scope[0];
            for (std::size_t i=0; i<spans.size(); ++i) {
                const auto span=spans[i].as<std::vector<std::int64_t>>();
                require(span.size()==2 && span[0]>=end && span[1]>span[0] && span[1]<=scope[1],
                        "PTC support native spans out of order");
                common_ranges.emplace(std::pair{id,native[i][0].as<std::int64_t>()},PointSlotRange{span[0],span[1]});
                end=span[1];
            }
        }
    }
    o.observation_identity=s.observation_identity;o.cal_identity="sha256:"+s.cal_sha;o.array=s.array;o.network=s.network;o.detector_ids=s.detectors;
    o.source_mask_identity=o.cal_identity+":"+n.processing_identity+":delta-source-AltAz:radius-arcsec="+std::to_string(weighted_source_radii[s.array]);
    o.science_blocks.assign(s.scheduled,-1);
    for(const auto &interval:intervals) {
        const auto lo=interval.first,hi=interval.past_last;WeightedPointSegment segment{interval.scan,{}};
        for(std::size_t t=0;t<s.scheduled;++t)if(const auto row=s.first+t*s.factor;row>=static_cast<std::size_t>(lo) && row<static_cast<std::size_t>(hi)) {
            require(o.science_blocks[t]<0,"POINT overlapping science support");o.science_blocks[t]=segment.scan;segment.slots.push_back(t);
        }
        segment.native={lo,hi};
        if (support) segment.common=common_ranges.at({interval.scan,lo});
        if(support || !segment.slots.empty())n.segments.push_back(std::move(segment));
    }
    require(!n.segments.empty() || (support && !n.scan_windows.empty()),"POINT no processing science support");
    o.values=PtcMatrix::Zero(s.scheduled,s.detectors.size());o.eligible=PtcMask::Zero(o.values.rows(),o.values.cols());o.source_free=o.eligible;
    const auto native_pointing=citlali::cli::detail::weighted_point_native_schedule(
        s.native_times,s.first,s.factor,s.scheduled,*s.observation.trajectory,
        *s.observation.offsets,s.observation.sky_center,o.times_unix_sec,science);
    n.sky_center=s.observation.sky_center;
    n.telescope_identity=s.cal["AST_telescope"].as<std::string>();
    n.extinction_omitted=static_cast<const YAML::Node &>(s.cal)["point_extinction_omitted"].as<bool>(false);
    n.coordinates.resize(s.scheduled,2*s.detectors.size());
    for(std::size_t d=0;d<s.detectors.size();++d) {
        const auto &record=s.cal["detectors"][d];const auto count=record["available"].as<std::size_t>();
        const auto stem="channel-"+std::to_string(s.channels[d]);const auto root=s.root/"donor-continuity/cal";
        citlali::cli::detail::PointCalChannel from_disk{s.channels[d],{},{},{}};
        if(!point_cal) {
            for(const auto *suffix:{"-value.f64","-slot.i64"})
                ledger.bind_channel(root/(stem+suffix),record["files"][stem+suffix].as<std::string>());
            from_disk.values=map_read_array<double>(root/(stem+"-value.f64"),count);
            from_disk.slots=map_read_array<std::int64_t>(root/(stem+"-slot.i64"),count);
        }
        const auto &channel=point_cal ? point_cal->channels.at(d) : from_disk;
        const auto &values=channel.values;
        const auto &slots=channel.slots;
        std::size_t seen=0;for(std::size_t t=0;t<s.scheduled;++t)if(s.cal_causes[d][t]==0) {
            require(seen<count && slots[seen]==static_cast<std::int64_t>(t) && std::isfinite(values[seen]),"POINT CAL values/support join differs");
            o.values(t,d)=values[seen++];o.eligible(t,d)=o.science_blocks[t]>=0;
        }
        require(seen==count,"POINT excess CAL values");const auto [gx,gy]=s.geometry[d];const auto xy=native_pointing.map_coordinates(gx,gy);
        n.coordinates.col(2*d)=xy.col(0);n.coordinates.col(2*d+1)=xy.col(1);
        const auto mask=native_pointing.source_offset.outside_source_radius(gx,gy,weighted_source_radii[s.array]);
        for(std::size_t t=0;t<s.scheduled;++t)o.source_free(t,d)=mask[t] && o.eligible(t,d);
    }
    if (support) {
        for (std::size_t d=0;d<s.channels.size();++d)
            n.cal_shortage.push_back(citlali::cli::detail::point_cal_support_shortage(s.cal_causes[d],o.science_blocks));
    }
    n.saved={std::move(s.observation_identity),std::move(s.cal_sha),std::move(s.rtc_identity),
             s.network,s.array,std::move(s.channels),std::move(s.detectors),std::move(s.cal_causes)};
    return n;
}

// One immutable original-CAL domain for the duration of one weighted
// observation. Stage-specific requests, models and outputs use their own ledger.
class PreparedPointCal {
public:
    explicit PreparedPointCal(bool from_producer=false) : from_producer_(from_producer) {}
    bool uses_channel_memory() const { return from_producer_; }
    auto &producer_networks() { return handoff_; }
    const auto &admit_setup_apt(const fs::path &manifest,const std::string &sha) {
        return sources_.apt.select(manifest,sha);
    }
    std::size_t admitted_channels() const { return admitted_channels_; }
    bool ready() const { return !networks_.empty(); }
    const auto &networks() const { return networks_; }
    const auto &optical() const { return optical_; }
    const auto &apt() const { return sources_.apt; }
    const auto &original_files() const { return sources_.files; }
    void bind_health(const fs::path &produced) { health_sha_=citlali::utils::sha256_file(produced); }
    const std::string &health_sha() const { return health_sha_; }
    void freeze_health(std::shared_ptr<const PointOpticalPlan> plan,const YAML::Node &record) {
        require(from_producer_ && !health_plan_ && plan,"POINT health already frozen or outside observation");
        health_sha_=citlali::utils::sha256(yaml_bytes(record));
        health_plan_=std::move(plan);
    }
    const auto &health_plan() const { return health_plan_; }
    const std::string &first_request_sha() const { return first_request_sha_; }
    void set_first_request_sha(const std::string &sha) { first_request_sha_=sha; }
    void prepare_or_recheck(const YAML::Node &request,const std::string &config_sha,bool science,bool support) {
        if(ready()) {
            sources_.verify_reuse(request,config_sha);
            return;
        }
        sources_.bind_domain(request,config_sha);
        std::vector<std::pair<WeightedPointNetwork,PointOpticalNetwork>> loaded;
        std::set<int> seen;
        std::array<bool,3> arrays{};
        for(const auto &binding_row:request["networks"]) {
            auto &[network,signal]=loaded.emplace_back();
            if(from_producer_) {
                const fs::path root=binding_row["root"].as<std::string>();
                auto it=handoff_.begin();
                require(it!=handoff_.end() && it->second.root==root,
                        "POINT CAL handoff missing, repeated or reordered network");
                network=point_load_cal(binding_row,sources_.files,config_sha,sources_.apt,signal,&it->second,science,support);
                require(network.saved.network==it->first,"POINT CAL handoff network differs");
                admitted_channels_+=it->second.channels.size();
                handoff_.erase(it); // This network now lives in the immutable prepared domain.
            } else {
                network=point_load_cal(binding_row,sources_.files,config_sha,sources_.apt,signal,nullptr,science,support);
            }
            require(seen.insert(network.saved.network).second &&
                    network.saved.observation_identity==loaded.front().first.saved.observation_identity,
                    "weighted POINT network/observation domain differs");
            require(network.sky_center==loaded.front().first.sky_center &&
                    network.telescope_identity==loaded.front().first.telescope_identity,
                    "configured observation telescope or celestial center differs between networks");
            arrays.at(network.saved.array)=true;
        }
        require(std::all_of(arrays.begin(),arrays.end(),[](bool v){return v;}),"weighted POINT requires all three arrays");
        require(handoff_.empty(),"POINT CAL handoff contains unused networks");
        std::sort(loaded.begin(),loaded.end(),[](const auto &a,const auto &b){return a.first.saved.network<b.first.saved.network;});
        for(auto &[network,signal]:loaded) {
            networks_.push_back(std::move(network));
            optical_.push_back(std::move(signal));
        }
    }
    void verify_at_publication(bool reused) {
        sources_.verify_publication(reused);
    }
private:
    bool from_producer_;
    citlali::cli::detail::PointCalHandoff handoff_;
    std::size_t admitted_channels_=0;
    std::string health_sha_,first_request_sha_;
    std::shared_ptr<const PointOpticalPlan> health_plan_;
    citlali::cli::detail::PointCalSources sources_;
    std::vector<WeightedPointNetwork> networks_;
    std::vector<PointOpticalNetwork> optical_;
};
FruitOffsetModel point_read_model(const YAML::Node &binding,MapFileLedger &ledger,int array,double pixel,
    const std::string &observation,const std::string &health_sha,int cycle,PointWeighting weighting,
    const AstRtcTanGrid &wcs,bool science) {
    const fs::path path=binding["candidate"]["path"].as<std::string>();
    auto [sha,bytes]=ledger.read_bytes(path,binding["candidate"]["sha256"].as<std::string>());
    const fs::path feedback_path=binding["feedback"]["path"].as<std::string>();
    const fs::path bundle_path=binding["bundle"]["path"].as<std::string>();
    const auto feedback=ledger.read_yaml(feedback_path,binding["feedback"]["sha256"].as<std::string>()).second;
    const auto [bundle_sha,bundle]=ledger.read_yaml(bundle_path,binding["bundle"]["sha256"].as<std::string>());
    require(bundle["coefficient_family"].as<std::string>()==PtcEmpiricalCoefficients::family_for(weighting),
        "POINT feedback belongs to a different weighting arm");
    const auto map_sha=ledger.bind(bundle_path.parent_path()/"map.fits",feedback["map_sha256"].as<std::string>());
    citlali::cli::detail::validate_point_feedback_provenance(feedback,bundle,{sha,bundle_sha,map_sha,observation,"sha256:"+health_sha,weighted_arrays[array],cycle-1,science,wcs.crval1_deg,wcs.crval2_deg});
    void *buffer=bytes.data();
    std::size_t buffer_size=bytes.size();
    citlali::utils::FitsHandle handle;
    int status=0,any=0;
    fits_open_memfile(handle.address(),"POINT-feedback",READONLY,&buffer,&buffer_size,0,nullptr,&status);
    auto *f=handle.get();
    require(!status,"POINT feedback FITS open failed");int ndim=0;long axes[2]{0,0};fits_get_img_dim(f,&ndim,&status);fits_get_img_size(f,2,axes,&status);
    auto number=[&](const char *k){double v=NAN;fits_read_key(f,TDOUBLE,k,&v,nullptr,&status);return v;};
    auto string=[&](const char *k){char v[FLEN_VALUE]{};fits_read_key(f,TSTRING,k,v,nullptr,&status);return std::string(v);};
    const double cx=number("CRPIX1"),cy=number("CRPIX2"),dx=number("CDELT1"),dy=number("CDELT2"),ox=number("CRVAL1"),oy=number("CRVAL2");
    const auto frame_matches=[&] { return string("ASTFRAME")==citlali::cli::detail::configured_frame_name(science) &&
        string("CTYPE1")==(science?"RA---TAN":"AZOFFSET") && string("CTYPE2")==(science?"DEC--TAN":"ELOFFSET") &&
        string("CUNIT1")==(science?"deg":"arcsec") && string("CUNIT2")==(science?"deg":"arcsec") &&
        (!science || (string("RADESYS")=="FK5" && number("EQUINOX")==2000.)); };
    const bool header=frame_matches() && string("ARRAY")==weighted_arrays[array] && string("BUNIT")=="mJy/beam" && number("NOMBFWHM")==weighted_beams[array];
    require(!status && ndim==2 && axes[0]>0 && axes[1]>0 && header && dx==(science?wcs.cdelt1_deg:-pixel) && dy==(science?wcs.cdelt2_deg:pixel) && ox==wcs.crval1_deg && oy==wcs.crval2_deg,"POINT feedback grid/frame/unit differs");
    require(static_cast<std::size_t>(axes[0])<=std::numeric_limits<std::size_t>::max()/static_cast<std::size_t>(axes[1]),"POINT feedback plane size overflow");
    const std::size_t size=static_cast<std::size_t>(axes[0])*static_cast<std::size_t>(axes[1]);std::vector<double> values(size);std::vector<std::uint8_t> valid(size),admitted(size);
    auto check=[&](){int data=0,hdu=0;fits_verify_chksum(f,&data,&hdu,&status);require(!status && data==1 && hdu==1,"POINT feedback FITS checksum differs");};
    check();fits_read_img(f,TDOUBLE,1,size,nullptr,values.data(),&any,&status);
    auto mask=[&](const char *name,std::vector<std::uint8_t> &v){fits_movnam_hdu(f,IMAGE_HDU,const_cast<char*>(name),0,&status);long shape[2]{};int dimensions=0;fits_get_img_dim(f,&dimensions,&status);fits_get_img_size(f,2,shape,&status);
        require(!status && dimensions==2 && shape[0]==axes[0] && shape[1]==axes[1] && string("BUNIT")=="1" && string("ARRAY")==weighted_arrays[array] &&
            frame_matches() && number("CRPIX1")==cx && number("CRPIX2")==cy &&
            number("CDELT1")==dx && number("CDELT2")==dy && number("CRVAL1")==ox && number("CRVAL2")==oy,"POINT feedback plane shape/frame differs");
        check();fits_read_img(f,TBYTE,1,size,nullptr,v.data(),&any,&status);};
    // The authenticated configured-feedback producer creates unique named
    // planes. Check that invariant here as well as the complete payload digest.
    mask("VALID",valid);mask("ADMITTED",admitted);int hdu_count=0;fits_get_num_hdus(f,&hdu_count,&status);unsigned valid_count=0,admitted_count=0;
    for(int hdu=1;hdu<=hdu_count;++hdu){int type=0;fits_movabs_hdu(f,hdu,&type,&status);char name[FLEN_VALUE]{};int key_status=0;fits_read_key(f,TSTRING,"EXTNAME",name,nullptr,&key_status);
        if(!key_status){valid_count+=std::string(name)=="VALID";admitted_count+=std::string(name)=="ADMITTED";}}
    require(!status && valid_count==1 && admitted_count==1,"POINT feedback named support planes differ");
    const int close_status=handle.close();require(!status && !close_status,"POINT feedback read failed");
    for(std::size_t i=0;i<size;++i)require(valid[i]<=1 && admitted[i]<=1 && (!admitted[i] || valid[i]) &&
        (!valid[i] || std::isfinite(values[i])) && (admitted[i] || !valid[i] || values[i]==0),"POINT feedback support/value mismatch");
    return FruitOffsetModel("sha256:"+sha,{std::size_t(axes[1]),std::size_t(axes[0]),"sha256:"+sha+":grid"},cx,cy,dx*(science?3600.:1.),dy*(science?3600.:1.),std::move(values),std::move(valid),40.);
}
YAML::Node point_noise_record(const PtcDetectorNoiseEvidence &e) {
    YAML::Node n;n["eligible_samples"]=e.eligible_count;n["source_free_samples"]=e.source_free_count;n["reference_samples"]=e.reference_count;n["remaining_samples"]=e.remaining_count;
    point_number(n,"reference_variance",e.reference_variance.value_or(NAN));point_number(n,"remaining_variance",e.remaining_variance.value_or(NAN));
    point_number(n,"cleaning_coefficient",e.cleaning_coefficient.value_or(NAN));point_number(n,"map_coefficient",e.map_coefficient.value_or(NAN));
    n["reference_reason"]=e.reference_reason;n["remaining_reason"]=e.remaining_reason;return n;
}
// Diagnostic rasters are separately authenticated signed source operands, not
// ordinary threshold-selected source publications. The native FRUIT owner
// retains the same AltAz containing-pixel projection used by ordinary feedback.
FruitOffsetModel point_recovery_raster(const YAML::Node &binding,MapFileLedger &ledger,
    const std::string &array) {
    const auto path=checked_file(binding);const auto sha=ledger.bind(path);
    const auto n=YAML::LoadFile(path.string());
    require(n["schema"].as<std::string>()=="citlali-point-recovery-raster-v1" &&
        n["array"].as<std::string>()==array && n["frame"].as<std::string>()=="delta-source-AltAz" &&
        n["unit"].as<std::string>()=="mJy/nominal beam","recovery raster identity differs");
    const auto values=n["values"].as<std::vector<double>>();
    require(values.size()==1681,"recovery raster shape differs");
    std::vector<std::uint8_t> valid(1681,1);
    for(std::size_t i=0;i<values.size();++i) {
        const double x=(20.-double(i%41))*2.,y=(double(i/41)-20.)*2.;
        require(std::isfinite(values[i]) && (std::hypot(x,y)<36. || values[i]==0.),
            "recovery raster nonfinite or outside prescribed taper");
    }
    return FruitOffsetModel("sha256:"+sha,{41,41,"recovery-grid:"+sha},21,21,-2,2,values,valid,40.);
}
int execute_weighted_point(const fs::path &input,const fs::path &output,unsigned workers,
                           PreparedPointCal *observation=nullptr,int pass=-1,
                           const std::optional<std::string> &expected_request_sha=std::nullopt) {
    const auto budget=citlali::cli::detail::point_execution_budget(workers,32);
    const auto execution=budget.execution;
    Eigen::setNbThreads(1);
#ifdef _OPENMP
    omp_set_dynamic(0);omp_set_num_threads(1);
#endif
    citlali::cli::detail::PointPhaseClock total_clock,load_clock;
    YAML::Node performance;performance["schema"]="citlali-point-execution-v1";
    performance["requested_workers"]=budget.requested;
    performance["available_workers"]=budget.available.available_threads;
    performance["availability_source"]=budget.available.source;
    performance["effective_workers"]=execution.workers;
    performance["numerical_library_threads_requested"]=1;
    performance["observed_Eigen_threads"]=Eigen::nbThreads();
    auto record_phase=[&](const std::string &name,const citlali::cli::detail::PointPhaseClock &clock,
                          citlali::utils::ParallelWorkReport jobs) {
        auto row=performance["phases"][name];row["wall_seconds"]=clock.wall_seconds();
        row["process_cpu_seconds"]=clock.cpu_seconds();row["jobs"]=jobs.jobs;
        row["started_workers"]=jobs.started_workers;row["peak_active_jobs"]=jobs.peak_active_jobs;
    };
    PreparedPointCal local_cal;
    auto &cal=observation ? *observation : local_cal;
    const bool reused=cal.ready();
    const auto previous_apt_rechecks=cal.apt().retained_rechecks();
    const auto previous_original=cal.original_files().io,previous_channels=cal.original_files().channel_io;
    const auto previous_apt_files=cal.apt().retained_file_reads(),previous_apt_bytes=cal.apt().retained_file_bytes();
    MapFileLedger ledger;
    performance["saved_input_loading_policy"]=reused?"verify original CAL sources before reuse":
        "serial; shared NetCDF preparation remains serialized";
    auto publish_performance=[&](const fs::path &staging) {
        auto apt_stats=performance["saved_apt"];
        apt_stats["full_admissions"]=reused?0:cal.apt().full_admissions();
        apt_stats["network_reuses"]=reused?0:cal.apt().network_reuses();
        apt_stats["retained_generation_rechecks"]=cal.apt().retained_rechecks()-previous_apt_rechecks;
        apt_stats["retained_member_reads"]=cal.apt().retained_file_reads()-previous_apt_files;
        apt_stats["retained_member_bytes"]=cal.apt().retained_file_bytes()-previous_apt_bytes;
        auto io=performance["file_hash_io"];
        io["original_files"]=cal.original_files().io.files-previous_original.files;
        io["original_bytes"]=cal.original_files().io.bytes-previous_original.bytes;
        io["cal_channel_files"]=cal.original_files().channel_io.files-previous_channels.files;
        io["cal_channel_bytes"]=cal.original_files().channel_io.bytes-previous_channels.bytes;
        io["pass_files"]=ledger.io.files;io["pass_bytes"]=ledger.io.bytes;
        apt_stats["evicted_locators_reverified"]=reused?0:cal.apt().evicted_rechecks();
        apt_stats["selection_wall_seconds"]=reused?0.:cal.apt().selection_seconds();
        apt_stats["final_recheck"]="passed";
        performance["wall_seconds"]=total_clock.wall_seconds();
        performance["process_cpu_seconds"]=total_clock.cpu_seconds();
        performance["process_lifetime_peak_rss_bytes"]=citlali::cli::detail::point_process_peak_rss_bytes();
        write_yaml(staging/"execution.yaml",performance);
    };
    require(output.is_absolute() && !fs::exists(output),"weighted POINT needs a fresh absolute output");
    const fs::path staging=output.string()+".pending";require(!fs::exists(staging),"weighted POINT pending output exists");
    const auto [request_sha,request]=ledger.read_yaml(input,expected_request_sha);
    auto verify_sources=[&] {
        citlali::cli::detail::PointPhaseClock clock;
        cal.verify_at_publication(reused);
        ledger.verify();
        record_phase("final_source_verification",clock,{1,1,1});
    };
    const std::set<std::string> fields{"schema","stage","effective_config","networks","health","cycle_index","models","verbose","weighting_control","recovery"};
    for(const auto &e:request)require(fields.contains(e.first.as<std::string>()),"weighted POINT unknown request field");
    const bool science=request["schema"].as<std::string>()=="citlali-configured-weighted-science-v1";
    const auto* trial_env=std::getenv("POINT_A2000_TRIAL");
    const std::string trial=trial_env ? trial_env : "";
    require(trial.empty() || (!science && (trial=="combined" || trial=="nw11" || trial=="nw12")),
            "Invalid POINT 2 mm trial arm or mode");
    const int map_network=trial=="nw11" ? 11 : trial=="nw12" ? 12 : -1;
    require(science || request["schema"].as<std::string>()=="citlali-configured-weighted-point-v1","configured MAP schema differs");
    require(science || workers<=12,"POINT worker budget exceeds profile");
    require(!request["recovery"] || request["stage"].as<std::string>()=="cycle","recovery cannot change health");
    const auto stage=request["stage"].as<std::string>();require(stage=="health" || stage=="cycle","weighted POINT unknown stage");
    if(observation) {
        require(!request["recovery"] && !request["weighting_control"],"POINT session requires ordinary weighted execution");
        require(pass==0 ? stage=="health" && !reused :
                stage=="cycle" && reused && request["cycle_index"].as<int>()==pass-1 &&
                (cal.uses_channel_memory() ? request["health"].size()==2 && !request["health"]["path"] &&
                request["health"]["transport"].as<std::string>()=="observation-memory" && bool(cal.health_plan()) :
                request["health"]["path"].as<std::string>()==(input.parent_path()/"health/products/health.yaml").string()) &&
                request["health"]["sha256"].as<std::string>()==cal.health_sha(),
                "POINT session stage order or frozen health differs");
    }
    const fs::path config_path=request["effective_config"]["path"].as<std::string>();
    const auto [config_sha,config]=ledger.read_yaml(config_path,request["effective_config"]["sha256"].as<std::string>());
    const auto cfg=config["successor"];
    const auto arm=cfg["point_a1400_trial"].as<std::string>("");
    const auto policy_name=cfg["point_a1400_policy"].as<std::string>(arm);
    require(arm.empty() || (arm==policy_name && (arm=="short-rank" || arm=="peer")),
            "POINT a1400 replay and policy differ");
    const auto a1400_policy=citlali::cli::detail::PointA1400Policy::resolve(
        policy_name,observation && !science && trial=="combined");
    const auto schema=cfg["schema"].as<std::string>();
    const bool bracket=science && schema==citlali::cli::detail::bracket_schema;
    require(!bracket || (!cfg["feedback"]["enabled"].as<bool>() && cfg["map"]["target_grid"]),
            "bracket SCIENCE requires M0 and a common target grid");
    require((bracket || schema==(science?"citlali-science-compact-v1":"citlali-point-v2")) &&
        cfg["migration"].as<std::string>()==(bracket ? citlali::cli::detail::bracket_migration :
            science?"replace-legacy-science-controls-compact-v1":"replace-legacy-point-controls-v2") &&
        config["runtime"]["reduction_type"].as<std::string>()==(science?"science":"pointing") &&
        cfg["map"]["frame"].as<std::string>()==citlali::cli::detail::configured_frame_name(science) &&
        cfg["cleaning"]["method"].as<std::string>()=="noise-weighted-observed-als-v1","weighted POINT requires explicit configured profile");
    const bool comparison=cfg["weight_comparison"] && cfg["weight_comparison"].as<bool>();
    const auto control=request["weighting_control"]?request["weighting_control"].as<std::string>():"inverse-noise";
    require(control=="inverse-noise" || (comparison && stage=="cycle" && control=="equal-control"),
        "POINT equal weighting requires explicit comparison opt-in");
    const auto weighting=control=="equal-control"?PointWeighting::equal_control:PointWeighting::inverse_noise;
    const double threshold=cfg["detector_response"]["min_relative_response"].as<double>();
    const double pixel=cfg["map"]["pixel_size_arcsec"].as<double>(),cut=cfg["map"]["coverage_cut"].as<double>();
    require(std::isfinite(pixel) && pixel>0 && std::isfinite(cut) && cut>=0 && cut<=1,"weighted POINT grid request invalid");
    if(observation)require(!comparison && config["runtime"]["n_threads"].as<unsigned>()==workers,
        "POINT observation session requires the configured ordinary worker budget");
    require(!science || (!comparison && !request["recovery"] && !cfg["products"]["fit_diagnostics"].as<bool>() && !config["coadd"]["enabled"].as<bool>()),
            "SCIENCE compact route excludes POINT diagnostics, recovery and coadds");
    const bool window_support=cfg["rtc"] && cfg["rtc"]["window_support"];
    require(!window_support || cfg["rtc"]["window_support"].as<std::string>()==point_window_support_policy,"unknown POINT/SCIENCE window support policy");
    cal.prepare_or_recheck(request,config_sha,science,window_support);
    if(!reused)cal.set_first_request_sha(request_sha);
    const auto &networks=cal.networks();
    const bool omit_extinction=networks.at(0).extinction_omitted;
    for(const auto &network:networks)
        require(network.extinction_omitted==omit_extinction && (!omit_extinction || (!science && cal.uses_channel_memory())),
                "POINT requires one atmosphere treatment for all networks");
    if(science)
        require(networks.front().saved.observation_identity=="obs:"+config["inputs"][0]["meta"]["name"].as<std::string>() &&
                (networks.front().saved.observation_identity!="obs:152389_0_2")==bracket,
                "SCIENCE network and effective profile differ");
    const auto &optical=cal.optical();
    performance["cal_preparation"]=reused?"verified-reuse":"fresh";
    performance["cal_channel_transport"]=cal.uses_channel_memory()?"observation-memory":"saved-files";
    performance["cal_channels_admitted_from_memory"]=cal.admitted_channels();
    performance["cal_preparation_request_sha256"]=cal.first_request_sha();
    citlali::pipeline::StagedOutputDirectory publication(output);
    record_phase("saved_input_loading",load_clock,{networks.size(),1,1});
    if(stage=="health") {
        citlali::cli::detail::PointPhaseClock clock;
        PointOpticalExecutionReport health_execution;
        PointOpticalRequest health_request;health_request.min_relative_response=threshold;
        health_request.a2000_cross_band_advisory=!trial.empty();
        health_request.a1400_cross_band_advisory=a1400_policy.peer_advisory;
        citlali::cli::detail::PointPhaseClock part;
        const auto finish_part=[&](const char *name) {
            auto row=performance["health_timing"][name];
            row["wall_seconds"]=part.wall_seconds();
            row["process_cpu_seconds"]=part.cpu_seconds();
            part={};
        };
        const auto health=PointOpticalPlan::consider(PointOpticalEvidence::learn(optical,health_request,execution,&health_execution));
        finish_part("learn_and_consider");
        auto record=citlali::cli::detail::point_health_record(*health);
        // The frozen generation includes receipt provenance. Also bind a comparable
        // scientific record for independently located ordinary and detective runs.
        auto science=YAML::Clone(record);
        for(std::size_t i=0;i<networks.size();++i) {
            auto group=science["networks"][i];
            const auto prefix="sha256:"+networks[i].saved.cal_sha+":"+networks[i].processing_identity+":";
            const auto mask=group["source_mask_identity"].as<std::string>();
            require(group["network"].as<int>()==networks[i].saved.network && mask.starts_with(prefix),
                    "POINT health source identity differs");
            group.remove("cal_identity");group["source_mask_identity"]=mask.substr(prefix.size());
        }
        performance["health_science_sha256"]=citlali::utils::sha256(yaml_bytes(science));
        finish_part("full_record_and_science_identity");
        record["effective_config_sha256"]=config_sha;record["request_sha256"]=request_sha;
        record["source_revision"]=std::string(CITLALI_GIT_VERSION);
        if(cal.uses_channel_memory()) {
            cal.freeze_health(health,record);
            performance["health_generation_sha256"]=cal.health_sha();
            finish_part("freeze_generation");
            std::string report_sha;
            write_yaml(staging/"detector-decisions.yaml",citlali::cli::detail::point_decision_record(*health),&report_sha);
            performance["detector_decisions_sha256"]=report_sha;
            finish_part("compact_decision_report");
        } else {
            write_yaml(staging/"health.yaml",record);
            finish_part("write_replay_health");
        }
        record_phase("health",clock,health_execution.bootstrap);
        auto report_work=[&](const char *name,const auto &r) {
            auto row=performance["health_work"][name];row["jobs"]=r.jobs;
            row["started_workers"]=r.started_workers;row["peak_active_jobs"]=r.peak_active_jobs;
        };
        report_work("aggregation",health_execution.aggregation);
        report_work("references",health_execution.references);
        report_work("bootstrap",health_execution.bootstrap);
        verify_sources();
        if(observation && !cal.uses_channel_memory()) cal.bind_health(staging/"health.yaml");
        publish_performance(staging);publication.publish();return 0;
    }
    std::string health_sha;
    std::shared_ptr<const PointOpticalPlan> health;
    if(cal.uses_channel_memory()) {
        health_sha=cal.health_sha();health=cal.health_plan();
        performance["health_generation_sha256"]=health_sha;
        performance["health_transport"]="observation-memory";
    } else {
        const fs::path health_path=request["health"]["path"].as<std::string>();
        const auto saved=ledger.read_yaml(health_path,request["health"]["sha256"].as<std::string>());
        require(saved.second["effective_config_sha256"].as<std::string>()==config_sha,"POINT health config differs");
        health_sha=saved.first;health=point_restore_health(saved.second,threshold);
    }
    require(health && health->evidence_handle()->networks().size()==networks.size(),"POINT health network cohort differs");
    require(health->evidence_handle()->request().a1400_cross_band_advisory==a1400_policy.peer_advisory &&
            health->evidence_handle()->request().a2000_cross_band_advisory==!trial.empty(),
            "POINT frozen optical policy differs from map request");
    const int cycle=request["cycle_index"].as<int>();require(cycle>=0 && (cycle==0 || (cfg["feedback"]["enabled"].as<bool>() && cycle<=cfg["feedback"]["max_iters"].as<int>())),"POINT cycle outside configured budget");
    require((cycle==0 && (!request["models"] || request["models"].size()==0)) || (cycle>0 && request["models"].size()==3),"POINT feedback model set differs");
    std::string recovery_role,recovery_sha;YAML::Node recovery;
    if(request["recovery"]) {
        const auto path=checked_file(request["recovery"]);recovery_sha=ledger.bind(path);
        recovery=YAML::LoadFile(path.string());
        citlali::cli::detail::validate_point_recovery(recovery,networks.front().saved.observation_identity,config_sha,health_sha,cycle);
        require(weighting==PointWeighting::inverse_noise && pixel==2. && cut==.15 &&
            cfg["feedback"]["max_iters"].as<int>()==10 && threshold==.1 &&
            cfg["cleaning"]["ranks"]["a1100"].as<int>()==3 &&
            cfg["cleaning"]["ranks"]["a1400"].as<int>()==4 &&
            cfg["cleaning"]["ranks"]["a2000"].as<int>()==6,"recovery recipe differs");
        recovery_role=recovery["case"].as<std::string>();
    }
    YAML::Node diagnostics;diagnostics["schema"]=(science?"citlali-weighted-science-cycle-v1":"citlali-weighted-point-cycle-v1");diagnostics["cycle_index"]=cycle;
    diagnostics["frozen_health_identity"]="sha256:"+health_sha;diagnostics["coefficient_family"]=std::string(PtcEmpiricalCoefficients::family_for(weighting));
    diagnostics["normalization_interpretation"]=std::string(PtcEmpiricalCoefficients::interpretation);diagnostics["request_sha256"]=request_sha;
    const bool verbose=request["verbose"].as<bool>();
    for(int array=0;array<3;++array) {
        citlali::cli::detail::PointPhaseClock array_clock;
        const int rank=cfg["cleaning"]["ranks"][weighted_arrays[array]].as<int>();
        const auto directory=staging/weighted_arrays[array];fs::create_directory(directory);
        double ex=0,ey=0;for(std::size_t i=0;i<networks.size();++i)if(networks[i].saved.array==array) {
            const auto &signal=optical[i];
            for(Eigen::Index t=0;t<signal.values.rows();++t)for(Eigen::Index d=0;d<signal.values.cols();++d)if(signal.eligible(t,d)) {
                const auto x=networks[i].coordinates(t,2*d),y=networks[i].coordinates(t,2*d+1);if(std::isfinite(x)&&std::isfinite(y)){ex=std::max(ex,std::abs(x));ey=std::max(ey,std::abs(y));}
            }
        }
        const auto &center=networks.front().sky_center;
        auto wcs=science ? AstRtcTanGrid::centered(center.value().ra_rad,center.value().dec_rad,pixel,ex,ey)
                         : AstRtcTanGrid::source_offset(pixel,ex,ey);
        if(bracket)
            wcs=citlali::cli::detail::configured_bracket_grid(cfg["map"]["target_grid"],wcs);
        mapmaking::ForwardMapGrid grid{wcs.rows,wcs.columns,"CAL-health-independent-grid:"+config_sha+":"+weighted_arrays[array]};
        std::optional<FruitOffsetModel> model;if(cycle)model.emplace(point_read_model(request["models"][weighted_arrays[array]],ledger,array,3600*wcs.cdelt2_deg,networks.front().saved.observation_identity,health_sha,cycle,weighting,wcs,science));
        std::vector<double> values;std::vector<mapmaking::ForwardMapMember> members;std::size_t contributors=0;
        YAML::Node plan;plan["schema"]=(science?"citlali-weighted-science-map-plan-v1":"citlali-weighted-point-map-plan-v1");plan["request_sha256"]=request_sha;plan["cycle_index"]=cycle;
        plan["frozen_health_identity"]="sha256:"+health_sha;plan["array"]=weighted_arrays[array];plan["observation"]=networks.front().saved.observation_identity;
        if(!trial.empty() && array==2)plan["point_a2000_trial"]=trial;
        if(comparison)plan["weighting_control"]=control;
        plan["target_grid_policy"]="all science-supported original CAL coordinates, frozen before optical and noise exclusions";
        if(bracket)plan["target_grid_policy"]="explicit common centered SCIENCE grid; admitted samples must fit";
        std::optional<FruitOffsetModel> injected;
        std::vector<FruitOffsetModel> reference_models;
        std::vector<std::vector<double>> reference_values;
        if(request["recovery"]) {
            injected.emplace(point_recovery_raster(recovery["arrays"][weighted_arrays[array]],ledger,weighted_arrays[array]));
            plan["diagnostic_recovery"]["identity"]="sha256:"+recovery_sha;
            plan["diagnostic_recovery"]["case"]=recovery_role;
            plan["diagnostic_recovery"]["seed_applied"]=recovery_role=="SEED" && cycle==1;
            if(recovery_role=="REF") {
                for(const auto &ref:recovery["weighted_references"][weighted_arrays[array]])
                    reference_models.push_back(point_recovery_raster(ref,ledger,weighted_arrays[array]));
                reference_values.resize(reference_models.size());
            }
        }
        if(model)plan["source_model"]=model->identity();else plan["source_model"]="M0:zero-operand";
        plan["WCS"]=citlali::cli::detail::configured_frame_record(wcs,science);
        auto frame=plan["WCS"];
        struct SegmentOutput {
            std::vector<double> values;
            std::vector<mapmaking::ForwardMapMember> members;
            std::vector<std::vector<double>> reference_values;
            std::vector<bool> contributed;
            YAML::Node evidence;
        };
        std::vector<std::pair<std::size_t,std::size_t>> jobs;
        std::vector<std::vector<bool>> contributed_by_network(networks.size());
        for(std::size_t ni=0;ni<networks.size();++ni)if(networks[ni].saved.array==array) {
            if (window_support)
                require(rank>0 && static_cast<std::size_t>(rank)<=networks[ni].saved.detectors.size(),
                        "PTC configured rank outside network detector count");
            contributed_by_network[ni].resize(networks[ni].saved.detectors.size(),false);
            for(std::size_t si=0;si<networks[ni].segments.size();++si)jobs.emplace_back(ni,si);
        }
        const bool local_support=window_support && !science;
        const bool point_overlap=local_support && !comparison && !injected && map_network<0;
        const bool short_rank=point_overlap && a1400_policy.short_rank && array==1;
        if (array==1 && !policy_name.empty()) plan["point_a1400_policy"]=policy_name;
        const bool partial=citlali::cli::detail::PointPartialWindowScope{
            window_support,science,weighted_arrays[array],comparison,injected.has_value(),map_network
        }.enabled();
        std::vector<citlali::cli::detail::PointSegmentRange> ranges;
        if (partial) {
            ranges.reserve(jobs.size());
            plan["partial_window_policy"]=citlali::cli::detail::point_partial_window_policy;
        }
        std::map<std::int64_t,std::set<std::int64_t>> boundaries;
        if (local_support) for (const auto &n:networks) if (n.saved.array==array) {
            for (const auto &[scan,span]:n.scan_windows)
                boundaries[scan].insert({span.first,span.second});
            for (const auto &seg:n.segments)
                boundaries[seg.scan].insert({seg.common.first,seg.common.second});
        }
        // This optional observer records coverage after projection. Its archive
        // center is never supplied to health, cleaning, feedback or fitting.
        YAML::Node audit;
        if (local_support) if (const char *file=std::getenv("POINT_WINDOW_AUDIT")) {
            const auto input=YAML::LoadFile(file);
            require(input["observation"].as<std::string>()==networks.front().saved.observation_identity,
                    "Window audit observation differs");
            if (input["array"].as<std::string>()==weighted_arrays[array]) audit=input;
        }
        if (short_rank && cfg["point_window_probe"]) {
            audit=YAML::Clone(cfg["point_window_probe"]);
            require(audit["observation"].as<std::string>()==networks.front().saved.observation_identity &&
                    audit["array"].as<std::string>()=="a1400","POINT window probe scope differs");
            audit["directory"]=output.parent_path().string();
        }
        const bool observe=audit.IsMap();
        const auto aperture=observe ? audit["center_arcsec"].as<std::vector<double>>() : std::vector<double>{};
        const auto focus=observe ? audit["window"].as<std::vector<std::int64_t>>() : std::vector<std::int64_t>{};
        if (observe) require(aperture.size()==2 && focus.size()==3,"Window audit scope differs");
        const auto segment_report=citlali::utils::ordered_parallel_batches(jobs.size(),execution,
            [&](std::size_t job) {
                const auto [network_index,segment_index]=jobs[job];
                const auto &n=networks[network_index];const auto &s=n.saved;
                const auto &segment=n.segments[segment_index];
                const auto &signal=optical[network_index];
                const auto &decisions=health->for_network(signal);
                SegmentOutput output;output.contributed.resize(s.detectors.size(),false);
                output.reference_values.resize(reference_models.size());
                auto &values=output.values;auto &members=output.members;
                auto &reference_values=output.reference_values;auto &contributed=output.contributed;
                const auto rows=segment.slots.size(),cols=s.detectors.size();PtcMatrix original(rows,cols),operand=PtcMatrix::Zero(rows,cols);
                PtcMask eligible(rows,cols),source_free(rows,cols),model_supported=PtcMask::Ones(rows,cols);
                PtcMatrix added;PtcMask injection_supported;
                YAML::Node segment_support;
                if (window_support) {
                    segment_support["policy"]=std::string(point_window_support_policy);
                    segment_support["native_first"]=segment.native.first;
                    segment_support["native_past_last"]=segment.native.second;
                    segment_support["common_first"]=segment.common.first;
                    segment_support["common_past_last"]=segment.common.second;
                    segment_support["scheduled_slots"]=rows;
                    segment_support["entered_channels"]=YAML::Node(YAML::NodeType::Sequence);
                    segment_support["excluded"]=YAML::Node(YAML::NodeType::Sequence);
                    for (std::size_t d=0; d<cols; ++d) {
                        if (!n.support_entrant(d,decisions[d])) continue;
                        segment_support["entered_channels"].push_back(s.channels[d]);
                        if (!rows) {
                            YAML::Node loss;loss["channel"]=s.channels[d];loss["detector_id"]=s.detectors[d];
                            loss["reason"]="no-scheduled-slots";loss["eligible_samples"]=0;
                            segment_support["excluded"].push_back(loss);
                        }
                    }
                    if (!rows) {
                        output.evidence["network"]=s.network;output.evidence["scan"]=segment.scan;
                        output.evidence["window_support"]=segment_support;return output;
                    }
                }
                const bool watch=observe && segment.scan==focus[0] &&
                    segment.common.first<focus[2] && segment.common.second>focus[1];
                std::vector<int> bins(rows,-1);
                std::vector<std::int64_t> edges;
                std::vector<std::uint64_t> mapped;
                if (local_support) {
                    const auto &all=std::as_const(boundaries).at(segment.scan);
                    edges.assign(all.lower_bound(segment.common.first),all.upper_bound(segment.common.second));
                    mapped.resize(edges.size()-1);
                    for (std::size_t t=0;t<rows;++t) {
                        const auto row=n.native_first+n.native_stride*segment.slots[t];
                        const auto lo=segment.common.first+row-segment.native.first;
                        const auto i=std::upper_bound(edges.begin(),edges.end(),lo)-edges.begin()-1;
                        if (i>=0 && std::size_t(i)<mapped.size() && citlali::cli::detail::point_row_inside(
                                row,segment.native,segment.common,{edges[i],edges[i+1]})) bins[t]=int(i);
                    }
                }
                std::uint64_t scheduled_core=0,eligible_core=0,mapped_core=0,unknown_xy=0,ambiguous_core=0;
                double core_weight=0;
                auto core=[&](std::size_t t,std::size_t d) {
                    const auto slot=segment.slots[t];
                    const auto dx=3600*n.coordinates(slot,2*d)-aperture[0];
                    const auto dy=3600*n.coordinates(slot,2*d+1)-aperture[1];
                    return dx*dx+dy*dy<=weighted_beams[array]*weighted_beams[array];
                };
                auto inside=[&](std::size_t t) {
                    return citlali::cli::detail::point_row_inside(n.native_first+n.native_stride*segment.slots[t],
                        segment.native,segment.common,{focus[1],focus[2]});
                };
                if(injected) {added=PtcMatrix::Zero(rows,cols);injection_supported=PtcMask::Ones(rows,cols);}
                std::size_t source_free_injected=0;double source_free_power=0.;
                for(std::size_t t=0;t<rows;++t)for(std::size_t d=0;d<cols;++d) {
                    const auto slot=segment.slots[t];original(t,d)=signal.values(slot,d);eligible(t,d)=signal.eligible(slot,d) && decisions[d].retained() && (!window_support || n.rtc_retained[d]);source_free(t,d)=signal.source_free(slot,d);
                    if(watch && n.support_entrant(d,decisions[d])) {
                        if (inside(t)) {
                            if (!std::isfinite(n.coordinates(slot,2*d)) || !std::isfinite(n.coordinates(slot,2*d+1))) ++unknown_xy;
                            else if(core(t,d)) {++scheduled_core; if(eligible(t,d)) ++eligible_core;}
                        } else if(core(t,d)) {
                            const auto row=n.native_first+n.native_stride*slot;
                            const auto first=segment.common.first+row-segment.native.first;
                            const auto last=segment.common.second-(segment.native.second-row);
                            if(first<focus[2] && last>=focus[1]) ++ambiguous_core;
                        }
                    }
                    if(injected && eligible(t,d)) {
                        const auto q=injected->at(3600*n.coordinates(slot,2*d),3600*n.coordinates(slot,2*d+1));
                        injection_supported(t,d)=q.support!=FruitModelSupport::unavailable;
                        require(injection_supported(t,d),"recovery projection unavailable on eligible original sample");
                        added(t,d)=q.value;
                        if(source_free(t,d) && q.value!=0.) {++source_free_injected;source_free_power+=q.value*q.value;}
                    }
                    if(model && eligible(t,d)) {const auto p=model->at(3600*n.coordinates(slot,2*d),3600*n.coordinates(slot,2*d+1));operand(t,d)=p.value;model_supported(t,d)=p.support!=FruitModelSupport::unavailable;}
                }
                if(injected) {
                    citlali::cli::detail::apply_point_recovery(recovery_role,cycle,
                        original,operand,eligible,added,injection_supported);
                }
                const auto identity="sha256:"+request_sha+":network="+std::to_string(s.network)+":segment="+std::to_string(segment_index);
                const auto residual=FruitResidual::subtract(identity+":CAL-minus-model",original,eligible,std::move(operand),std::move(model_supported));
                PtcSolverRequest solver;solver.rank=rank;
                // Ordinary POINT windows can need more than 100 ALS updates.
                // Keep the shared solver defaults for SCIENCE and controls.
                if (point_overlap) solver.iteration_limit=200;
                auto result=inverse_noise_fruit(residual,source_free,solver,identity,weighting,
                    window_support ? PointWindowSupport::per_band_33_percent_v1 : PointWindowSupport::historical,
                    point_overlap ? std::span<const int>(s.channels) : std::span<const int>{});
                const auto &noise=result.noise;
                PtcMapPublicationIdentity id{identity,identity+":apply","sha256:"+s.cal_sha,s.rtc_identity,n.processing_identity,s.observation_identity,
                    "scan="+std::to_string(segment.scan)+":"+identity,identity+":retained",s.network,array,solver.rank,s.detectors,segment.slots};
                const auto q=PtcMapPublication::bind_verified_segment(std::move(id),std::move(result.total),noise.cleaned.causes,noise.fit.converged);
                std::vector<PtcEmpiricalDetectorRecord> records;YAML::Node evidence;evidence["identity"]=identity;evidence["network"]=s.network;evidence["scan"]=segment.scan;
                if(injected) {
                    evidence["recovery_source_free_nonzero"]=source_free_injected;
                    point_number(evidence,"recovery_source_free_squared_signal",source_free_power);
                    citlali::utils::Sha256 parent_hash;
                    parent_hash.update(reinterpret_cast<const std::uint8_t *>(original.data()),std::size_t(original.size())*sizeof(double));
                    evidence["recovery_parent_sha256"]=parent_hash.finish();
                }
                evidence["rank"]=solver.rank;evidence["converged"]=noise.fit.converged;evidence["stopping_reason"]=noise.fit.stopping_reason;evidence["retained_samples"]=q->retained();
                if (point_overlap) {
                    evidence["iteration_limit"]=solver.iteration_limit;
                    evidence["iterations"]=noise.fit.iterations;
                }
                std::size_t unavailable=0;double lowest=INFINITY,highest=0;
                for(std::size_t d=0;d<cols;++d) {
                    records.push_back({s.detectors[d],noise.detectors[d]});const auto &nd=noise.detectors[d];
                    if (window_support && n.support_entrant(d,decisions[d])) {
                        if (!nd.window_exclusion.empty()) {
                            auto loss=point_noise_record(nd);loss["reason"]=n.cal_shortage[d] ?
                                "no-cal-science-samples-after-readout-exclusions" : nd.window_exclusion;
                            if (nd.window_exclusion=="insufficient-pairwise-initialization-overlap") {
                                const auto found=std::find_if(result.overlap_losses.begin(),result.overlap_losses.end(),
                                    [d](const auto &entry){return entry.column==d;});
                                require(found!=result.overlap_losses.end(),"POINT overlap evidence missing");
                                loss["conflicting_peers"]=found->peers;
                                loss["zero_overlap_peers"]=found->zero_overlap;
                            } else loss["application_opportunities"]=nd.application_opportunities;
                            if (partial && watch && cycle==0 && nd.eligible_count==0) {
                                std::map<unsigned,std::size_t> causes;
                                for (const auto slot:segment.slots) ++causes[s.cal_causes.at(d).at(slot)];
                                for (const auto &[mask,count]:causes)
                                    loss["cal_mask_counts"][std::to_string(mask)]=count;
                            }
                            loss["channel"]=s.channels[d];loss["detector_id"]=s.detectors[d];
                            segment_support["excluded"].push_back(loss);
                        } else if (!nd.map_coefficient || (noise.cleaned.causes.col(d)==8).any()) {
                            auto failure=point_noise_record(nd);failure["channel"]=s.channels[d];
                            failure["fit_stopping_reason"]=noise.fit.stopping_reason;
                            segment_support["unclassified_failures"].push_back(failure);
                        }
                    }
                    if(nd.map_coefficient){lowest=std::min(lowest,*nd.map_coefficient);highest=std::max(highest,*nd.map_coefficient);}
                    if(decisions[d].retained() && !nd.map_coefficient)++unavailable;
                    if(verbose || (decisions[d].retained() && !nd.map_coefficient)) {
                        auto e=point_noise_record(nd);e["detector_id"]=s.detectors[d];e["channel"]=s.channels[d];evidence["detector_details"].push_back(e);
                    }
                }
                if (window_support) evidence["window_support"]=segment_support;
                evidence["health_retained_without_map_weight"]=unavailable;point_number(evidence,"map_weight_min",lowest);point_number(evidence,"map_weight_max",highest>0?highest:NAN);
                PtcMask mapped_support;
                if(comparison || injected) {
                    mapped_support=PtcMask::Zero(rows,cols);
                    evidence["input_support_sha256"]=point_support_digest(eligible);
                    evidence["source_free_sha256"]=point_support_digest(source_free);
                    evidence["residual_support_sha256"]=point_support_digest(residual->eligible());
                    evidence["cleaned_support_sha256"]=point_support_digest((noise.cleaned.causes==0).cast<std::uint8_t>());
                    citlali::utils::Sha256 domain;
                    for(const auto &detector:s.detectors)domain.update(std::to_string(detector.size())+":"+detector);
                    domain.update(":slots:");for(const auto slot:segment.slots)domain.update(std::to_string(slot)+",");
                    evidence["ordered_domain_sha256"]=domain.finish();
                }
                auto record_coverage=[&]() {
                    const bool rank_stop=short_rank && noise.fit.stopping_reason=="requested-basis-rank-unavailable";
                    if (rank_stop)
                        evidence["centered_support"]=citlali::cli::detail::point_centered_support(
                            noise.prepared.eligible,noise.fit_columns,s.channels);
                    if (rank_stop || !result.overlap_losses.empty()) {
                        evidence["weighted_channels"]=std::count_if(noise.detectors.begin(),noise.detectors.end(),
                            [](const auto &d){return d.map_coefficient.has_value();});
                        evidence["mapped_channels"]=std::count(contributed.begin(),contributed.end(),true);
                    }
                    for(std::size_t i=0;i<mapped.size();++i) if(mapped[i]) {
                        YAML::Node bin;bin.push_back(edges[i]);bin.push_back(edges[i+1]);bin.push_back(mapped[i]);
                        evidence["mapped_windows"].push_back(bin);
                    }
                    if(watch) {
                        auto row=evidence["source_coverage"];
                        row["network"]=s.network;row["native_first"]=segment.native.first;row["native_past_last"]=segment.native.second;
                        row["scheduled_core"]=scheduled_core;row["eligible_core"]=eligible_core;row["mapped_core"]=mapped_core;
                        row["map_weight"]=core_weight;row["unknown_coordinates"]=unknown_xy;row["ambiguous_core"]=ambiguous_core;
                    }
                };
                if(!q->retained() || (array==2 && map_network>=0 && s.network!=map_network)) {
                    if(comparison || injected)evidence["mapped_support_sha256"]=point_support_digest(mapped_support);
                    record_coverage();output.evidence=std::move(evidence);return output;
                }
                const auto g=PtcEmpiricalCoefficients::publish(q,identity+":coefficients",identity+":noise",std::move(records),q->identity().support_reference,weighting);
                const auto admission=ValEmpiricalMapAdmission::bind(q,g,{q->identity().publication,q->identity().cal_parent,q->identity().rtc_grid,q->identity().detectors,q->identity().slots});
                for(std::size_t t=0;t<rows;++t)for(std::size_t d=0;d<cols;++d) {
                    const auto p=citlali::cli::detail::append_weighted_native_map_member(*q,*g,admission,t,d,
                        s.cal_causes,n.coordinates,wcs,grid,bracket,values,members);
                    if(p) {
                        const auto slot=segment.slots[t];
                        if(local_support && bins[t]>=0) ++mapped[bins[t]];
                        if(watch && inside(t)) {
                            if(core(t,d)) {++mapped_core; core_weight+=members.back().coefficient;}
                            // Rescore only this short diagnostic window at the fitted
                            // position after publication. Never feed it to the fit.
                            const double x=3600*n.coordinates(slot,2*d), y=3600*n.coordinates(slot,2*d+1);
                            if(short_rank && std::hypot(x,y)<=50.) {
                                YAML::Node sample;
                                sample.push_back(n.native_first+n.native_stride*slot);
                                sample.push_back(signal.times_unix_sec.at(slot));
                                sample.push_back(s.channels[d]);
                                sample.push_back(x); sample.push_back(y);
                                sample.push_back(members.back().coefficient);
                                evidence["source_coverage"]["mapped_within_50_arcsec"].push_back(sample);
                            }
                        }
                        if(comparison || injected)mapped_support(t,d)=1;
                        for(std::size_t k=0;k<reference_models.size();++k) {
                            const auto projected=reference_models[k].at(3600*n.coordinates(slot,2*d),3600*n.coordinates(slot,2*d+1));
                            // Independent full-grid cell-center evaluation checks the
                            // AST-to-source raster association, including half ties.
                            const double ax=(double(*p%grid.columns)+1-wcs.crpix1)*3600*wcs.cdelt1_deg;
                            const double ay=(double(*p/grid.columns)+1-wcs.crpix2)*3600*wcs.cdelt2_deg;
                            const auto expected=reference_models[k].at(ax,ay);
                            require(projected.support!=FruitModelSupport::unavailable && expected.support!=FruitModelSupport::unavailable &&
                                projected.value==expected.value,"recovery projection does not match MAP cell");
                            reference_values[k].push_back(projected.value);
                        }
                        contributed[d]=true;}
                }
                if(comparison || injected)evidence["mapped_support_sha256"]=point_support_digest(mapped_support);

                record_coverage();output.evidence=std::move(evidence);return output;
            },
            [&](std::size_t job,SegmentOutput output) {
                const auto network_index=jobs[job].first;
                const auto offset=values.size();
                for(auto member:output.members){member.input_row+=offset;members.push_back(member);}
                values.insert(values.end(),output.values.begin(),output.values.end());
                for(std::size_t k=0;k<reference_values.size();++k)
                    reference_values[k].insert(reference_values[k].end(),output.reference_values[k].begin(),output.reference_values[k].end());
                if (partial) {
                    require(ranges.size()==job,"POINT segment order differs");
                    ranges.push_back({offset,values.size(),std::move(output.contributed)});
                }
                else for(std::size_t d=0;d<output.contributed.size();++d)
                    contributed_by_network[network_index][d]=contributed_by_network[network_index][d] || output.contributed[d];
                plan["segments"].push_back(output.evidence);
            });
        record_phase("prepare_clean_and_project_"+weighted_arrays[array],array_clock,segment_report);
        if (window_support) {
            std::vector<citlali::cli::detail::PointBandSupportNetwork> rosters;
            for (std::size_t i=0; i<networks.size(); ++i) {
                const auto &n=networks[i];
                if (n.saved.array!=array) continue;
                const auto &decisions=health->for_network(optical[i]);
                std::vector<int> entered;
                for (std::size_t d=0; d<n.saved.channels.size(); ++d)
                    if (n.support_entrant(d,decisions[d])) entered.push_back(n.saved.channels[d]);
                rosters.push_back({n.saved.network,std::move(entered),n.rtc_losses,n.rtc_support_sha,
                                   n.scan_windows,n.grid_epoch,n.grid_tolerance});
            }
            auto report=citlali::cli::detail::point_band_support(rosters,plan["segments"]);
            if (point_overlap) report["overlap_policy"]=std::string(point_overlap_policy);
            if(local_support) citlali::cli::detail::apply_point_local_disposition(report,point_overlap,short_rank);
            if(short_rank) report["rank_shortage_trial"]="identical-centered-support-v1";
            if (partial) {
                require(ranges.size()==jobs.size(),"POINT segment count differs");
                report["partial_window_policy"]=citlali::cli::detail::point_partial_window_policy;
                const auto omit=citlali::cli::detail::plan_point_partial_windows(report,true);
                for (const auto i:omit)
                    require(ranges.at(i).end-ranges.at(i).first==report["segments"][i]["omitted_members"].as<std::size_t>(),
                            "POINT omitted segment projection differs");
                citlali::cli::detail::omit_point_segments(ranges,omit,values,members);
                for(std::size_t i=0;i<ranges.size();++i) if(!omit.contains(i)) {
                    auto &used=contributed_by_network[jobs[i].first];
                    for(std::size_t d=0;d<used.size();++d) used[d]=used[d] || ranges[i].contributed.at(d);
                }
                report["projected_members_after_exclusion"]=members.size();
            }
            report["schema"]="point-science-band-window-support/v1";
            report["policy"]=std::string(point_window_support_policy);
            for (const auto *name:{"observation","array","cycle_index","request_sha256"}) report[name]=plan[name];
            const auto path=output.parent_path()/("window-support-"+weighted_arrays[array]+".yaml");
            std::string sha;write_yaml(path,report,&sha);plan["window_support_sha256"]=sha;
            if(observe) {
                YAML::Node receipt;receipt["target"]=audit;receipt["radius_arcsec"]=weighted_beams[array];
                receipt["cycle_index"]=cycle;receipt["support_sha256"]=sha;
                receipt["status"]=report["status"];receipt["historical_status"]=report["historical_status"];
                for(const auto &w:report["windows"])
                    if(w["historical_status"] || w["status"].as<std::string>()!="pass" ||
                       (w["scan"].as<int>()==focus[0] && w["common_first"].as<int>()==focus[1]))
                        receipt["windows"].push_back(w);
                for(const auto &s:plan["segments"]) if(s["source_coverage"]) receipt["networks"].push_back(s["source_coverage"]);
                write_yaml(fs::path(audit["directory"].as<std::string>())/("coverage-M"+std::to_string(cycle)+".yaml"),receipt);
            }
            require(report["status"].as<std::string>()=="pass","PTC window support stop: "+
                    report["status"].as<std::string>()+"; "+path.string());
        }
        for(std::size_t ni=0;ni<networks.size();++ni)if(networks[ni].saved.array==array)
            for(std::size_t d=0;d<contributed_by_network[ni].size();++d)if(contributed_by_network[ni][d]) {
                ++contributors;plan["contributing_channels"][std::to_string(networks[ni].saved.network)].push_back(networks[ni].saved.channels[d]);
            }
        citlali::cli::detail::PointPhaseClock map_clock;
        const std::string domain="sha256:"+request_sha+":"+weighted_arrays[array]+":ordered-physical-PTC-support";
        const auto op=mapmaking::ForwardMapOperator::resolve(grid,domain,values.size(),std::move(members),{cut,{}});
        require(!op.output_rows().empty(),"POINT required array has no supported weighted map: "+weighted_arrays[array]);const auto result=op.apply(domain,values);
        for(std::size_t k=0;k<reference_models.size();++k) {
            const auto mapped=op.apply(domain,reference_values[k]);double error=0.;
            for(std::size_t j=0;j<op.output_rows().size();++j) {
                const auto p=op.output_rows()[j];
                const double ax=(double(p%grid.columns)+1-wcs.crpix1)*3600*wcs.cdelt1_deg;
                const double ay=(double(p/grid.columns)+1-wcs.crpix2)*3600*wcs.cdelt2_deg;
                const auto expected=reference_models[k].at(ax,ay).value;
                error=std::max(error,std::abs(mapped.signal[j]-expected));
                require(op.normalization()[p]>0 && std::abs(mapped.signal[j]-expected)<=1e-10*std::max(1.,std::abs(expected)),
                    "weighted injection MAP identity failed");
            }
            auto verified=YAML::Node();verified["raster"]=reference_models[k].identity();
            verified["actual_ref_members"]=op.members().size();verified["supported_pixels"]=op.output_rows().size();
            verified["max_absolute_error"]=error;verified["numerical_rtol_floor_one"]=1e-10;
            plan["diagnostic_recovery"]["weighted_references"].push_back(verified);
        }
        if(omit_extinction)plan["point_extinction_omitted"]=true;
        write_yaml(directory/"plan.yaml",plan);map_fits(directory/"map.fits",wcs,op,result,weighted_arrays[array],weighted_beams[array],true,science,omit_extinction);
        YAML::Node bundle;bundle["schema"]="citlali-forward-map-bundle-v1";bundle["role"]="SCI-MAP:base_observation_map@1";bundle["outcome"]="success";
        bundle["array"]=weighted_arrays[array];bundle["observation"]=networks.front().saved.observation_identity;bundle["WCS"]=frame;
        bundle["nominal_beam_fwhm_arcsec"]=weighted_beams[array];bundle["signal_unit"]="mJy/beam";bundle["measured_beam_or_full_response_inferred"]=false;
        bundle["coefficient_family"]=std::string(PtcEmpiricalCoefficients::family_for(weighting));bundle["normalization_interpretation"]=std::string(PtcEmpiricalCoefficients::interpretation);
        bundle["cycle_index"]=cycle;bundle["frozen_health_identity"]="sha256:"+health_sha;bundle["contributing_detectors"]=contributors;bundle["contributing_samples"]=values.size();
        for(const auto *name:{"map.fits","plan.yaml"})bundle["files"][name]=citlali::utils::sha256_file(directory/name);
        bundle["product_identity"]=std::string(science?"weighted-SCIENCE:":"weighted-POINT:")+request_sha+":"+bundle["files"]["map.fits"].as<std::string>();
        write_yaml(directory/"bundle.yaml",bundle);diagnostics["arrays"][weighted_arrays[array]]=bundle;
        record_phase("map_and_publish_"+weighted_arrays[array],map_clock,{1,1,1});
    }
    write_yaml(staging/"cycle.yaml",diagnostics);verify_sources();publish_performance(staging);publication.publish();return 0;
}
} // namespace
