#include "../src/citlali/cli/point_weighted_bindings.h"
#include "../src/citlali/cli/point_band_support.h"
#include "../src/citlali/cli/point_local_window.h"
#include "../src/citlali/cli/point_a1400_policy.h"
#include "../src/citlali/cli/point_partial_window.h"
#include "../src/citlali/cli/point_observation_pass.h"
#include "../src/citlali/cli/point_cal_handoff.h"
#include "../src/citlali/cli/point_rtc_options.h"
#include <citlali/core/pipeline/rtc_point_reentry.h>
#include <citlali/core/pipeline/timestream_ptc_numerics.h>
#include "../src/citlali/cli/map_file_ledger.h"
#include <chrono>
#include <cstdlib>
#include <gtest/gtest.h>

TEST(PointRtcOptions, OrdinaryAndDiagnosticDefaults) {
    using citlali::cli::detail::point_rtc_options;
    const auto normal=point_rtc_options(true,false,nullptr,nullptr);
    EXPECT_TRUE(normal.reuse);
    EXPECT_EQ(normal.transient,"compact");
    EXPECT_FALSE(normal.trace);
    const auto verbose=point_rtc_options(true,true,nullptr,nullptr);
    EXPECT_FALSE(verbose.reuse);
    EXPECT_EQ(verbose.transient,"full");
    const auto other=point_rtc_options(false,false,"continue-v1","compact");
    EXPECT_FALSE(other.reuse);
    EXPECT_EQ(other.transient,"full");
    EXPECT_FALSE(other.trace);
}

TEST(PointRtcOptions, ExplicitControlsAndInvalidOptions) {
    using citlali::cli::detail::point_rtc_options;
    const auto old=point_rtc_options(true,false,"repeat-v1","full");
    EXPECT_FALSE(old.reuse);
    EXPECT_TRUE(old.trace);
    EXPECT_EQ(old.transient,"full");
    EXPECT_EQ(point_rtc_options(true,false,nullptr,"no-yaml").transient,"no-yaml");
    EXPECT_THROW(point_rtc_options(true,false,"bad",nullptr),std::invalid_argument);
    EXPECT_THROW(point_rtc_options(true,false,nullptr,"bad"),std::invalid_argument);
}

namespace {
namespace reentry = citlali::pipeline::point_reentry;
using ReentrySample = std::optional<reentry::Pair>;
ReentrySample quiet_pair(std::int64_t i) {
    const double z=(i%2)?1.0:-1.0;
    return reentry::Pair{z, 2*z};
}

TEST(PointReentry, GuardRetainedOnBothSides) {
    auto z=reentry::consider({0,1200},{400,430},1./128,quiet_pair);
    EXPECT_TRUE(z.left && z.right && !z.incompatible);
    EXPECT_EQ(z.mask.first,336);
    EXPECT_EQ(z.mask.past_last,494);
}
TEST(PointReentry, WaitsForSecondDisturbanceAndPairValidity) {
    auto z=reentry::consider({0,1500},{400,430},1./128,[](auto i)->ReentrySample{
        if(i==710)return {};
        auto p=quiet_pair(i);
        if(i<700 && i>450)(*p)[1]+=i-450;
        return p;
    });
    EXPECT_TRUE(z.left && z.right);
    EXPECT_GT(z.mask.past_last,710);
    EXPECT_LT(z.mask.past_last,750);
}
TEST(PointReentry, NoDataAcrossGapAndNoFlatOrDriftingConfirmation) {
    auto z=reentry::consider({300,1200},{400,430},1./128,[](auto i){
        EXPECT_GE(i,300);EXPECT_LT(i,1200);
        auto p=quiet_pair(i);(*p)[1]=0;
        return p;
    });
    EXPECT_EQ(z.mask.first,300);EXPECT_EQ(z.mask.past_last,1200);
    auto w=reentry::consider({0,1200},{400,430},1./128,[](auto i){
        auto p=quiet_pair(i);(*p)[0]+=i;
        return p;
    });
    EXPECT_FALSE(w.left || w.right);
}
TEST(PointReentry, DoesNotJoinIncompatibleLevels) {
    const auto z=reentry::consider({0,1200},{400,430},1./128,[](auto i){
        auto p=quiet_pair(i);if(i>=430)(*p)[1]+=100;
        return p;
    });
    EXPECT_TRUE(z.incompatible && !z.left && z.right);
    EXPECT_EQ(z.mask.first,0);EXPECT_EQ(z.mask.past_last,494);
}
TEST(PointReentry, OneSideOnlyAndInvalidRange) {
    const auto z=reentry::consider({200,1200},{201,230},1./128,quiet_pair);
    EXPECT_FALSE(z.left);EXPECT_TRUE(z.right);
    EXPECT_EQ(z.mask.first,200);EXPECT_EQ(z.mask.past_last,294);
    EXPECT_THROW(reentry::consider({200,1200},{199,230},1./128,quiet_pair),std::invalid_argument);
}

using namespace citlali::cli::detail;
const std::string a(64,'a'),b(64,'b'),c(64,'c'),d(64,'d');

TEST(PointCalHandoff, ReceiptBindsChannelValuesSlotsCausesAndNetwork) {
    PointCalNetwork network{"products/network7","inputs/network7.json",a,b,{{17,{0.5,-3.0},{0,2},{0,1,0}}}};
    YAML::Node record;
    record["available"]=2;
    record["files"]=network.channels[0].declarations();
    const std::string old_values("\0\0\0\0\0\0\xe0\x3f\0\0\0\0\0\0\x08\xc0",16);
    const std::string old_slots("\0\0\0\0\0\0\0\0\x02\0\0\0\0\0\0\0",16);
    const std::string old_causes("\0\0\1\0\0\0",6);
    EXPECT_EQ(record["files"]["channel-17-value.f64"].as<std::string>(),citlali::utils::sha256(old_values));
    EXPECT_EQ(record["files"]["channel-17-slot.i64"].as<std::string>(),citlali::utils::sha256(old_slots));
    EXPECT_EQ(record["files"]["channel-17-causes.u16"].as<std::string>(),citlali::utils::sha256(old_causes));
    network.require_binding("products/network7","inputs/network7.json",a,b,1);
    EXPECT_NO_THROW(network.admit(0,17,3,record));
    EXPECT_THROW(network.require_binding("products/network8","inputs/network7.json",a,b,1),std::runtime_error);
    EXPECT_THROW(network.require_binding("products/network7","inputs/replacement.json",a,b,1),std::runtime_error);
    EXPECT_THROW(network.require_binding("products/network7","inputs/network7.json",c,b,1),std::runtime_error);
    EXPECT_THROW(network.require_binding("products/network7","inputs/network7.json",a,c,1),std::runtime_error);
    EXPECT_THROW(network.admit(0,18,3,record),std::runtime_error);
    EXPECT_THROW(network.admit(0,17,4,record),std::runtime_error);
    for (const auto &suffix:{"-value.f64","-slot.i64","-causes.u16"}) {
        auto changed=YAML::Clone(record);
        changed["files"][std::string("channel-17")+suffix]=c;
        EXPECT_THROW(network.admit(0,17,3,changed),std::runtime_error);
    }
    network.channels[0].values[0]=2.0;
    EXPECT_THROW(network.admit(0,17,3,record),std::runtime_error);
}

TEST(PointCalHandoff, LiveBindingRejectsWrongNetworkInputOrGeneration) {
    PointCalNetwork network;
    network.root="network7";network.input_path="inputs/7.json";network.input_sha=a;
    EXPECT_THROW(network.require_live_generation(network.binding()),std::runtime_error);
    network.generation_sha=b;
    EXPECT_NO_THROW(network.require_live_generation(network.binding()));
    for(const auto *key:{"root","transport","handoff_sha256"}) {
        auto request=network.binding();request[key]="foreign";
        EXPECT_THROW(network.require_live_generation(request),std::runtime_error);
    }
    for(const auto *key:{"path","sha256"}) {
        auto request=network.binding();request["input"][key]="foreign";
        EXPECT_THROW(network.require_live_generation(request),std::runtime_error);
    }
}

TEST(PointCalHandoff, ZeroAvailableCalPreservesRtcAndAllCauseCounts) {
    PointCalNetwork network;
    network.input_sha=a;network.receipt_sha=b;network.generation_sha=c;
    network.learning=YAML::Load("{observation: 152389, network: 7}");
    network.cal=YAML::Load("{available: 0, scheduled: 3, input_RTC_attempt: 1001, input_VAL_generation: 1,"
        " output_VAL_generation: 2, selected_child_APT: apt, unit: mJy/nominal-beam, cause_bits: {rtc_unavailable: 1},"
        " detectors: [{joint_cause_counts: {1: 1, 9: 1}}, {joint_cause_counts: {1: 1}}]}");
    const auto terminal=YAML::Load("{state: complete-logical-RTC-terminal, scheduled_slots: 3}");
    const auto report=network.unavailable_report(terminal);
    EXPECT_EQ(report["available"].as<int>(),0);
    EXPECT_EQ(report["RTC_terminal"]["scheduled_slots"].as<int>(),3);
    EXPECT_EQ(report["joint_cause_counts"]["1"].as<int>(),2);
    EXPECT_EQ(report["joint_cause_counts"]["9"].as<int>(),1);
    EXPECT_EQ(report["CAL_sha256"].as<std::string>(),b);
    network.cal["scheduled"]=4;
    EXPECT_THROW(network.unavailable_report(terminal),std::logic_error);
    network.cal["scheduled"]=3;network.cal["available"]=1;
    EXPECT_THROW(network.unavailable_report(terminal),std::logic_error);
}

TEST(PointCalHandoff, EmptySupportedDomainStillBindsEveryScheduledCause) {
    PointCalNetwork network{"root","input",a,b,{{2,{},{},{1,2}}}};
    YAML::Node record;
    record["available"]=0;record["files"]=network.channels[0].declarations();
    EXPECT_EQ(record["files"]["channel-2-value.f64"].as<std::string>(),citlali::utils::sha256(""));
    EXPECT_NO_THROW(network.admit(0,2,2,record));
    record["files"]["extra"]=a;
    EXPECT_THROW(network.admit(0,2,2,record),std::runtime_error);
}

TEST(PointCalHandoff, FileVerificationCountsActualChannelAndOtherBytes) {
    const auto root=std::filesystem::temp_directory_path()/("point-hash-io-"+std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {std::filesystem::path dir;~Cleanup(){std::error_code ec;std::filesystem::remove_all(dir,ec);}} cleanup{root};
    ASSERT_TRUE(std::filesystem::create_directory(root));
    std::ofstream(root/"channel",std::ios::binary)<<"xyz";
    std::ofstream(root/"other",std::ios::binary)<<"ab";
    MapFileLedger ledger;
    ledger.bind_channel(root/"channel",citlali::utils::sha256("xyz"));
    ledger.bind(root/"other");ledger.verify();
    EXPECT_EQ(ledger.io.files,4u);EXPECT_EQ(ledger.io.bytes,10u);
    EXPECT_EQ(ledger.channel_io.files,2u);EXPECT_EQ(ledger.channel_io.bytes,6u);
    std::ofstream(root/"other",std::ios::binary)<<"XY";
    EXPECT_THROW(ledger.verify(),std::runtime_error);
}

TEST(PointObservationPass, BindsExactNextDescriptorRequestAndOutput) {
    namespace fs=std::filesystem;
    const auto root=fs::temp_directory_path()/("point-pass-"+std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {fs::path root; ~Cleanup(){std::error_code ec;fs::remove_all(root,ec);}} cleanup{root};
    fs::create_directories(root/"health");
    fs::create_directories(root/"weighted-00");
    const auto descriptor=root/"health/development.yaml";
    YAML::Node config;
    config["schema"]="citlali-development-v1";
    config["input"]["path"]=(root/"health-request.json").string();
    config["input"]["sha256"]=a;
    config["output"]=(root/"health/products").string();
    config["terminal"]="map";
    config["network_workers"]=3;
    auto save=[&](const fs::path &path){std::ofstream(path)<<YAML::Dump(config);return citlali::utils::sha256_file(path);};
    auto sha=save(descriptor);
    EXPECT_EQ(read_point_observation_pass(root,0,3,sha,a).request_sha,a);
    EXPECT_THROW(read_point_observation_pass(root,0,3,sha,b),std::invalid_argument);
    EXPECT_THROW(read_point_observation_pass(root,0,2,sha,a),std::invalid_argument);
    EXPECT_THROW(read_point_observation_pass(root,0,3,c,a),std::runtime_error);
    config["input"]["path"]=(root/"weighted-00-request.json").string();
    config["output"]=(root/"weighted-00/products").string();
    sha=save(root/"weighted-00/development.yaml");
    EXPECT_EQ(read_point_observation_pass(root,1,3,sha,a).output,root/"weighted-00/products");
    config["output"]=(root/"health/products").string();
    sha=save(root/"weighted-00/development.yaml");
    EXPECT_THROW(read_point_observation_pass(root,1,3,sha,a),std::invalid_argument);
}

struct FeedbackFixture {
    PointFeedbackBinding expected{a,b,c,"obs:152418_0_2","sha256:"+d,"a1100",1};
    YAML::Node feedback,bundle;
    FeedbackFixture() {
        feedback["schema"]="configured-point-base-feedback-v1";feedback["status"]="ready";
        feedback["model_sha256"]=a;feedback["input_bundle_sha256"]=b;feedback["map_sha256"]=c;
        feedback["observation"]=expected.observation;feedback["frozen_health_identity"]=expected.health_identity;
        feedback["array"]=expected.array;feedback["replacement"]=true;feedback["gain"]=1.;
        feedback["feedback_domain_radius_arcsec"]=40.;feedback["frame"]="delta-source-AltAz";
        feedback["coordinate_units"]="arcsec";feedback["signal_units"]="mJy/nominal beam";
        bundle["schema"]="citlali-forward-map-bundle-v1";bundle["outcome"]="success";
        bundle["signal_unit"]="mJy/beam";bundle["observation"]=expected.observation;
        bundle["frozen_health_identity"]=expected.health_identity;bundle["array"]=expected.array;
        bundle["cycle_index"]=expected.previous_cycle;bundle["files"]["map.fits"]=c;
    }
    void validate() const {validate_point_feedback_provenance(feedback,bundle,expected);}
};

TEST(PointWeightedBindings, ScienceFeedbackBindsCelestialOriginAndMode) {
    FeedbackFixture x;
    x.expected.celestial=true;x.expected.center_ra_deg=180.;x.expected.center_dec_deg=30.;
    x.feedback["schema"]="configured-science-compact-feedback-v1";
    x.feedback["frame"]="J2000-radec-gnomonic-tangent";
    x.feedback["expected_origin_sky"]["ra_deg"]=180.;
    x.feedback["expected_origin_sky"]["dec_deg"]=30.;
    x.bundle["WCS"]=YAML::Load("{ASTFRAME: J2000-radec-gnomonic-tangent, RADESYS: FK5, EQUINOX: 2000, CRVAL1: 180, CRVAL2: 30}");
    EXPECT_NO_THROW(x.validate());
    x.expected.celestial=false;EXPECT_THROW(x.validate(),std::invalid_argument);
    x.expected.celestial=true;
    x.feedback["expected_origin_sky"]["ra_deg"]=181.;EXPECT_THROW(x.validate(),std::invalid_argument);
    x.feedback["expected_origin_sky"]["ra_deg"]=180.;
    for(const auto *key:{"CRVAL1","CRVAL2","EQUINOX"}) {
        const auto original=x.bundle["WCS"][key].as<double>();
        x.bundle["WCS"][key]=original+1.;
        EXPECT_THROW(x.validate(),std::invalid_argument);
        x.bundle["WCS"][key]=original;
    }
    x.bundle["cycle_index"]=0;EXPECT_THROW(x.validate(),std::invalid_argument);
}

TEST(PointWeightedBindings, FeedbackRequiresExactObservationAndFrozenHealth) {
    FeedbackFixture valid;EXPECT_NO_THROW(valid.validate());
    for (const auto *key:{"observation","frozen_health_identity","array"}) {
        FeedbackFixture x;x.feedback[key]="foreign";EXPECT_THROW(x.validate(),std::invalid_argument);
        FeedbackFixture y;y.bundle[key]="foreign";EXPECT_THROW(y.validate(),std::invalid_argument);
    }
    FeedbackFixture both;both.feedback["observation"]="obs:152389_0_2";both.bundle["observation"]="obs:152389_0_2";
    EXPECT_THROW(both.validate(),std::invalid_argument);
}

TEST(PointWeightedBindings, FeedbackAuthenticatesPayloadBundleMapAndPrecedingCycle) {
    for (const auto *key:{"model_sha256","input_bundle_sha256","map_sha256"}) {
        FeedbackFixture x;x.feedback[key]=d;EXPECT_THROW(x.validate(),std::invalid_argument);
    }
    FeedbackFixture file;file.bundle["files"]["map.fits"]=d;EXPECT_THROW(file.validate(),std::invalid_argument);
    for (int cycle:{-1,0,2}) {FeedbackFixture x;x.bundle["cycle_index"]=cycle;EXPECT_THROW(x.validate(),std::invalid_argument);}
    FeedbackFixture digest;digest.expected.map_sha256="not-a-digest";EXPECT_THROW(digest.validate(),std::invalid_argument);
}

TEST(PointWeightedBindings, FeedbackRejectsStoppedIncompatibleOrMalformedPublication) {
    for (const auto *key:{"schema","status","frame","coordinate_units","signal_units"}) {
        FeedbackFixture x;x.feedback[key]="different";EXPECT_THROW(x.validate(),std::invalid_argument);
    }
    FeedbackFixture replacement;replacement.feedback["replacement"]=false;EXPECT_THROW(replacement.validate(),std::invalid_argument);
    FeedbackFixture gain;gain.feedback["gain"]=2.;EXPECT_THROW(gain.validate(),std::invalid_argument);
    FeedbackFixture radius;radius.feedback["feedback_domain_radius_arcsec"]=30.;EXPECT_THROW(radius.validate(),std::invalid_argument);
    FeedbackFixture absent;absent.feedback.remove("model_sha256");EXPECT_THROW(absent.validate(),std::invalid_argument);
    FeedbackFixture malformed;malformed.bundle["cycle_index"]="not-a-number";EXPECT_THROW(malformed.validate(),std::invalid_argument);
}

struct ProcessingFixture {
    YAML::Node producer,input,processing;
    ProcessingFixture() {
        producer["processing_scans_sha256"]=a;
        input["decision_apply"]["processing_request"]["sha256"]=b;
        input["decision_apply"]["timing_inputs"]=YAML::Load("[{network: 0, sha256: native-clock}]");
        processing["generation"]="native-processing-request:sha256:"+b;
        processing["generation_kind"]="fresh-realization-from-explicit-request";
        processing["timing_inputs"]=YAML::Clone(input["decision_apply"]["timing_inputs"]);
        processing["scans"]=YAML::Load("[{scan: 0, science_native: [[1, 10], [10, 15]]}, {scan: 1, science_native: [[20, 30]]}]");
    }
    std::vector<PointScienceInterval> validate() const {
        return validate_point_processing_binding(producer,input,processing,a,a,40);
    }
};

TEST(PointWeightedBindings, ProcessingBindsProducerDigestGenerationAndTiming) {
    ProcessingFixture valid;const auto intervals=valid.validate();ASSERT_EQ(intervals.size(),3);
    EXPECT_EQ(intervals[0].scan,0);EXPECT_EQ(intervals[0].first,1);EXPECT_EQ(intervals[2].past_last,30);
    EXPECT_THROW(validate_point_processing_binding(valid.producer,valid.input,valid.processing,a,b,40),std::invalid_argument);
    ProcessingFixture producer;producer.producer["processing_scans_sha256"]=c;EXPECT_THROW(producer.validate(),std::invalid_argument);
    ProcessingFixture generation;generation.processing["generation"]="native-processing-request:sha256:"+c;EXPECT_THROW(generation.validate(),std::invalid_argument);
    ProcessingFixture timing;timing.processing["timing_inputs"][0]["network"]=1;EXPECT_THROW(timing.validate(),std::invalid_argument);
    ProcessingFixture ambiguous;ambiguous.input["decision_apply"]["processing_provenance"]["sha256"]=c;EXPECT_THROW(ambiguous.validate(),std::invalid_argument);
}

TEST(PointWeightedBindings, ProcessingAllowsAuthenticatedExistingGenerationAndUnmappedScans) {
    ProcessingFixture x;x.input["decision_apply"].remove("processing_request");
    x.input["decision_apply"]["processing_provenance"]["sha256"]=b;
    x.processing["generation"]="sha256:"+b;x.processing["generation_kind"]="verified-existing-processing-generation";
    YAML::Node empty;empty["scan"]=2;x.processing["scans"].push_back(empty);
    EXPECT_EQ(x.validate().size(),3);
    x.processing["scans"]=YAML::Load("[{scan: 0, science_slots: [0,12], support_window_slots: []}]");
    EXPECT_THROW(x.validate(),std::invalid_argument);
    EXPECT_TRUE(validate_point_processing_binding(x.producer,x.input,x.processing,a,a,40,true).empty());
    x.processing["scans"]=YAML::Load("[]");
    EXPECT_THROW(validate_point_processing_binding(x.producer,x.input,x.processing,a,a,40,true),std::invalid_argument);
}

TEST(PointWeightedBindings, ProcessingRejectsDuplicateOverlappingOrReorderedNativeIntervals) {
    for (const auto *scans:{
        "[{scan: 0, science_native: [[1, 10]]}, {scan: 0, science_native: [[20, 30]]}]",
        "[{scan: 1, science_native: [[1, 10]]}, {scan: 0, science_native: [[20, 30]]}]",
        "[{scan: 0, science_native: [[1, 10], [9, 15]]}]",
        "[{scan: 0, science_native: [[1, 20]]}, {scan: 1, science_native: [[19, 30]]}]",
        "[{scan: 0, science_native: [[20, 30], [1, 10]]}]",
        "[{scan: 0, science_native: [[20, 30]]}, {scan: 1, science_native: [[1, 10]]}]"}) {
        ProcessingFixture x;x.processing["scans"]=YAML::Load(scans);EXPECT_THROW(x.validate(),std::invalid_argument)<<scans;
    }
}

TEST(PointWeightedBindings, ProcessingRejectsInvalidOrEmptyNativeDomain) {
    for (const auto *range:{"[-1, 10]","[10, 10]","[10, 41]","[10, 5]","[10]","[1.5, 10]"}) {
        ProcessingFixture x;x.processing["scans"][0]["science_native"][0]=YAML::Load(range);
        EXPECT_THROW(x.validate(),std::invalid_argument)<<range;
    }
    ProcessingFixture x;x.processing["scans"]=YAML::Load("[{scan: 0}]");EXPECT_THROW(x.validate(),std::invalid_argument);
}

TEST(PointWeightedBindings, HealthDecisionRequiresStateAndReason) {
    YAML::Node detector;detector["state"]="weak_response";detector["reason"]="confidently_weak_shared_optical_response";
    EXPECT_NO_THROW(validate_point_health_decision(detector,"weak_response","confidently_weak_shared_optical_response"));
    EXPECT_THROW(validate_point_health_decision(detector,"retained","confidently_weak_shared_optical_response"),std::invalid_argument);
    EXPECT_THROW(validate_point_health_decision(detector,"weak_response","different"),std::invalid_argument);
    detector.remove("reason");EXPECT_THROW(validate_point_health_decision(detector,"weak_response","reason"),std::invalid_argument);
}
} // namespace

#include "../src/citlali/cli/point_recovery_bindings.h"
TEST(PointWeightedBindings, RecoveryCaseLineageAndSeedLifetime) {
    YAML::Node n=YAML::Load("schema: citlali-point-recovery-v1\ncase: SEED\nobservation: obs:152418_0_2\nconfig_sha256: cfg\nhealth_sha256: health\narrays: {a1100: {}, a1400: {}, a2000: {}}\n");
    using citlali::cli::detail::validate_point_recovery;
    EXPECT_THROW(validate_point_recovery(n,"obs:152418_0_2","cfg","health",0),std::invalid_argument);
    EXPECT_NO_THROW(validate_point_recovery(n,"obs:152418_0_2","cfg","health",1));
    EXPECT_THROW(validate_point_recovery(n,"obs:152418_0_2","cfg","health",11),std::invalid_argument);
    EXPECT_THROW(validate_point_recovery(n,"other","cfg","health",1),std::invalid_argument);
    n["case"]="unbounded";
    EXPECT_THROW(validate_point_recovery(n,"obs:152418_0_2","cfg","health",1),std::invalid_argument);
    n["case"]="CORE-";
    EXPECT_NO_THROW(validate_point_recovery(n,"obs:152418_0_2","cfg","health",0));
    n["unexpected"]=true;
    EXPECT_THROW(validate_point_recovery(n,"obs:152418_0_2","cfg","health",0),std::invalid_argument);
}
TEST(PointWeightedBindings, RecoveryReferenceRequiresBothWeightedTruths) {
    YAML::Node n=YAML::Load("schema: citlali-point-recovery-v1\ncase: REF\nobservation: obs:152418_0_2\nconfig_sha256: cfg\nhealth_sha256: health\narrays: {a1100: {}, a1400: {}, a2000: {}}\n");
    using citlali::cli::detail::validate_point_recovery;
    EXPECT_THROW(validate_point_recovery(n,"obs:152418_0_2","cfg","health",0),std::invalid_argument);
    for(const auto *a:{"a1100","a1400","a2000"}) n["weighted_references"][a]=YAML::Load("[{}, {}]");
    EXPECT_NO_THROW(validate_point_recovery(n,"obs:152418_0_2","cfg","health",0));
    n["case"]="CORE+";
    EXPECT_THROW(validate_point_recovery(n,"obs:152418_0_2","cfg","health",0),std::invalid_argument);
}
TEST(PointWeightedBindings, ActualNativeSeedSwitchExpiresAndSignedParentsAreFresh) {
    using namespace citlali::pipeline;
    using citlali::cli::detail::apply_point_recovery;
    PtcMatrix parent(2,2),ordinary(2,2),addition(2,2);
    parent<<10,20,30,40;ordinary<<1,2,3,4;addition<<.25,.5,.75,1.;
    const auto mask=PtcMask::Ones(2,2).eval();
    auto y=parent,m=ordinary;
    apply_point_recovery("SEED",1,y,m,mask,addition,mask);
    EXPECT_TRUE(y==parent);EXPECT_TRUE(m==ordinary+addition);
    PtcMatrix fresh_y=parent,replacement=ordinary*2.;
    apply_point_recovery("SEED",2,fresh_y,replacement,mask,addition,mask);
    EXPECT_TRUE(fresh_y==parent);EXPECT_TRUE(replacement==ordinary*2.);
    for(const auto sign:{-1.,1.}) {
        y=parent;m=ordinary;
        apply_point_recovery(sign<0?"CORE-":"CORE+",2,y,m,mask,sign*addition,mask);
        EXPECT_TRUE(y==parent+sign*addition);EXPECT_TRUE(m==ordinary);
        const auto residual=FruitResidual::subtract("fixture",y,mask,m,mask);
        EXPECT_TRUE(residual->values()==parent+sign*addition-ordinary);
        EXPECT_TRUE(residual->operand()==ordinary); // restore only what was subtracted
    }
    y=parent;m=ordinary;
    apply_point_recovery("REF",0,y,m,mask,addition,mask);
    EXPECT_TRUE(y==parent);EXPECT_TRUE(m==ordinary);
}

TEST(PointBandSupport, AggregatesByPhysicalWindowAcrossUnequalNetworkFragments) {
    using namespace citlali::cli::detail;
    PointBandSupportNetwork one{1,{10,11},{12},"rtc1",{{9,{0,12}}},100.,.004};
    PointBandSupportNetwork two{2,{20,21,22},{},"rtc2",one.scans,100.,.004};
    auto segments=YAML::Load(R"(
- {network: 1, scan: 9, window_support: {common_first: 0, common_past_last: 12, entered_channels: [10,11], excluded: []}}
- {network: 2, scan: 9, window_support: {common_first: 0, common_past_last: 4, entered_channels: [20,21,22], excluded: []}}
- {network: 2, scan: 9, window_support: {common_first: 6, common_past_last: 12, entered_channels: [20,21,22], excluded: [{channel: 20}]}}
)");
    const auto r=point_band_support({one,two},segments);
    ASSERT_EQ(r["windows"].size(),3u);
    const auto w=r["windows"];EXPECT_EQ(w[0]["status"].as<std::string>(),"pass");
    EXPECT_EQ(w[1]["common_first"].as<int>(),4);EXPECT_EQ(w[1]["excluded"].as<int>(),1);
    EXPECT_EQ(w[1]["networks"][1]["scope"].as<std::string>(),"outside-native-estimator-segments");
    EXPECT_EQ(w[2]["excluded"].as<int>(),2);EXPECT_EQ(w[2]["entering"].as<int>(),6);
    EXPECT_EQ(r["status"].as<std::string>(),"stop-loss-fraction");
    auto missing=point_band_support({one,two},YAML::Load(R"([{
        network: 1, scan: 9, window_support: {common_first: 0, common_past_last: 12, entered_channels: [10,11], excluded: []}}])"));
    EXPECT_EQ(missing["windows"][0]["networks"][1]["scope"].as<std::string>(),"whole-requested-scan-unmapped");
    EXPECT_EQ(missing["windows"][0]["excluded"].as<int>(),4);
    EXPECT_EQ(missing["status"].as<std::string>(),"stop-loss-fraction");
    two.grid_epoch=101.;
    EXPECT_THROW(point_band_support({one,two},segments),std::runtime_error);
}

TEST(PointBandSupport, StrictThresholdAndUnclassifiedFaultsAreIndependent) {
    using namespace citlali::cli::detail;
    PointBandSupportNetwork n{0,{},{}, "rtc",{{0,{0,1}}},100.,.004};
    YAML::Node s;
    s["network"]=0;s["scan"]=0;
    auto support=s["window_support"];support["common_first"]=0;support["common_past_last"]=1;
    for (int ch=0;ch<100;++ch) {
        n.entered.push_back(ch);
        if(ch<33) {YAML::Node loss;loss["channel"]=ch;support["excluded"].push_back(loss);}
    }
    support["entered_channels"]=n.entered;
    YAML::Node segments;segments.push_back(s);
    EXPECT_EQ(point_band_support({n},segments)["status"].as<std::string>(),"pass");
    segments[0]["window_support"]["unclassified_failures"].push_back("numerical failure");
    EXPECT_EQ(point_band_support({n},segments)["status"].as<std::string>(),"stop-unclassified-failure");
    using namespace citlali::pipeline;
    EXPECT_TRUE(point_cal_support_shortage({cal_rtc_unavailable,cal_direct_replacement_or_exclusion},{0,0}));
    EXPECT_FALSE(point_cal_support_shortage({cal_invalid_factor|cal_rtc_unavailable,cal_invalid_factor},{0,0}));
    EXPECT_FALSE(point_cal_support_shortage({cal_available,cal_rtc_unavailable},{0,0}));
    EXPECT_THROW(point_cal_support_shortage({cal_numeric_failure},{0}),std::runtime_error);
    n.entered.clear();
    EXPECT_EQ(point_band_support({n},YAML::Node(YAML::NodeType::Sequence))["status"].as<std::string>(),
              "unavailable-no-entering-detectors");
}

TEST(PointBandSupport, AcquisitionAndSegmentShareExactPerBandThreshold) {
    using namespace citlali::pipeline;
    using D=BandWindowDecision;
    using S=AcquisitionDetectorState;
    const auto n=acquisition_network_population(1,0,
        {{37,"network1:37",S::support_excluded},{4,"network1:4",S::prior_ineligible},
         {38,"network1:38",S::retained}});
    EXPECT_EQ(n.counts.entering,2u);EXPECT_EQ(n.counts.excluded,1u);
    const auto result=acquisition_support_decisions({n,{0,0,{98,32}},{8,1,{3,1}},{11,2,{0,0}}});
    EXPECT_EQ(result[0].decision,D::proceed);EXPECT_EQ(result[0].counts.entering,100u);
    EXPECT_EQ(result[0].counts.excluded,33u);EXPECT_EQ(result[1].decision,D::stop_fraction);
    EXPECT_EQ(result[2].decision,D::unavailable);
    EXPECT_THROW(acquisition_support_decisions({n,n}),std::invalid_argument);
    EXPECT_THROW(acquisition_support_decisions({{8,0,{3,1}}}),std::invalid_argument);
    EXPECT_THROW(acquisition_network_population(1,0,{{37,"same",S::retained},{38,"same",S::retained}}),
                 std::invalid_argument);
}

TEST(PointBandSupport, ReadsSealedAcquisitionRosterForLiveAndSavedHandoffs) {
    using namespace citlali::cli::detail;
    namespace fs=std::filesystem;
    const auto root=fs::temp_directory_path()/("point-window-roster-"+std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    struct Cleanup {fs::path root;~Cleanup(){std::error_code ec;fs::remove_all(root,ec);}} cleanup{root};
    ASSERT_TRUE(fs::create_directory(root));
    // Published form from 137554: the final wave has an empty block-indented list.
    const std::string bytes=R"(schema: point-science-window-support/v1
policy: per-band-33-percent-v1
interval: acquisition
observation: 137554
subobservation: 0
scan: 2
network: 7
band: 1
input_sha256: input
effective_config_sha256: config
roster_state: stable
roster:
  - {channel: 0, detector_occurrence: 'nw7:0', state: retained}
  - channel: 308
    detector_occurrence: 'nw7:308'
    state: support_excluded
    support:
      x:
        lowpass: {longest_contiguous_samples: 404, windows: 0, insufficient: true}
screening_rounds:
  - {round: 1, newly_excluded_channels: [308]}
  - round: 2
    newly_excluded_channels:
      []
)";
    const auto path=root/"window-support.yaml";
    std::ofstream(path,std::ios::binary)<<bytes;
    const auto digest=citlali::utils::sha256(bytes);
    PointCalNetwork live;
    live.learning["window_support_sha256"]=digest;
    const auto saved_learning=YAML::Load("window_support_sha256: "+digest);
    const auto terminal=YAML::Load("{window_support_sha256: "+digest+"}");
    auto request=YAML::Load(R"({observation: 137554, subobservation: 0, scan: 2, network: 7,
        window_support: per-band-33-percent-v1, effective_config: {sha256: config},
        detectors: [{channel: 0}, {channel: 308}]})");
    MapFileLedger ledger;
    for (bool saved:{false,true}) {
        SCOPED_TRACE(saved);
        const auto [sha,report]=read_acquisition_support_receipt(ledger,root,
                saved ? saved_learning : live.learning,saved ? &terminal : nullptr);
        EXPECT_EQ(sha,digest);
        const auto empty_wave=report["screening_rounds"][1]["newly_excluded_channels"];
        ASSERT_TRUE(empty_wave.IsSequence());
        EXPECT_EQ(empty_wave.size(),0u);
        EXPECT_EQ(report["roster"][1]["support"]["x"]["lowpass"]["longest_contiguous_samples"].as<int>(),404);
        const auto group=acquisition_support_network(report,request,"input",7);
        EXPECT_EQ(group.counts.entering,2u);
        EXPECT_EQ(group.counts.excluded,1u);
        EXPECT_THROW(acquisition_support_network(report,request,"input",9),std::runtime_error);
    }
    const auto absent=YAML::Load("{}");
    EXPECT_THROW(read_acquisition_support_receipt(ledger,root,absent,nullptr),std::runtime_error);
    EXPECT_THROW(read_acquisition_support_receipt(ledger,root,saved_learning,&absent),std::runtime_error);
    const std::string changed=bytes+"# changed after publication\n";
    std::ofstream(path,std::ios::binary)<<changed;
    EXPECT_THROW(read_acquisition_support_receipt(ledger,root,live.learning,nullptr),std::runtime_error);
    EXPECT_THROW(ledger.verify(),std::runtime_error);
    const auto substituted=YAML::Load("window_support_sha256: "+citlali::utils::sha256(changed));
    MapFileLedger fresh;
    EXPECT_THROW(read_acquisition_support_receipt(fresh,root,substituted,&terminal),std::runtime_error);
}

namespace {
YAML::Node window_fixture(bool exhaustion) {
    using namespace citlali::cli::detail;
    PointBandSupportNetwork bad{8,{1,2},{}, "rtc8",{{1,{12,16}}},100.,.004};
    PointBandSupportNetwork good{9,{7,8},{}, "rtc9",bad.scans,100.,.004};
    auto segments=YAML::Load(R"(
- {network: 8, scan: 1, retained_samples: 0, converged: false, window_support: {common_first: 12, common_past_last: 16, entered_channels: [1,2], excluded: []}}
- {network: 9, scan: 1, retained_samples: 20, converged: true, mapped_windows: [[12,16,20]], window_support: {common_first: 12, common_past_last: 16, entered_channels: [7,8], excluded: []}}
)");
    auto s=segments[0];
    const std::string reason=exhaustion ? "iteration-limit-not-converged" : "no-detector-with-supported-reference-noise";
    s["stopping_reason"]=reason;
    for(int ch:{1,2}) {
        YAML::Node row;row["channel"]=ch;
        if(exhaustion) {
            row["fit_stopping_reason"]=reason;row["reference_reason"]="available";
            row["remaining_reason"]="insufficient-source-free-cleaned-samples";
            row["remaining_samples"]=0;row["eligible_samples"]=20;row["map_coefficient"]=YAML::Node(YAML::NodeType::Null);
            s["window_support"]["unclassified_failures"].push_back(row);
        } else {
            row["eligible_samples"]=0;row["reason"]="no-eligible-input";
            s["window_support"]["excluded"].push_back(row);
        }
    }
    return point_band_support({bad,good},segments);
}
}

namespace {
YAML::Node mixed_fixture(unsigned lost=0, bool rank_stop=false) {
    using namespace citlali::cli::detail;
    auto original=window_fixture(true);
    auto segments=original["segments"];
    auto bad=segments[0];
    bad["rank"]=4;
    auto support=bad["window_support"];
    support["scheduled_slots"]=20;
    support["entered_channels"]=std::vector<int>{1,2,90,308};
    support["excluded"]=YAML::Load(R"(
- {channel: 90, eligible_samples: 11, source_free_samples: 0, reference_samples: 0, remaining_samples: 0,
   reason: insufficient-source-free-reference-pairs, reference_reason: insufficient-source-free-reference-pairs,
   remaining_reason: reference-noise-unavailable, reference_variance: ~, remaining_variance: ~,
   cleaning_coefficient: ~, map_coefficient: ~}
- {channel: 308, eligible_samples: 9, source_free_samples: 7, reference_samples: 7, remaining_samples: 0,
   reason: insufficient-pairwise-initialization-overlap, reference_reason: insufficient-pairwise-initialization-overlap,
   remaining_reason: reference-noise-unavailable, reference_variance: ~, remaining_variance: ~,
   cleaning_coefficient: ~, map_coefficient: ~, conflicting_peers: 2, zero_overlap_peers: 1}
)");
    PointBandSupportNetwork failed{8,{1,2,90,308},{106},"rtc8",{{1,{12,16}}},100.,.004};
    if (rank_stop) {
        failed.entered={1,2,3,4,90,308};
        support["entered_channels"]=failed.entered;
        bad["stopping_reason"]="requested-basis-rank-unavailable";
        bad["iterations"]=0;
        bad["mapped_channels"]=0;
        bad["weighted_channels"]=0;
        auto rows=support["unclassified_failures"];
        rows.push_back(YAML::Clone(rows[0]));
        rows.push_back(YAML::Clone(rows[0]));
        for (int i=0;i<4;++i) {
            rows[i]["channel"]=i+1;
            rows[i]["eligible_samples"]=4;
            rows[i]["fit_stopping_reason"]="requested-basis-rank-unavailable";
        }
        citlali::pipeline::PtcMask mask=citlali::pipeline::PtcMask::Zero(20,4);
        mask.topRows(4).setOnes();
        bad["centered_support"]=point_centered_support(mask,{0,1,2,3},{1,2,3,4});
    }
    PointBandSupportNetwork good{9,{},{},"rtc9",failed.scans,100.,.004};
    for(unsigned i=0;i<100;++i) (i<lost ? good.inherited : good.entered).push_back(int(i));
    segments[1]["window_support"]["entered_channels"]=good.entered;
    return point_band_support({failed,good},segments);
}
}

TEST(PointMixedWindow, StandaloneA1400CombinesBothPoliciesOnlyForPoint) {
    using Policy=citlali::cli::detail::PointA1400Policy;
    const auto both=Policy::resolve(Policy::standalone(""),true);
    EXPECT_TRUE(both.peer_advisory && both.short_rank);
    const auto peer=Policy::resolve(Policy::standalone("peer"),true);
    EXPECT_TRUE(peer.peer_advisory && !peer.short_rank);
    const auto rank=Policy::resolve(Policy::standalone("short-rank"),true);
    EXPECT_TRUE(!rank.peer_advisory && rank.short_rank);
    const auto unchanged=Policy::resolve("",false);
    EXPECT_FALSE(unchanged.peer_advisory || unchanged.short_rank);
    EXPECT_THROW(Policy::resolve("combined-v1",false),std::invalid_argument);
    EXPECT_THROW(Policy::standalone("other"),std::invalid_argument);
}

TEST(PointMixedWindow, CenteredShortageRequiresIdenticalMasksAndSurvivorSupport) {
    using namespace citlali::cli::detail;
    auto r=mixed_fixture(33,true);
    EXPECT_FALSE(point_local_zero(r["segments"][0],true));
    apply_point_local_disposition(r,true,true);
    ASSERT_EQ(r["status"].as<std::string>(),"pass");
    EXPECT_EQ(r["windows"][0]["remaining_excluded"].as<int>(),33);
    auto high=mixed_fixture(34,true);
    apply_point_local_disposition(high,true,true);
    EXPECT_NE(high["status"].as<std::string>(),"pass");
    for (int i=0;i<7;++i) {
        auto bad=mixed_fixture(0,true);
        auto s=bad["segments"][0];
        citlali::pipeline::PtcMask m=citlali::pipeline::PtcMask::Zero(20,4);
        m.topRows(4).setOnes();
        switch (i) {
        case 0: m(0,1)=0; m(4,1)=1; s["centered_support"]=point_centered_support(m,{0,1,2,3},{1,2,3,4}); break;
        case 1: s["mapped_channels"]=1; break;
        case 2: s["weighted_channels"]=1; break;
        case 3: s["centered_support"]["channels"][0]=42; break;
        case 4: s["iterations"]=1; break;
        case 5: s.remove("centered_support"); break;
        case 6: s["centered_support"]["first_column_rows"].push_back(4); break;
        }
        EXPECT_FALSE(point_local_zero(s,true,true)) << i;
    }
}

TEST(PointMixedWindow, KeepsGuardOnSurvivingRosterAndCountsWholeNetworkOnce) {
    using namespace citlali::cli::detail;
    auto r=mixed_fixture(33);
    EXPECT_FALSE(point_local_zero(r["segments"][0]));
    apply_point_local_disposition(r,true);
    ASSERT_EQ(r["status"].as<std::string>(),"pass");
    auto w=r["windows"][0];
    EXPECT_EQ(w["historical_status"].as<std::string>(),"stop-unclassified-failure");
    EXPECT_EQ(w["remaining_entering"].as<int>(),100);
    EXPECT_EQ(w["remaining_excluded"].as<int>(),33);
    EXPECT_EQ(w["excluded_including_local_networks"].as<int>(),38);
    auto high=mixed_fixture(34);
    apply_point_local_disposition(high,true);
    EXPECT_NE(high["status"].as<std::string>(),"pass");
    auto gap=mixed_fixture();
    gap["segments"][1]["mapped_windows"][0][2]=0;
    apply_point_local_disposition(gap,true);
    EXPECT_NE(gap["status"].as<std::string>(),"pass");
}

TEST(PointMixedWindow, RefusesUnknownInconsistentAndIncompleteEvidence) {
    using namespace citlali::cli::detail;
    for(int fault=0;fault<9;++fault) {
        auto r=mixed_fixture();
        auto s=r["segments"][0];
        auto w=s["window_support"];
        auto x=w["excluded"];
        switch(fault) {
        case 0: x[0]["reason"]="unknown";break;
        case 1: x[0]["reference_samples"]=3;break;
        case 2: x[1]["zero_overlap_peers"]=3;break;
        case 3: x[1]["map_coefficient"]=1.;break;
        case 4: x[1]["channel"]=90;break;
        case 5: w["unclassified_failures"].remove(std::size_t{1});break;
        case 6: s["mapped_channels"]=1;break;
        case 7: s["stopping_reason"]="objective-nonfinite-or-increased";break;
        case 8: w["unclassified_failures"][1]["fit_stopping_reason"]="numerical-failure";break;
        }
        apply_point_local_disposition(r,true);
        EXPECT_NE(r["status"].as<std::string>(),"pass")<<fault;
    }
}

TEST(PointMixedWindow, ChecksSupportCountsAgainstEachKnownCause) {
    using namespace citlali::cli::detail;
    auto r=mixed_fixture();
    auto s=r["segments"][0];
    auto w=s["window_support"];
    auto x=w["excluded"][0];
    auto set=[&](const char *reason,int count) {
        x["reason"]=reason;x["reference_reason"]=reason;
        for(auto key:{"eligible_samples","source_free_samples","reference_samples"})x[key]=count;
    };
    set("insufficient-observed-als-basis-update-rows",3);
    EXPECT_TRUE(point_window_shortage(x,s));
    set("insufficient-observed-als-basis-update-rows",4);
    EXPECT_FALSE(point_window_shortage(x,s));
    set("insufficient-source-free-map-variance-opportunities",6);
    x["application_opportunities"]=1;
    EXPECT_TRUE(point_window_shortage(x,s));
    x["application_opportunities"]=2;
    EXPECT_FALSE(point_window_shortage(x,s));
    set("insufficient-segment-rows-for-centered-rank",4);
    EXPECT_FALSE(point_window_shortage(x,s));
    w["scheduled_slots"]=4;
    EXPECT_TRUE(point_window_shortage(x,s));
    set("no-cal-science-samples-after-readout-exclusions",0);
    x["reference_reason"]="no-eligible-input";
    EXPECT_TRUE(point_window_shortage(x,s));
    x["eligible_samples"]=1;
    EXPECT_FALSE(point_window_shortage(x,s));
}

TEST(PointMixedWindow, ReplaysOriginal151601Failure) {
    using namespace citlali::cli::detail;
    const auto *file=std::getenv("POINT_MIXED_CONTROL");
    if (!file) GTEST_SKIP() << "Owner-supplied 151601 M0 receipt";
    auto r=YAML::LoadFile(file);
    ASSERT_EQ(r["observation"].as<std::string>(),"obs:151601_0_2");
    ASSERT_EQ(r["array"].as<std::string>(),"a1400");
    ASSERT_EQ(r["cycle_index"].as<int>(),0);
    ASSERT_EQ(r["status"].as<std::string>(),"stop-unclassified-failure");
    apply_point_local_disposition(r,true);
    ASSERT_EQ(r["status"].as<std::string>(),"pass");
    int found=0;
    for(const auto &w:r["windows"]) for(const auto &n:w["networks"]) {
        if(!n["local_exclusion"])continue;
        ++found;
        EXPECT_EQ(w["scan"].as<int>(),1);
        EXPECT_EQ(n["network"].as<int>(),8);
        EXPECT_EQ(w["entering"].as<int>(),201);
        EXPECT_EQ(w["excluded"].as<int>(),14);
        EXPECT_EQ(w["remaining_entering"].as<int>(),163);
        EXPECT_EQ(w["remaining_excluded"].as<int>(),11);
        EXPECT_EQ(w["excluded_including_local_networks"].as<int>(),49);
    }
    EXPECT_EQ(found,1);
}

TEST(PointLocalWindow, AccountsForBothZeroOutputReasonsAndKeepsHistoricalDecision) {
    using namespace citlali::cli::detail;
    for(bool exhausted:{true,false}) {
        auto r=window_fixture(exhausted);
        const auto old=r["status"].as<std::string>();
        EXPECT_NE(old,"pass");
        apply_point_local_disposition(r);
        EXPECT_EQ(r["status"].as<std::string>(),"pass");
        EXPECT_EQ(r["historical_status"].as<std::string>(),old);
        EXPECT_EQ(r["windows"][0]["networks"][0]["zero_weight_entrants"].as<int>(),2);
    }
}
TEST(PointLocalWindow, RequiresMappedSurvivorInSameWindowAndExactFailedRoster) {
    using namespace citlali::cli::detail;
    auto r=window_fixture(false);
    r["segments"][1]["mapped_windows"][0][0]=13;
    apply_point_local_disposition(r);
    EXPECT_NE(r["status"].as<std::string>(),"pass");
    auto u=window_fixture(true);
    u["segments"][0]["window_support"]["unclassified_failures"][1]["channel"]=1;
    apply_point_local_disposition(u);
    EXPECT_NE(u["status"].as<std::string>(),"pass");
    auto f=window_fixture(true);
    f["segments"][0]["stopping_reason"]="numerical-failure";
    apply_point_local_disposition(f);
    EXPECT_NE(f["status"].as<std::string>(),"pass");
}
TEST(PointLocalWindow, FragmentMembershipRetainsNativeGapsAndExclusiveUpperBound) {
    using citlali::cli::detail::point_row_inside;
    EXPECT_TRUE(point_row_inside(41,{40,44},{12,16},{12,14}));
    EXPECT_FALSE(point_row_inside(42,{40,44},{12,16},{12,14}));
    EXPECT_FALSE(point_row_inside(41,{40,44},{12,17},{12,14}));
    EXPECT_TRUE(point_row_inside(41,{40,44},{12,17},{12,17}));
}

TEST(PointWindowReplay, RecognizesBothFrozenSurveyReceipts) {
    using namespace citlali::cli::detail;
    const auto *control=std::getenv("POINT_WINDOW_CONTROL_RECEIPTS");
    if (!control) GTEST_SKIP() << "Owner-supplied survey receipts";
    struct Case {const char *file;int network,scan,first,end,entrants;};
    for(const Case c: {Case{"129079.yaml",12,3,3660,4880,309},Case{"133412.yaml",8,1,1220,1245,240}}) {
        const auto receipt=YAML::LoadFile((std::filesystem::path(control)/c.file).string());
        int matched=0;
        for(const auto &s:receipt["segments"]) {
            const auto w=s["window_support"];
            if(s["network"].as<int>()!=c.network || s["scan"].as<int>()!=c.scan ||
               w["common_first"].as<int>()>c.first || w["common_past_last"].as<int>()<c.end) continue;
            EXPECT_EQ(w["entered_channels"].size(),std::size_t(c.entrants));
            EXPECT_TRUE(point_local_zero(s));
            ++matched;
        }
        EXPECT_EQ(matched,1);
    }
}

namespace {
YAML::Node partial_fixture() {
    using namespace citlali::cli::detail;
    PointBandSupportNetwork bad{12,{1,2,3,4},{}, "rtc12",{{1,{12,16}}},100.,.004};
    PointBandSupportNetwork good{11,{7,8,9},{}, "rtc11",bad.scans,100.,.004};
    auto segments=YAML::Load(R"(
- network: 12
  scan: 1
  converged: true
  retained_samples: 4
  mapped_windows: [[12,16,4]]
  source_coverage: {mapped_core: 2, map_weight: 0.25}
  window_support:
    common_first: 12
    common_past_last: 16
    entered_channels: [1,2,3,4]
    excluded:
      - {channel: 1, reason: no-eligible-input, eligible_samples: 0}
      - {channel: 2, reason: no-eligible-input, eligible_samples: 0}
      - {channel: 3, reason: no-eligible-input, eligible_samples: 0}
- {network: 11, scan: 1, retained_samples: 12, converged: true, mapped_windows: [[12,16,12]], window_support: {common_first: 12, common_past_last: 16, entered_channels: [7,8,9], excluded: []}}
)");
    auto r=point_band_support({bad,good},segments);
    apply_point_local_disposition(r);
    return r;
}
}

TEST(PointPartialWindow, DefaultOnlyForOrdinaryTwoMillimeterPoint) {
    using namespace citlali::cli::detail;
    const PointPartialWindowScope baseline{true,false,"a2000",false,false,-1};
    ASSERT_TRUE(baseline.enabled());
    auto r=partial_fixture();
    EXPECT_EQ(plan_point_partial_windows(r,baseline.enabled()),std::set<std::size_t>{0});
    EXPECT_EQ(r["status"].as<std::string>(),"pass");
    auto other=baseline;
    other.window_support=false;
    EXPECT_FALSE(other.enabled());
    other=baseline;
    other.science=true;
    EXPECT_FALSE(other.enabled());
    for (auto band:{"a1100","a1400"}) {
        other=baseline;
        other.band=band;
        EXPECT_FALSE(other.enabled());
    }
    other=baseline;
    other.comparison=true;
    EXPECT_FALSE(other.enabled());
    other=baseline;
    other.injected=true;
    EXPECT_FALSE(other.enabled());
    for (int nw:{11,12}) {
        other=baseline;
        other.map_network=nw;
        EXPECT_FALSE(other.enabled());
    }
}

TEST(PointPartialWindow, ReportThenOmitOnlyTheAffectedProjection) {
    using namespace citlali::cli::detail;
    auto r=partial_fixture();
    EXPECT_TRUE(plan_point_partial_windows(r,false).empty());
    EXPECT_EQ(r["status"].as<std::string>(),"stop-loss-fraction");
    EXPECT_EQ(r["windows"][0]["partial_candidate_network"].as<int>(),12);
    EXPECT_EQ(r["segments"][0]["source_coverage"]["mapped_core"].as<int>(),2);
    EXPECT_EQ(plan_point_partial_windows(r,true),std::set<std::size_t>{0});
    EXPECT_EQ(r["status"].as<std::string>(),"pass");
    EXPECT_EQ(r["segments"][0]["source_coverage"]["mapped_core"].as<int>(),0);
    EXPECT_EQ(r["segments"][0]["source_coverage"]["omitted_weight"].as<double>(),.25);
    EXPECT_EQ(r["segments"][1]["mapped_windows"][0][2].as<int>(),12);
    EXPECT_EQ(r["windows"][0]["networks"][0]["additional_excluded"].as<int>(),1);
}

TEST(PointPartialWindow, RefusesAmbiguousCoverageAndOtherFailures) {
    using namespace citlali::cli::detail;
    for (int i=0;i<7;++i) {
        auto r=partial_fixture();
        auto s=r["segments"][0];
        if (i==0) s["window_support"]["common_first"]=11;
        if (i==1) s["window_support"]["excluded"][0]["eligible_samples"]=1;
        if (i==2) s["window_support"]["excluded"][0]["reason"]="other";
        if (i==3) r["segments"][1]["mapped_windows"][0][2]=0;
        if (i==4) r["segments"][1]["window_support"]["unclassified_failures"].push_back(1);
        if (i==5) s["converged"]=false;
        if (i==6) {
            // Two inherited losses in the surviving network would leave 40% missing.
            for(auto net:r["windows"][0]["networks"]) if(net["network"].as<int>()==11) {
                net["entering"]=5;net["excluded"]=2;
            }
        }
        EXPECT_TRUE(plan_point_partial_windows(r,true).empty()) << i;
        EXPECT_EQ(r["status"].as<std::string>(),"stop-loss-fraction") << i;
    }
}

TEST(PointPartialWindow, RemovesWeightAndValuesAndRenumbersFollowingMembers) {
    using namespace citlali::cli::detail;
    struct Member { std::size_t input_row,pixel; double coefficient; };
    std::vector<Member> members{{0,2,1},{1,0,100},{2,1,300},{3,2,4}};
    std::vector<double> values{5,99,99,8};
    omit_point_segments({{0,1,{}},{1,3,{}},{3,4,{}}},{1},values,members);
    EXPECT_EQ(values,(std::vector<double>{5,8}));
    ASSERT_EQ(members.size(),2u);
    EXPECT_EQ(members[1].input_row,1u);
    EXPECT_EQ(members[1].pixel,2u);
    EXPECT_EQ(members[1].coefficient,4.);
    EXPECT_THROW(omit_point_segments({{1,2,{}}},{0},values,members),std::runtime_error);
}

TEST(PointPartialWindow, LeavesPassingAndZeroOutputWindowsAlone) {
    using namespace citlali::cli::detail;
    auto r=partial_fixture();
    r["status"]="pass";
    r["windows"][0]["status"]="pass";
    EXPECT_TRUE(plan_point_partial_windows(r,true).empty());
    EXPECT_EQ(r["segments"][0]["mapped_windows"][0][2].as<int>(),4);
    auto z=window_fixture(false);
    apply_point_local_disposition(z);
    EXPECT_TRUE(plan_point_partial_windows(z,true).empty());
    EXPECT_EQ(z["status"].as<std::string>(),"pass");
}

TEST(PointPartialWindow, Saved123426OnlyNetwork12Scan3Qualifies) {
    using namespace citlali::cli::detail;
    const auto *file=std::getenv("POINT_PARTIAL_CONTROL");
    if (!file) GTEST_SKIP() << "Owner-supplied 123426 receipt";
    auto r=YAML::LoadFile(file);
    ASSERT_EQ(r["observation"].as<std::string>(),"obs:123426_0_2");
    ASSERT_EQ(r["array"].as<std::string>(),"a2000");
    ASSERT_EQ(r["cycle_index"].as<int>(),0);
    EXPECT_TRUE(plan_point_partial_windows(r,false).empty());
    EXPECT_EQ(r["status"].as<std::string>(),"stop-loss-fraction");
    const auto omit=plan_point_partial_windows(r,true);
    ASSERT_EQ(omit.size(),1u);
    const auto s=r["segments"][*omit.begin()];
    EXPECT_EQ(s["network"].as<int>(),12);
    EXPECT_EQ(s["scan"].as<int>(),3);
    EXPECT_EQ(s["omitted_members"].as<int>(),12192);
    EXPECT_EQ(r["status"].as<std::string>(),"pass");
}
