#pragma once
#include "map_file_ledger.h"
#include <citlali/core/pipeline/point_window_support.h>
#include <yaml-cpp/yaml.h>

namespace citlali::cli::detail {
using pipeline::PointBandSupportNetwork;
using pipeline::point_cal_support_shortage;

// The live learning generation seals the roster digest. A saved reduction
// additionally binds its learning declaration to the terminal receipt.
inline std::pair<std::string,YAML::Node> read_acquisition_support_receipt(
        MapFileLedger &ledger,const std::filesystem::path &root,const YAML::Node &learning,
        const YAML::Node *saved_terminal) {
    const auto path=root/"window-support.yaml";
    const auto digest=learning["window_support_sha256"].as<std::string>("");
    if (digest.size()!=64)
        throw std::runtime_error("Missing or malformed acquisition support digest: "+path.string());
    if (saved_terminal && (*saved_terminal)["window_support_sha256"].as<std::string>("")!=digest)
        throw std::runtime_error("Acquisition support digest differs between learning and terminal receipts: "+path.string());
    return ledger.read_yaml(path,digest);
}

inline std::string point_support_status(pipeline::BandWindowDecision decision) {
    using D=pipeline::BandWindowDecision;
    switch (decision) {
        case D::proceed:return "pass";
        case D::stop_fraction:return "stop-loss-fraction";
        case D::unavailable:return "unavailable-no-entering-detectors";
        case D::unclassified:return "stop-unclassified-failure";
        case D::unrequested:return "no-requested-estimator-segment";
    }
    throw std::logic_error("unknown window support decision");
}
inline void write_support_counts(YAML::Node node,pipeline::PointSupportCounts counts) {
    node["entering"]=counts.entering;
    node["excluded"]=counts.excluded;
    if (counts.entering) node["percent"]=100.0*counts.excluded/counts.entering;
    else node["percent"]=YAML::Node(YAML::NodeType::Null);
}
inline pipeline::AcquisitionSupportNetwork acquisition_support_network(const YAML::Node &receipt,
        const YAML::Node &bound_request,const std::string &input_sha,int network) {
    const auto check=[](bool ok) {if (!ok) throw std::runtime_error("RTC support acquisition receipt binding differs");};
    for (const auto *k:{"observation","subobservation","scan","network"})
        check(receipt[k].as<int>()==bound_request[k].as<int>());
    check(receipt["schema"].as<std::string>()=="point-science-window-support/v1" &&
          receipt["policy"].as<std::string>()==bound_request["window_support"].as<std::string>() &&
          receipt["roster_state"].as<std::string>()=="stable" && receipt["interval"].as<std::string>()=="acquisition" &&
          receipt["network"].as<int>()==network && receipt["input_sha256"].as<std::string>()==input_sha &&
          receipt["effective_config_sha256"].as<std::string>()==bound_request["effective_config"]["sha256"].as<std::string>());
    std::set<int> expected;
    for (const auto &d:bound_request["detectors"]) check(expected.insert(d["channel"].as<int>()).second);
    check(receipt["roster"].IsSequence() && receipt["roster"].size()==expected.size());
    std::vector<pipeline::AcquisitionDetectorDecision> decisions;
    for (const auto &d:receipt["roster"]) {
        const auto ch=d["channel"].as<int>();check(expected.erase(ch)==1);
        const auto label=d["state"].as<std::string>();
        using S=pipeline::AcquisitionDetectorState;
        S state;
        if (label=="retained") state=S::retained;
        else if (label=="prior_ineligible") state=S::prior_ineligible;
        else if (label=="support_excluded") state=S::support_excluded;
        else throw std::runtime_error("unknown RTC support decision in acquisition receipt");
        decisions.push_back({ch,d["detector_occurrence"].as<std::string>(),state});
    }
    return pipeline::acquisition_network_population(network,receipt["band"].as<int>(),decisions);
}

inline YAML::Node point_band_support(const std::vector<PointBandSupportNetwork> &networks,
                                     const YAML::Node &segments) {
    std::vector<pipeline::PointSegmentSupport> local;
    for (const auto &segment:segments) {
        const auto s=segment["window_support"];
        pipeline::PointSegmentSupport row{segment["network"].as<int>(),segment["scan"].as<std::int64_t>(),
            {s["common_first"].as<std::int64_t>(),s["common_past_last"].as<std::int64_t>()},
            s["entered_channels"].as<std::vector<int>>(),{},bool(s["unclassified_failures"])};
        for (const auto &loss:s["excluded"]) row.excluded.push_back(loss["channel"].as<int>());
        local.push_back(std::move(row));
    }
    const auto assessment=pipeline::point_band_measurements(networks,local);
    YAML::Node result;
    result["segments"]=segments;
    result["grid_first_unix_seconds"]=networks.front().grid_epoch;
    result["association_tolerance_seconds"]=networks.front().grid_tolerance;
    for (const auto &n:networks) {
        YAML::Node row;
        row["network"]=n.network;row["entered_channels"]=n.entered;row["rtc_excluded_channels"]=n.inherited;
        row["rtc_support_sha256"]=n.rtc_sha;result["network_rosters"].push_back(row);
    }
    for (const auto &w:assessment.windows) {
        YAML::Node row;
        row["scan"]=w.scan;row["common_first"]=w.span.first;row["common_past_last"]=w.span.second;
        write_support_counts(row,w.counts);row["status"]=point_support_status(w.decision);
        for (const auto &n:w.networks) {
            using S=pipeline::PointMeasurementScope;
            YAML::Node net;net["network"]=n.network;
            switch (n.scope) {
                case S::native_segment:net["scope"]="native-estimator-segment";break;
                case S::whole_scan_unmapped:net["scope"]="whole-requested-scan-unmapped";break;
                case S::outside_segments:net["scope"]="outside-native-estimator-segments";break;
            }
            write_support_counts(net,n.counts);row["networks"].push_back(net);
        }
        result[w.decision==pipeline::BandWindowDecision::unrequested ? "unassessed_intervals" : "windows"].push_back(row);
    }
    result["status"]=point_support_status(assessment.decision);
    return result;
}
} // namespace citlali::cli::detail
