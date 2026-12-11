#pragma once
#include <citlali/core/pipeline/point_window_support.h>
#include <yaml-cpp/yaml.h>
#include <string>
#include <set>

namespace citlali::cli::detail {
// A complete, identified estimator loss that already emitted zero map members.
inline bool point_local_zero(const YAML::Node &segment) {
    const auto s=segment["window_support"];
    if (segment["converged"].as<bool>(true) || segment["retained_samples"].as<int>(-1)!=0)
        return false;
    const auto reason=segment["stopping_reason"].as<std::string>("");
    const bool exhausted=reason=="iteration-limit-not-converged";
    if (!exhausted && reason!="no-detector-with-supported-reference-noise") return false;
    const auto entered=s["entered_channels"].as<std::vector<int>>();
    std::set<int> missing(entered.begin(),entered.end());
    if (missing.empty() || missing.size()!=entered.size()) return false;
    for (const auto &row:s["excluded"]) {
        if (row["reason"].as<std::string>("")!="no-eligible-input" ||
            row["eligible_samples"].as<int>(-1)!=0 || !missing.erase(row["channel"].as<int>())) return false;
    }
    if (exhausted && (!s["unclassified_failures"] || !s["unclassified_failures"].size())) return false;
    for (const auto &row:s["unclassified_failures"]) {
        if (!exhausted || row["fit_stopping_reason"].as<std::string>("")!=reason ||
            row["reference_reason"].as<std::string>("")!="available" ||
            row["eligible_samples"].as<int>(0)<=0 || row["remaining_samples"].as<int>(-1)!=0 ||
            row["remaining_reason"].as<std::string>("")!="insufficient-source-free-cleaned-samples" ||
            !row["map_coefficient"] || !row["map_coefficient"].IsNull() || !missing.erase(row["channel"].as<int>())) return false;
    }
    return missing.empty();
}

// Use native-row order and the sealed association bounds. When gaps leave
// membership at a boundary ambiguous, give no credit for that row.
inline bool point_row_inside(std::int64_t row, pipeline::PointSupportSpan native,
                            pipeline::PointSupportSpan common, pipeline::PointSupportSpan window) {
    const auto first=common.first+(row-native.first);
    const auto last=common.second-(native.second-row);
    if (row<native.first || row>=native.second || last<first)
        throw std::runtime_error("Invalid POINT native/common segment bounds");
    return first>=window.first && last<window.second;
}

inline void apply_point_local_disposition(YAML::Node report) {
    const auto segments=static_cast<const YAML::Node &>(report)["segments"];
    std::string terminal="pass";
    for (auto window:report["windows"]) {
        const auto status=window["status"].as<std::string>();
        if (status=="pass") continue;
        const auto first=window["common_first"].as<std::int64_t>(), end=window["common_past_last"].as<std::int64_t>();
        pipeline::PointSupportCounts others;
        bool local=false, survivor=false, unknown=false;
        for (auto net:window["networks"]) {
            const auto id=net["network"].as<int>();
            bool dropped=false;
            for (const auto &s:segments) {
                const auto e=s["window_support"];
                if (s["network"].as<int>()!=id || s["scan"].as<int>()!=window["scan"].as<int>() ||
                    e["common_first"].as<std::int64_t>()>first || e["common_past_last"].as<std::int64_t>()<end) continue;
                dropped=point_local_zero(s);
                if (dropped) {
                    net["local_exclusion"]=s["stopping_reason"].as<std::string>();
                    net["zero_weight_entrants"]=e["entered_channels"].size();
                    local=true;
                } else {
                    unknown|=bool(e["unclassified_failures"]) && e["unclassified_failures"].size()!=0;
                    for (const auto &bin:s["mapped_windows"])
                        if (bin[0].as<std::int64_t>()==first && bin[1].as<std::int64_t>()==end &&
                            bin[2].as<std::uint64_t>()>0) survivor=true;
                }
            }
            if (!dropped) others.include({net["entering"].as<std::uint64_t>(),net["excluded"].as<std::uint64_t>()});
        }
        if (local && survivor && !unknown && pipeline::band_window_decision(others)==pipeline::BandWindowDecision::proceed &&
            (status=="stop-loss-fraction" || status=="stop-unclassified-failure")) {
            window["historical_status"]=status;
            window["status"]="pass";
            window["disposition"]="continue-with-network-window-excluded";
        } else if (terminal=="pass" || status=="stop-unclassified-failure") terminal=status;
    }
    report["historical_status"]=report["status"].as<std::string>();
    report["status"]=terminal;
}
} // namespace citlali::cli::detail
