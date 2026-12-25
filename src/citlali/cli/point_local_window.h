#pragma once
#include <citlali/core/pipeline/point_window_support.h>
#include <yaml-cpp/yaml.h>
#include <string>
#include <set>
#include <vector>
#include <cstddef>

namespace citlali::cli::detail {
// Check the support evidence produced by exclude_short_windows and the
// covariance retry. An arbitrary reason string cannot qualify a zero map.
inline bool point_window_shortage(const YAML::Node &row, const YAML::Node &segment) {
    const auto reason=row["reason"].as<std::string>("");
    const auto eligible=row["eligible_samples"].as<int>(-1);
    const auto free=row["source_free_samples"].as<int>(-1);
    const auto pairs=row["reference_samples"].as<int>(-1);
    const auto slots=segment["window_support"]["scheduled_slots"].as<int>(-1);
    const auto rank=segment["rank"].as<int>(0);
    if (rank<=0 || slots<=0 || eligible>slots || free>eligible || pairs>free || pairs<0 ||
        row["remaining_samples"].as<int>(-1)!=0 ||
        row["remaining_reason"].as<std::string>("")!="reference-noise-unavailable") return false;
    for (auto key:{"cleaning_coefficient","map_coefficient","reference_variance","remaining_variance"})
        if (!row[key] || !row[key].IsNull()) return false;
    const auto reference=row["reference_reason"].as<std::string>("");
    if (reason=="no-cal-science-samples-after-readout-exclusions")
        return eligible==0 && reference=="no-eligible-input";
    if (reference!=reason || !eligible) return false;
    if (reason=="insufficient-source-free-reference-pairs") return pairs<=2;
    if (pairs<=2) return false;
    if (reason=="insufficient-segment-rows-for-centered-rank") return slots<=rank;
    if (reason=="insufficient-observed-als-basis-update-rows") return eligible<rank;
    if (eligible<rank || slots<=rank) return false;
    if (reason=="insufficient-source-free-map-variance-opportunities") {
        const auto n=row["application_opportunities"].as<int>(-1);
        return n>=0 && n<2;
    }
    if (reason=="insufficient-pairwise-initialization-overlap") {
        const auto n=row["conflicting_peers"].as<int>(0);
        const auto zeros=row["zero_overlap_peers"].as<int>(-1);
        return n>0 && zeros>=0 && zeros<=n &&
               static_cast<std::size_t>(n)<segment["window_support"]["entered_channels"].size();
    }
    return false;
}

// Identical support across the actual covariance columns is essential.
// With m common rows, column centering leaves at most m-1 independent modes.
// Counts alone cannot prove this bound for a pairwise covariance.
template<class Mask>
inline YAML::Node point_centered_support(const Mask &mask, const std::vector<std::size_t> &columns,
                                         const std::vector<int> &channels) {
    YAML::Node proof;
    if (!mask.cols() || static_cast<std::size_t>(mask.cols())!=columns.size()) return proof;
    std::vector<int> rows, ids;
    for (const auto d:columns) ids.push_back(channels.at(d));
    bool same=true;
    for (int t=0;t<mask.rows();++t) {
        if (mask(t,0)) rows.push_back(t);
        for (int d=1;d<mask.cols();++d)
            if (mask(t,d)!=mask(t,0)) same=false;
    }
    proof["identical_masks"]=same;
    proof["slots"]=static_cast<int>(mask.rows());
    proof["first_column_rows"]=rows;
    proof["channels"]=ids;
    return proof;
}

// A complete, identified estimator loss that already emitted zero map members.
inline bool point_local_zero(const YAML::Node &segment,bool mixed=false,bool short_rank=false) {
    const auto s=segment["window_support"];
    if (segment["converged"].as<bool>(true) || segment["retained_samples"].as<int>(-1)!=0)
        return false;
    const auto reason=segment["stopping_reason"].as<std::string>("");
    const bool exhausted=reason=="iteration-limit-not-converged";
    const bool deficient=short_rank && mixed && reason=="requested-basis-rank-unavailable";
    std::set<int> fit;
    int shared=0;
    if (deficient) {
        const auto proof=segment["centered_support"];
        const int rank=segment["rank"].as<int>(0), slots=s["scheduled_slots"].as<int>(0);
        if (!proof || !proof.IsMap() || !proof["identical_masks"].as<bool>(false) ||
            segment["iterations"].as<int>(-1)!=0 || slots<=rank || rank<2 ||
            proof["slots"].as<int>(-1)!=slots ||
            segment["weighted_channels"].as<int>(-1)!=0 || segment["mapped_channels"].as<int>(-1)!=0)
            return false;
        int previous=-1;
        for (const auto &i:proof["first_column_rows"]) {
            const int t=i.as<int>();
            if (t<=previous || t>=slots) return false;
            previous=t;
            ++shared;
        }
        for (const auto &i:proof["channels"]) if (!fit.insert(i.as<int>()).second) return false;
        if (shared<2 || shared>rank || fit.size()<static_cast<std::size_t>(rank)) return false;
    }
    const bool failed_fit=exhausted || deficient;
    if (!failed_fit && reason!="no-detector-with-supported-reference-noise") return false;
    if (mixed && ((segment["mapped_windows"] && segment["mapped_windows"].size()) ||
        segment["mapped_channels"].as<int>(0)!=0 || segment["weighted_channels"].as<int>(0)!=0)) return false;
    const auto entered=s["entered_channels"].as<std::vector<int>>();
    std::set<int> missing(entered.begin(),entered.end());
    if (missing.empty() || missing.size()!=entered.size()) return false;
    for (const auto &row:s["excluded"]) {
        const bool empty=row["reason"].as<std::string>("")=="no-eligible-input" &&
                         row["eligible_samples"].as<int>(-1)==0;
        if ((!empty && !(mixed && failed_fit && point_window_shortage(row,segment))) ||
            !missing.erase(row["channel"].as<int>())) return false;
    }
    if (failed_fit && (!s["unclassified_failures"] || !s["unclassified_failures"].size())) return false;
    for (const auto &row:s["unclassified_failures"]) {
        if (deficient && (row["eligible_samples"].as<int>(-1)!=shared || !fit.erase(row["channel"].as<int>()))) return false;
        if (!failed_fit || row["fit_stopping_reason"].as<std::string>("")!=reason ||
            row["reference_reason"].as<std::string>("")!="available" ||
            row["eligible_samples"].as<int>(0)<=0 || row["remaining_samples"].as<int>(-1)!=0 ||
            row["remaining_reason"].as<std::string>("")!="insufficient-source-free-cleaned-samples" ||
            !row["map_coefficient"] || !row["map_coefficient"].IsNull() || !missing.erase(row["channel"].as<int>())) return false;
    }
    return missing.empty() && fit.empty();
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

inline void apply_point_local_disposition(YAML::Node report,bool mixed=false,bool short_rank=false) {
    const auto segments=static_cast<const YAML::Node &>(report)["segments"];
    if (mixed) report["local_window_policy"]="identified-shortages-v2";
    std::string terminal="pass";
    for (auto window:report["windows"]) {
        const auto status=window["status"].as<std::string>();
        if (status=="pass") continue;
        const auto first=window["common_first"].as<std::int64_t>(), end=window["common_past_last"].as<std::int64_t>();
        pipeline::PointSupportCounts others,whole;
        bool local=false, survivor=false, unknown=false;
        for (auto net:window["networks"]) {
            const auto id=net["network"].as<int>();
            bool dropped=false;
            for (const auto &s:segments) {
                const auto e=s["window_support"];
                if (s["network"].as<int>()!=id || s["scan"].as<int>()!=window["scan"].as<int>() ||
                    e["common_first"].as<std::int64_t>()>first || e["common_past_last"].as<std::int64_t>()<end) continue;
                dropped=point_local_zero(s,mixed,short_rank);
                if (dropped) {
                    net["local_exclusion"]=s["stopping_reason"].as<std::string>();
                    net["zero_weight_entrants"]=e["entered_channels"].size();
                    local=true;
                } else {
                    unknown|=(bool(e["unclassified_failures"]) && e["unclassified_failures"].size()!=0) ||
                             (mixed && s["converged"] && !s["converged"].as<bool>());
                    for (const auto &bin:s["mapped_windows"])
                        if (bin[0].as<std::int64_t>()==first && bin[1].as<std::int64_t>()==end &&
                            bin[2].as<std::uint64_t>()>0) survivor=true;
                }
            }
            const pipeline::PointSupportCounts counts{net["entering"].as<std::uint64_t>(),net["excluded"].as<std::uint64_t>()};
            if (!dropped) others.include(counts);
            // The failed network's entire roster includes its inherited
            // losses and its local exclusions. Count each entrant once.
            whole.include({counts.entering,dropped ? counts.entering : counts.excluded});
        }
        if (local && mixed) {
            window["remaining_entering"]=others.entering;
            window["remaining_excluded"]=others.excluded;
            window["excluded_including_local_networks"]=whole.excluded;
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
