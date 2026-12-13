#pragma once
#include <citlali/core/pipeline/point_window_support.h>
#include <yaml-cpp/yaml.h>
#include <cstdint>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace citlali::cli::detail {

// Keep the qualified rule local to ordinary 2 mm POINT. Neither an
// environment switch nor an aperture audit is required to enable it.
struct PointPartialWindowScope {
    bool window_support, science;
    std::string_view band;
    bool comparison, injected;
    int map_network;

    constexpr bool enabled() const {
        return window_support && !science && band=="a2000" &&
               !comparison && !injected && map_network<0;
    }
};

inline constexpr char point_partial_window_policy[]="converged-no-input-v1";

// Evaluate a completed, validated band report after zero-output
// recovery. Never split a native estimator segment at an ambiguous boundary.
inline std::optional<std::size_t> point_partial_candidate(
        const YAML::Node &segments, const YAML::Node &window) {
    using namespace pipeline;
    if (window["status"].as<std::string>()!="stop-loss-fraction") return {};
    const auto first=window["common_first"].as<std::int64_t>();
    const auto end=window["common_past_last"].as<std::int64_t>();
    std::optional<std::size_t> candidate;
    PointSupportCounts remaining;
    bool survivor=false;
    for (const auto &net:window["networks"]) {
        const auto nw=net["network"].as<int>();
        const PointSupportCounts counts{net["entering"].as<std::uint64_t>(),net["excluded"].as<std::uint64_t>()};
        if (!counts.entering) continue;
        if (net["scope"].as<std::string>()!="native-estimator-segment") return {};
        bool found=false;
        for (std::size_t i=0;i<segments.size();++i) {
            const auto s=segments[i];
            if (s["network"].as<int>()!=nw || s["scan"].as<int>()!=window["scan"].as<int>()) continue;
            const auto e=s["window_support"];
            const auto lo=e["common_first"].as<std::int64_t>(), hi=e["common_past_last"].as<std::int64_t>();
            if (lo>first || hi<end) continue;
            if (found || !s["converged"].as<bool>(false) ||
                (e["unclassified_failures"] && e["unclassified_failures"].size())) return {};
            found=true;
            bool mapped=false;
            if (s["mapped_windows"]) for (const auto &bin:s["mapped_windows"])
                if (bin[0].as<std::int64_t>()==first && bin[1].as<std::int64_t>()==end &&
                    bin[2].as<std::uint64_t>()>0) mapped=true;

            const auto entered=e["entered_channels"].size(), lost=e["excluded"].size();
            if (entered>counts.entering || lost>entered || counts.entering-entered+lost!=counts.excluded)
                throw std::runtime_error("POINT partial-window roster mismatch");
            // Only new losses can trigger exclusion. Inherited losses still
            // count in the original band and surviving-band decisions.
            if (band_window_decision({entered,lost})!=BandWindowDecision::stop_fraction) {
                remaining.include(counts);
                survivor|=mapped;
                continue;
            }
            if (candidate || !mapped || s["mapped_windows"].size()!=1 || lo!=first || hi!=end || lost==entered ||
                !s["retained_samples"].as<std::uint64_t>(0)) return {};
            for (const auto &loss:e["excluded"])
                if (loss["reason"].as<std::string>("")!="no-eligible-input" ||
                    loss["eligible_samples"].as<int>(-1)!=0) return {};
            candidate=i;
        }
        if (!found) return {};
    }
    if (!survivor || band_window_decision(remaining)!=BandWindowDecision::proceed) return {};
    return candidate;
}

// Report-only mode leaves every support decision unchanged.
// The caller omits the returned projections
// before it constructs the forward operator or counts contributing detectors.
inline std::set<std::size_t> plan_point_partial_windows(YAML::Node report,bool apply) {
    std::set<std::size_t> omit;
    if (report["status"].as<std::string>()!="stop-loss-fraction") return omit;
    bool resolved=true;
    for (auto window:report["windows"]) {
        if (window["status"].as<std::string>()=="pass") continue;
        const auto index=point_partial_candidate(report["segments"],window);
        if (!index) { resolved=false; continue; }
        auto segment=report["segments"][*index];
        const int nw=segment["network"].as<int>();
        window["partial_candidate_network"]=nw;
        if (!apply) continue;
        if (!omit.insert(*index).second) throw std::runtime_error("Repeated POINT segment exclusion");
        window["historical_status"]="stop-loss-fraction";
        window["status"]="pass";
        window["disposition"]="continue-with-partial-network-window-excluded";
        for (auto net:window["networks"]) if (net["network"].as<int>()==nw) {
            net["local_exclusion"]="partial-no-eligible-input";
            net["additional_excluded"]=net["entering"].as<std::uint64_t>()-net["excluded"].as<std::uint64_t>();
        }
        segment["excluded_projection"]=true;
        segment["omitted_members"]=segment["mapped_windows"][0][2].as<std::uint64_t>();
        segment["mapped_windows"][0][2]=0;
        if (segment["source_coverage"]) {
            auto c=segment["source_coverage"];
            c["omitted_core"]=c["mapped_core"].as<std::uint64_t>();
            c["omitted_weight"]=c["map_weight"].as<double>();
            c["mapped_core"]=0;
            c["map_weight"]=0.;
        }
    }
    if (apply && resolved && !omit.empty()) report["status"]="pass";
    return omit;
}

struct PointSegmentRange {
    std::size_t first, end;
    std::vector<bool> contributed;
};

// Only the ordinary weighted POINT map uses this compaction. One
// projected signal value per member, in projection order, with no injections.
template<class Member>
inline void omit_point_segments(const std::vector<PointSegmentRange> &ranges,
        const std::set<std::size_t> &omit,std::vector<double> &values,std::vector<Member> &members) {
    if (omit.empty()) return;
    if (values.size()!=members.size() || *omit.rbegin()>=ranges.size())
        throw std::runtime_error("POINT projected sample domain differs");
    std::size_t next=0,out=0;
    for (std::size_t i=0;i<ranges.size();++i) {
        const auto &r=ranges[i];
        if (r.first!=next || r.end<r.first || r.end>values.size())
            throw std::runtime_error("POINT sample range mismatch");
        next=r.end;
        if (omit.contains(i)) continue;
        for (auto j=r.first;j<r.end;++j,++out) {
            if (members[j].input_row!=j) throw std::runtime_error("POINT projection order differs");
            if (out==j) continue;
            values[out]=values[j];
            members[out]=members[j];
            members[out].input_row=out;
        }
    }
    if (next!=values.size()) throw std::runtime_error("POINT projected samples not accounted for");
    values.resize(out);
    members.resize(out);
}
} // namespace citlali::cli::detail
