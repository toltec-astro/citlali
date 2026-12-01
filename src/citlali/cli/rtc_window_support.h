#pragma once

#include <citlali/core/pipeline/timestream_rtc_window_support.h>
#include <yaml-cpp/yaml.h>
#include <map>

namespace citlali::cli::detail {

struct RtcWindowSupportPass {
    bool frozen=false, stable=false, final_run=false;
    std::size_t rounds=0;
    std::vector<bool> excluded;
    YAML::Node receipt;
    std::map<std::pair<pipeline::TimestreamNetworkId,std::uint32_t>,pipeline::RtcScreenedWindowExclusion> proofs;

    // Keep the proof from the first trial in which a member had the use
    // available; a forced-empty repeat cannot replace that evidence.
    void record(std::size_t detector, YAML::Node row, YAML::Node &new_channels) {
        const auto state=row["state"].as<std::string>();
        if(excluded.at(detector)) {
            if(state!="support_excluded") throw std::runtime_error("RTC support: frozen exclusion regained numerical support");
            return;
        }
        if(state=="support_excluded") {
            if(final_run) throw std::runtime_error("RTC support: unchanged frozen inputs gave different membership");
            new_channels.push_back(row["channel"].as<int>());
            row["exclusion_round"]=rounds+1;
            excluded[detector]=true;
        }
        if(!frozen) receipt["roster"].push_back(row);
        else if(state=="support_excluded") receipt["roster"][detector]=row;
    }
    void finish_screen(const YAML::Node &new_channels) {
        YAML::Node wave;wave["round"]=++rounds;wave["newly_excluded_channels"]=new_channels;
        receipt["screening_rounds"].push_back(wave);
        stable=new_channels.size()==0;frozen=true;
        if(stable) receipt["roster_state"]="stable";
    }
};

inline YAML::Node rtc_window_support_row(const pipeline::RtcTreatmentOutcomeEvidence &outcome,
        int network, std::uint32_t detector, int channel, const std::string &occurrence, bool tune_valid,
        std::span<const pipeline::NativeContiguousRun> native_runs) {
    YAML::Node row;
    row["channel"]=channel;row["detector_occurrence"]=occurrence;
    bool insufficient=false;
    for (const auto coord:{pipeline::NativeReadoutCoordinate::x,pipeline::NativeReadoutCoordinate::r}) {
        const auto proof=pipeline::rtc_coordinate_support(outcome,network,detector,coord,native_runs);
        if (!tune_valid && proof.spectra[0].eligible)
            throw std::runtime_error("RTC support: independently rejected tune retained valid input");
        insufficient|=proof.insufficient();
        if (!proof.insufficient() || !tune_valid) continue;
        auto item=row["support"][coord==pipeline::NativeReadoutCoordinate::x ? "x" : "r"];
        constexpr std::array<const char*,4> names{"original","lowpass","original_matched","lowpass_matched"};
        for (std::size_t k=0;k<names.size();++k) {
            const auto &s=proof.spectra[k];
            auto facts=item[names[k]];
            facts["eligible_samples"]=s.eligible;
            facts["longest_contiguous_samples"]=s.longest;
            facts["windows"]=s.windows;
            facts["insufficient"]=s.insufficient;
        }
    }
    row["state"]=!tune_valid ? "prior_ineligible" : insufficient ? "support_excluded" : "retained";
    if (!tune_valid) row["reason"]="rejected_tune";
    else if (insufficient) row["reason"]="insufficient_native_spectral_support";
    return row;
}

} // namespace citlali::cli::detail
