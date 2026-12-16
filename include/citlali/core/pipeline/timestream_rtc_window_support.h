#pragma once

#include <citlali/core/pipeline/timestream_rtc_treatment_outcome.h>
#include <citlali/core/pipeline/timestream_rtc_notch_recovery.h>
#include <citlali/core/utils/sha256.h>

namespace citlali::pipeline {

// The decision is per paired detector and acquisition. Comparisons use the
// producer's physical native runs, actual cadence and existing Welch policy.
inline constexpr char rtc_window_support_policy[] = "per-band-33-percent-v1";
struct RtcSpectrumSupport {
    std::size_t eligible = 0, longest = 0, windows = 0;
    bool insufficient = false;
};

// A missing spectrum is a local support loss only when its retained population
// positively reproduces the estimator's disposition. A damaged grid, a corrupt
// flag or arithmetic failure (including one hidden by an aggregate status) is
// an integrity error for the observation.
inline RtcSpectrumSupport rtc_spectrum_support(const RtcSpectralNetwork &n,
        const RtcNativeSpectrum &s, bool matched, std::size_t native_rows) {
    if (!n.cadence_available || !std::isfinite(n.interval_seconds) || n.interval_seconds<=0 ||
        n.fft_samples!=std::max(RtcInitialSpectralPolicy::minimum_samples,rtc_native_spectral_detail::rounded(4./n.interval_seconds)) ||
        n.minimum_chunk_samples!=std::max(RtcInitialSpectralPolicy::minimum_samples,rtc_native_spectral_detail::rounded(2./n.interval_seconds)) ||
        n.hop_samples!=std::max(std::size_t{1},rtc_native_spectral_detail::rounded(.5*n.fft_samples)) || s.runs.empty())
        throw std::runtime_error("RTC support: invalid native cadence, FFT specification or run inventory");
    const bool grid_expected=n.fft_samples<=native_rows;
    if (grid_expected) {
        if (!std::isfinite(n.window_norm) || n.window_norm<=0 || n.frequency_hz.size()!=n.fft_samples/2+1)
            throw std::runtime_error("RTC support: missing or invalid shared frequency grid");
        for (std::size_t k=0;k<n.frequency_hz.size();++k)
            if (n.frequency_hz[k]!=k/(n.fft_samples*n.interval_seconds))
                throw std::runtime_error("RTC support: inconsistent shared frequency grid");
    } else if (!n.frequency_hz.empty()) throw std::runtime_error("RTC support: unexpected short-acquisition grid");

    RtcSpectrumSupport proof;
    std::size_t i=0, scheduled=0, possible_windows=0;
    TimestreamNativeRow previous=s.runs.front().rows.first;
    for (const auto &run:s.runs) {
        if (!run.rows.present() || run.rows.first!=previous || run.unexpected_nonfinite_samples ||
            run.cause==RtcSpectralRunCause::input_consistency_failure || run.cause==RtcSpectralRunCause::arithmetic_nonfinite)
            throw std::runtime_error("RTC support: inconsistent native run, sample flags or arithmetic");
        const auto length=static_cast<std::size_t>(run.rows.past_last-run.rows.first);
        if (run.admitted_samples>length || run.declared_invalid_samples!=length-run.admitted_samples)
            throw std::runtime_error("RTC support: sample flags do not cover the native run");
        scheduled+=length;
        std::size_t selected=0;
        while (i<s.centering_support.size() && s.centering_support[i].first<run.rows.past_last) {
            const auto span=s.centering_support[i++];
            if (!span.present() || span.first<previous || span.past_last>run.rows.past_last)
                throw std::runtime_error("RTC support: eligible stretch crosses a gap or is unordered");
            const auto count=static_cast<std::size_t>(span.past_last-span.first);
            selected+=count;
            proof.longest=std::max(proof.longest,count);
            if (count>=n.fft_samples) {
                const auto excess=count-n.fft_samples;
                possible_windows+=1+excess/n.hop_samples+(excess%n.hop_samples!=0);
            } else if (count>=n.minimum_chunk_samples) ++possible_windows;
            previous=span.past_last;
        }
        if (selected>run.admitted_samples || (!matched && selected!=run.admitted_samples))
            throw std::runtime_error("RTC support: eligible stretches disagree with producer flags");
        proof.eligible+=selected;
        previous=run.rows.past_last;
    }
    if (scheduled!=native_rows || i!=s.centering_support.size())
        throw std::runtime_error("RTC support: incomplete native run population");
    const bool full=proof.longest>=n.fft_samples;
    proof.windows=full ? possible_windows : 0;
    if (proof.windows!=s.windows.size())
        throw std::runtime_error("RTC support: measured window count differs from eligible stretches");
    if (!proof.eligible || (full && proof.windows<RtcInitialSpectralPolicy::minimum_windows)) {
        if (s.cause!=RtcSpectralCause::insufficient_windows) throw std::runtime_error("RTC support: unexpected missing-window cause");
        proof.insufficient=true;
    } else if (!full) {
        if (s.cause!=RtcSpectralCause::fixed_grid_unavailable) throw std::runtime_error("RTC support: unexpected short-stretch cause");
        proof.insufficient=true;
    } else if (!s.available() || s.psd.size()!=n.frequency_hz.size() ||
               std::any_of(s.psd.begin(),s.psd.end(),[](double v){return !std::isfinite(v);}))
        throw std::runtime_error("RTC support: required spectrum or numerical power unavailable");
    return proof;
}

struct RtcCoordinateSupport {
    std::array<RtcSpectrumSupport,4> spectra; // original, low-pass, matched original, matched low-pass
    bool insufficient() const {
        return std::any_of(spectra.begin(),spectra.end(),[](const auto &s){return s.insufficient;});
    }
};

inline RtcCoordinateSupport rtc_coordinate_support(const RtcTreatmentOutcomeEvidence &outcome,
        TimestreamNetworkId network, std::uint32_t detector, NativeReadoutCoordinate coordinate,
        std::span<const NativeContiguousRun> native_runs) {
    const auto &original=*outcome.original_handle(), &after=*outcome.conditioned_handle();
    if (!after.conditioned_handle()->after_lowpass() || after.grid_policy()!=RtcConditionedSpectralGrid::require_full_stretch ||
        original.grid_policy()!=RtcConditionedSpectralGrid::require_full_stretch)
        throw std::runtime_error("RTC support requires the acquisition's original and final strict-grid evidence");
    const auto &grid=original.network(network);
    const auto rows=grid.input->support().occurrence_count();
    const auto &r=outcome.record(network,detector,coordinate);
    RtcCoordinateSupport result;
    const std::array<const RtcNativeSpectrum*,4> spectra{&original.spectrum(network,detector,coordinate),
        &after.spectrum(network,detector,coordinate),&r.original_matched,&r.conditioned_matched};
    for(std::size_t k=0;k<spectra.size();++k) {
        const auto &s=*spectra[k];
        if (s.network!=network || s.detector!=detector || s.coordinate!=coordinate)
            throw std::runtime_error("RTC support: detector or coordinate binding differs");
        result.spectra[k]=rtc_spectrum_support(k%2 ? after.network(network) : grid,s,k>=2,rows);
    }
    // Compare actual native eligibility at the numerical consumer. Equal
    // counts alone can hide a shifted mask or a stretch bridging a packet gap.
    const auto &input=original.original_spike_handle()->input_handle()->network(network);
    const auto &column=after.conditioned_handle()->column(network,detector);
    const auto &axis=input.occurrence_axis();
    const auto support=grid.input->support();
    if(column.first!=support.first_native_row || column.review_use_admitted.size()!=rows || column.state.size()!=rows ||
       axis.first_native_row()!=support.first_native_row || axis.past_last_native_row()!=support.past_last_native_row)
        throw std::runtime_error("RTC support: changed native occurrence grid");
    for(const auto *s:spectra) {
        if(native_runs.size()!=s->runs.size()) throw std::runtime_error("RTC support: changed native run count");
        for(std::size_t i=0;i<native_runs.size();++i)
            if(native_runs[i].first_native_row!=s->runs[i].rows.first ||
               native_runs[i].past_last_native_row!=s->runs[i].rows.past_last)
                throw std::runtime_error("RTC support: changed native run boundaries");
    }
    if(r.original_matched.centering_support!=r.common_support || r.conditioned_matched.centering_support!=r.common_support)
        throw std::runtime_error("RTC support: matched x/r support differs from its intersection");
    std::array<std::size_t,3> cursor{};
    for(auto row=support.first_native_row;row<support.past_last_native_row;++row) {
        const auto i=static_cast<std::size_t>(row-column.first);
        const bool before=input.state(coordinate,row,detector).valid();
        const bool conditioned=column.review_use_admitted[i] && (column.state[i] & (1u<<static_cast<unsigned>(coordinate)));
        const std::array expected{before,conditioned,before && conditioned};
        for(std::size_t k=0;k<expected.size();++k) {
            const auto &spans=spectra[k]->centering_support;
            while(cursor[k]<spans.size() && spans[cursor[k]].past_last<=row) ++cursor[k];
            const bool measured=cursor[k]<spans.size() && spans[cursor[k]].first<=row;
            if(expected[k]!=measured) throw std::runtime_error("RTC support: measured stretches disagree with native sample flags");
        }
    }
    const auto &p=result.spectra;
    if(p[0].eligible!=r.original_eligible_samples || p[1].eligible!=r.conditioned_eligible_samples ||
        p[2].eligible!=r.common_eligible_samples || p[3].eligible!=r.common_eligible_samples ||
        r.cause!=(p[0].insufficient || p[1].insufficient ? RtcTreatmentOutcomeCause::input_evidence_unavailable :
                 p[2].insufficient || p[3].insufficient ? RtcTreatmentOutcomeCause::matched_evidence_unavailable :
                 RtcTreatmentOutcomeCause::available))
        throw std::runtime_error("RTC support: matched population, arithmetic or outcome is inconsistent");
    return result;
}

// A compact witness survives a fresh read of exactly the same observation.
// Only a genuine pre-exclusion numerical realization can mint one. Retaining
// the source RTC arrays here would keep every provisional network in memory.
class RtcScreenedWindowExclusion {
public:
    static RtcScreenedWindowExclusion consider(const RtcTreatmentOutcomeEvidence &outcome,
            TimestreamNetworkId nw, std::uint32_t d, bool prior_tune_invalid) {
        const auto &view=*outcome.original_handle()->original_spike_handle()->input_handle();
        const auto &net=view.network(nw);
        const auto &source=*outcome.conditioned_handle()->conditioned_handle()->column(nw,d).source;
        const auto &plan=*source.plan_handle();
        if(plan.domain().reject || !plan.domain().rejected_physical_runs.empty() || source.injection_identity()!="none")
            throw std::invalid_argument("RTC cannot obtain support evidence from a forced exclusion or an injection");
        const auto runs=net.occurrence_axis().contiguous_runs();
        bool insufficient=false;
        for(auto c:{NativeReadoutCoordinate::x,NativeReadoutCoordinate::r}) {
            const auto proof=rtc_coordinate_support(outcome,nw,d,c,runs);
            insufficient|=proof.insufficient();
            if(prior_tune_invalid && proof.spectra[0].eligible)
                throw std::invalid_argument("RTC rejected tune has available original measurements");
        }
        if(!insufficient) throw std::invalid_argument("RTC cannot exclude a detector with adequate support");
        const auto &spec=plan.assessment_handle()->candidate_handle()->specification();
        return {view.parent_handle()->scope(),nw,d,net.detector(d),net.mapping_authority().paired_xr_record_id,
                fingerprint(net,d),plan.domain().identity,spec.lowpass_identity,spec.centered_lowpass,
                spec.centered_notch,spec.factor,prior_tune_invalid};
    }
    bool prior_ineligible() const noexcept {return prior_;}
    void require_same_target(const NativePairedReadoutView &view, const RtcNotchRecoveryPlan &plan) const {
        const auto &candidate=*plan.assessment_handle()->candidate_handle();
        const auto &spec=candidate.specification();
        if(candidate.network()!=nw_ || candidate.detector()!=d_ || view.parent_handle()->scope()!=scope_)
            throw std::invalid_argument("RTC frozen proof observation or detector differs");
        const auto &net=view.network(nw_);
        const auto &binding=net.detector(d_);
        if(parent_!=net.mapping_authority().paired_xr_record_id || binding.detector_occurrence_id!=detector_.detector_occurrence_id ||
           binding.detector_association_record_id!=detector_.detector_association_record_id ||
           binding.tone_or_channel_id!=detector_.tone_or_channel_id || fingerprint(net,d_)!=samples_ ||
           plan.domain().identity!=domain_ || spec.lowpass_identity!=lowpass_identity_ || spec.factor!=factor_ ||
           spec.centered_lowpass!=lowpass_ || spec.centered_notch!=notch_)
            throw std::invalid_argument("RTC frozen proof input, numerical controls or native occurrences differ");
    }
private:
    RtcScreenedWindowExclusion(NativeObservationScope scope,TimestreamNetworkId nw,std::uint32_t d,
            NativeReadoutDetectorBinding detector,std::string parent,std::string samples,std::string domain,
            std::string lowpass_identity,std::vector<double> lowpass,std::vector<double> notch,std::size_t factor,bool prior)
        : scope_(scope),nw_(nw),d_(d),detector_(std::move(detector)),parent_(std::move(parent)),samples_(std::move(samples)),
          domain_(std::move(domain)),lowpass_identity_(std::move(lowpass_identity)),lowpass_(std::move(lowpass)),
          notch_(std::move(notch)),factor_(factor),prior_(prior) {}
    static std::string fingerprint(const NativePairedReadoutNetwork &net,std::uint32_t d) {
        utils::Sha256 digest;
        const auto add=[&](auto v){digest.update(reinterpret_cast<const std::uint8_t*>(&v),sizeof(v));};
        const auto &axis=net.occurrence_axis();
        for(auto row=axis.first_native_row();row<axis.past_last_native_row();++row) {
            const auto &o=axis.occurrence(row);
            add(row);add(axis.packet_counter(row));add(axis.native_identity(row).reconstructed_time_unix_sec());
            add(o.parent_readout_occurrence_key);add(o.paired_xr_occurrence_key);
            add(o.integration_support.begin_unix_sec);add(o.integration_support.end_unix_sec);
            for(auto c:{NativeReadoutCoordinate::x,NativeReadoutCoordinate::r}) {
                add(net.value(c,row,d));add(net.state(c,row,d).causes());
            }
        }
        return digest.finish();
    }
    NativeObservationScope scope_;
    TimestreamNetworkId nw_;
    std::uint32_t d_;
    NativeReadoutDetectorBinding detector_;
    std::string parent_,samples_,domain_,lowpass_identity_;
    std::vector<double> lowpass_,notch_;
    std::size_t factor_;
    bool prior_;
};
}
