#pragma once
#include <citlali/core/pipeline/timestream_cal_pipeline.h>
#include <array>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace citlali::pipeline {

struct PointSupportCounts {
    std::uint64_t entering=0, excluded=0;
    void include(const PointSupportCounts &other) {
        if (other.excluded>other.entering || other.entering>std::numeric_limits<std::uint64_t>::max()-entering)
            throw std::invalid_argument("POINT/SCIENCE invalid support counts");
        entering+=other.entering;excluded+=other.excluded;
    }
};
enum class BandWindowDecision { proceed, stop_fraction, unavailable, unclassified, unrequested };

inline BandWindowDecision band_window_decision(PointSupportCounts counts) {
    if (counts.excluded>counts.entering) throw std::invalid_argument("excluded count exceeds entering roster");
    if (counts.entering==0) return BandWindowDecision::unavailable;
    // Exact 100 * excluded > 33 * entering, including the boundary at 33%.
    const auto allowed=(counts.entering/100)*33+(counts.entering%100)*33/100;
    return counts.excluded>allowed ? BandWindowDecision::stop_fraction : BandWindowDecision::proceed;
}

enum class AcquisitionDetectorState { prior_ineligible, support_excluded, retained };
struct AcquisitionDetectorDecision {
    int channel;
    std::string occurrence;
    AcquisitionDetectorState state;
};
struct AcquisitionSupportNetwork {
    int network, band;
    PointSupportCounts counts;
};
inline AcquisitionSupportNetwork acquisition_network_population(int network,int band,
        const std::vector<AcquisitionDetectorDecision> &roster) {
    AcquisitionSupportNetwork n{network,band,{}};
    std::set<int> channels;
    std::set<std::string> identities;
    for (const auto &d:roster) {
        if (d.channel<0 || !channels.insert(d.channel).second ||
            d.occurrence.empty() || !identities.insert(d.occurrence).second)
            throw std::invalid_argument("RTC support duplicate or missing detector identity");
        switch (d.state) {
            case AcquisitionDetectorState::prior_ineligible:break;
            case AcquisitionDetectorState::support_excluded:n.counts.include({1,1});break;
            case AcquisitionDetectorState::retained:n.counts.include({1,0});break;
            default:throw std::invalid_argument("unknown RTC support state");
        }
    }
    return n;
}
struct AcquisitionSupportBand {
    PointSupportCounts counts;
    BandWindowDecision decision=BandWindowDecision::unavailable;
};
inline std::array<AcquisitionSupportBand,3> acquisition_support_decisions(
        const std::vector<AcquisitionSupportNetwork> &networks) {
    std::array<AcquisitionSupportBand,3> bands;
    std::set<int> seen;
    for (const auto &n:networks) {
        if (n.network<0 || n.network>12 || !seen.insert(n.network).second ||
            n.band!=(n.network<7 ? 0 : n.network<11 ? 1 : 2))
            throw std::invalid_argument("RTC support network/band identity invalid");
        bands[n.band].counts.include(n.counts);
    }
    for (auto &band:bands) band.decision=band_window_decision(band.counts);
    return bands;
}

using PointSupportSpan=std::pair<std::int64_t,std::int64_t>;
struct PointBandSupportNetwork {
    int network;
    std::vector<int> entered, inherited;
    std::string rtc_sha;
    std::map<std::int64_t,PointSupportSpan> scans;
    double grid_epoch, grid_tolerance;
};
struct PointSegmentSupport {
    int network;
    std::int64_t scan;
    PointSupportSpan span;
    std::vector<int> entered, excluded;
    bool unclassified_failure;
};
enum class PointMeasurementScope { native_segment, whole_scan_unmapped, outside_segments };
struct PointNetworkMeasurement {
    int network;
    PointMeasurementScope scope;
    PointSupportCounts counts;
};
struct PointBandMeasurement {
    std::int64_t scan;
    PointSupportSpan span;
    std::vector<PointNetworkMeasurement> networks;
    PointSupportCounts counts;
    BandWindowDecision decision=BandWindowDecision::unrequested;
};
struct PointBandAssessment {
    std::vector<PointBandMeasurement> windows;
    BandWindowDecision decision=BandWindowDecision::proceed;
};

// Each decision belongs to the network's native physical segment. Cross-network
// counts are evaluated on the union of decision boundaries, without resampling
// signals. A packet-only hole is distinct from a wholly missing requested scan.
inline PointBandAssessment point_band_measurements(const std::vector<PointBandSupportNetwork> &networks,
                                                    const std::vector<PointSegmentSupport> &segments) {
    auto check=[](bool ok,const char *why) {if (!ok) throw std::runtime_error(why);};
    check(!networks.empty(),"PTC band network roster absent");
    const auto &first=networks.front();
    std::map<int,std::set<int>> entered;
    std::map<std::pair<int,std::int64_t>,std::vector<const PointSegmentSupport*>> local;
    for (const auto &n:networks) {
        check(n.scans==first.scans && n.grid_epoch==first.grid_epoch && n.grid_tolerance==first.grid_tolerance,
              "PTC support common scan windows differ across networks");
        check(entered.emplace(n.network,std::set<int>(n.entered.begin(),n.entered.end())).second &&
              entered.at(n.network).size()==n.entered.size(),"PTC support network or entered channel repeated");
        std::set<int> all=entered.at(n.network);
        for (auto ch:n.inherited) check(all.insert(ch).second,"PTC inherited support channel repeated");
    }
    for (const auto &s:segments) {
        const auto &roster=entered.at(s.network);
        check(roster==std::set<int>(s.entered.begin(),s.entered.end()) && s.entered.size()==roster.size(),
              "PTC support segment roster differs");
        std::set<int> lost;
        for (auto ch:s.excluded)
            check(roster.contains(ch) && lost.insert(ch).second,"PTC local support loss foreign or repeated");
        const auto extent=first.scans.at(s.scan);
        auto &records=local[{s.network,s.scan}];
        check(s.span.first>=extent.first && s.span.second<=extent.second && s.span.first<s.span.second &&
              (records.empty() || records.back()->span.second<=s.span.first),"PTC invalid native support spans");
        records.push_back(&s);
    }
    PointBandAssessment result;
    bool measured=false;
    for (const auto &[scan,extent]:first.scans) {
        check(extent.first>=0 && extent.first<extent.second,"PTC invalid required scan");
        std::set<std::int64_t> boundaries{extent.first,extent.second};
        for (const auto &n:networks) for (const auto *s:local[{n.network,scan}]) {
            boundaries.insert(s->span.first);boundaries.insert(s->span.second);
        }
        for (auto b=boundaries.begin(),end=std::prev(boundaries.end()); b!=end; ++b) {
            PointBandMeasurement w{scan,{*b,*std::next(b)},{},{}};
            bool requested=false, unclassified=false;
            for (const auto &n:networks) {
                const auto &records=local[{n.network,scan}];
                const PointSegmentSupport *active=nullptr;
                for (const auto *s:records) if (s->span.first<=*b && *b<s->span.second) {active=s;break;}
                PointNetworkMeasurement net{n.network,PointMeasurementScope::outside_segments,{}};
                if (active || records.empty()) {
                    requested=true;
                    net.scope=active ? PointMeasurementScope::native_segment : PointMeasurementScope::whole_scan_unmapped;
                    net.counts.entering=n.entered.size()+n.inherited.size();
                    net.counts.excluded=n.inherited.size()+(active ? active->excluded.size() : n.entered.size());
                }
                if (active && active->unclassified_failure) unclassified=true;
                w.networks.push_back(net);
                w.counts.include(net.counts);
            }
            if (requested) {
                measured=true;
                w.decision=unclassified ? BandWindowDecision::unclassified : band_window_decision(w.counts);
                if (w.decision!=BandWindowDecision::proceed &&
                    (result.decision==BandWindowDecision::proceed || unclassified)) result.decision=w.decision;
            }
            result.windows.push_back(std::move(w));
        }
    }
    check(measured,"PTC band has no declared physical windows");
    return result;
}

// With no usable CAL science samples, identify whether the detector had a
// calibration and at least one opportunity blocked solely by readout support.
// Independent calibration/pointing causes remain prior limitations. An
// arithmetic error is never a detector-count exemption.
inline bool point_cal_support_shortage(const std::vector<std::uint16_t> &causes,
                                       const std::vector<std::int64_t> &science_blocks) {
    if (causes.size()!=science_blocks.size() || causes.empty())
        throw std::runtime_error("PTC CAL support domain differs");
    bool saw_science=false, has_readout_loss=false, has_signal=false, any_calibratable=false;
    constexpr auto readout=cal_rtc_unavailable|cal_direct_replacement_or_exclusion;
    constexpr auto prior=cal_invalid_factor|cal_outside_supported_calibration|
                         cal_invalid_atmosphere|cal_pointing_unavailable;
    for (std::size_t t=0;t<causes.size();++t) {
        const auto cause=causes[t];
        if (cause & ~(readout|prior|cal_numeric_failure))
            throw std::runtime_error("PTC unknown CAL support cause");
        any_calibratable|=!(cause & cal_invalid_factor);
        if (science_blocks[t]<0) continue;
        saw_science=true;
        if (cause & cal_numeric_failure) throw std::runtime_error("PTC CAL arithmetic failure in science window");
        has_signal|=cause==cal_available;
        has_readout_loss|=(cause & readout) && !(cause & prior);
    }
    return !has_signal && (saw_science ? has_readout_loss : any_calibratable);
}

} // namespace citlali::pipeline
