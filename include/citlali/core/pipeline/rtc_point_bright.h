#pragma once
#include <citlali/core/pipeline/source_disks.h>
#include <citlali/core/pipeline/ast_rtc_coordinates.h>
#include <citlali/core/pipeline/rtc_point_bright_plan.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <vector>

namespace citlali::pipeline::point_bright {
// Index by original occurrence, including holes. No compression of elapsed time.
// The consumer below requires one physical run, valid paired values and real
// support. A sample outside the measured track can never acquire protection.
struct Schedule {
    TimestreamNativeRow first=0, end=0;
    std::optional<AstRtcScheduleEvaluation> sky;
    bool has(TimestreamNativeRow row) const { return first<=row && row<end; }
};
inline Schedule schedule(const RawTelescopeTrajectory &trajectory,const NativePointingOffsetModel &offset,
        TimestreamNativeRow first,TimestreamNativeRow end,auto time_at) {
    auto lo=trajectory.support_start_unix_sec(),hi=trajectory.support_end_unix_sec();
    if(offset.source_value_count()==2) {
        lo=std::max(lo,offset.support_times_unix_sec()[0]);
        hi=std::min(hi,offset.support_times_unix_sec()[1]);
    }
    while(first<end && time_at(first)<lo)++first;
    while(first<end && time_at(end-1)>hi)--end;
    Schedule out{first,end,{}};
    if(first<end) {
        Eigen::VectorXd t(end-first);
        for(auto i=first;i<end;++i)t[i-first]=time_at(i);
        out.sky=evaluate_ast_source_offset_schedule(trajectory,offset,t);
    }
    return out;
}

struct Sample { double time, az, el, x, r; }; // UTC seconds, arcsec relative to target, native x and r
inline bool inside(const Sample &p,double radius) {
    return std::isfinite(p.az) && std::isfinite(p.el) &&
           !SourceDisks::tangent_arcseconds(radius).source_free(p.az,p.el);
}

// Compare the measured pulse against a beam carried along the observed
// two-dimensional path. Endpoints estimate a local linear background.
// Permit either response sign. Never subtract or replace a science sample.
inline bool resembles_crossing(const std::vector<Sample> &p,double fwhm,
        double x_noise,double r_noise,std::size_t start,std::size_t end) {
    if(p.size()<5 || !(x_noise>0 && r_noise>0 && fwhm>0) || start>=end || end>p.size())return false;
    const auto &a=p.front(),&b=p.back();
    std::vector<std::array<double,2>> y;
    double xx=0,rr=0;
    std::size_t peak=0;
    for(std::size_t j=0;j<p.size();++j) {
        const auto &s=p[j];
        if(!std::isfinite(s.x) || !std::isfinite(s.r) || !std::isfinite(s.time) ||
           !std::isfinite(s.az) || !std::isfinite(s.el) ||
           (j && !(s.time>p[j-1].time)) || !(b.time>a.time))return false;
        const double u=(s.time-a.time)/(b.time-a.time);
        y.push_back({s.x-std::lerp(a.x,b.x,u),s.r-std::lerp(a.r,b.r,u)});
        xx+=y[j][0]*y[j][0];rr+=y[j][1]*y[j][1];
        if(std::abs(y[j][0])>std::abs(y[peak][0]))peak=j;
    }
    if(!std::isfinite(xx) || !std::isfinite(rr) || peak<start || peak>=end || peak<2 || peak+2>=p.size() ||
       !(std::abs(y[peak][0])>=5*x_noise))return false;
    const auto distance=[&](const Sample &s){return std::hypot(s.az-p[peak].az,s.el-p[peak].el);};
    if(distance(a)<0.65*fwhm || distance(b)<0.65*fwhm)return false;
    // A single isolated sample must not qualify merely because the slew is fast.
    if(y[peak-1][0]/y[peak][0]<0.2 || y[peak+1][0]/y[peak][0]<0.2)return false;
    for(double scale:{0.8,1.,1.3,1.6}) {
        const auto g=[&](const Sample &s) {
            double u=distance(s)/(fwhm*scale);return std::exp(-2.772588722239781*u*u);
        };
        double gg=0,gx=0,gr=0;
        const auto left=g(a),right=g(b);
        for(std::size_t j=0;j<p.size();++j) {
            const double z=g(p[j])-std::lerp(left,right,(p[j].time-a.time)/(b.time-a.time));
            gg+=z*z;gx+=z*y[j][0];gr+=z*y[j][1];
        }
        if(gg>0 && gx*gx>=0.75*xx*gg &&
           (rr<=p.size()*9*r_noise*r_noise || gr*gr>=0.60*rr*gg))return true;
    }
    return false;
}

// Each index binds to an existing event, after the unmodified jump and
// screening decisions. Only the provisional natural-event veto can change.
inline Plan consider(Arm arm,const RtcTransientExclusionPlan &exclusions,
        const RtcEventAssessmentEvidence &events,TimestreamNetworkId nw,
        const Schedule &track,const std::vector<std::pair<double,double>> &geometry,
        double radius,double beam,const std::vector<RtcEventRange> &outside) {
    const auto &spikes=*events.spike_handle();
    const auto &net=spikes.input_handle()->network(nw);
    const auto &axis=net.occurrence_axis();
    Plan out{arm,&exclusions,nw,{}};
    Eigen::Matrix<double,Eigen::Dynamic,2> xy;
    std::optional<std::uint32_t> previous;
    for(const auto &e:events.events()) {
        if(e.network!=nw)throw std::invalid_argument("POINT event on another network");
        const auto d=e.detector;
        const auto [x,y]=geometry.at(d);
        if(!track.sky || !std::isfinite(x) || !std::isfinite(y) || e.candidates.empty()) {
            out.decisions.push_back(Reason::unknown);continue;
        }
        if(!previous || *previous!=d) {
            xy=track.sky->detector_tangent_deg(x,y)*3600.;
            previous=d;
        }
        const auto sample=[&](auto row) {
            return Sample{axis.native_identity(row).reconstructed_time_unix_sec(),
                xy(row-track.first,0),xy(row-track.first,1),
                net.value(NativeReadoutCoordinate::x,row,d),net.value(NativeReadoutCoordinate::r,row,d)};
        };
        const auto valid=[&](auto row) {
            return track.has(row) && !rtc_event_assessment_detail::contains(outside,row) &&
                net.state(NativeReadoutCoordinate::x,row,d).valid() &&
                net.state(NativeReadoutCoordinate::r,row,d).valid() && !exclusions.excludes(nw,row,d);
        };
        auto first=e.trial_exclusion.first,last=e.trial_exclusion.past_last;
        bool supported=true,near=true;
        for(auto index:e.candidates) {
            const auto &seed=spikes.candidates()[index];
            for(auto row:{seed.earlier_row,seed.later_row}) {
                first=std::min(first,row);last=std::max(last,row+1);
                if(!valid(row))supported=false;
                else near &= inside(sample(row),radius);
            }
        }
        if(!near || !supported) {
            out.decisions.push_back(near?Reason::incomplete:Reason::outside);continue;
        }
        for(const auto &c:e.recovery)if(c.affected.present()) {
            first=std::min(first,c.affected.first);last=std::max(last,c.affected.past_last);
        }
        const auto run=rtc_event_assessment_detail::run_for(axis,first);
        supported=last<=run.past_last;
        for(auto i=first;supported && i<last;++i)supported=valid(i) && inside(sample(i),radius);
        if(!supported) {out.decisions.push_back(Reason::incomplete);continue;}
        // Extend only for evaluating the optical shape, never across a gap.
        auto l=first,h=last;
        const auto sep=[&](auto i,auto j){return std::hypot(xy(i-track.first,0)-xy(j-track.first,0),
                                                          xy(i-track.first,1)-xy(j-track.first,1));};
        while(l>run.first && valid(l-1) && sep(l,first)<beam && sample(first).time-sample(l).time<0.25)--l;
        while(h<run.past_last && valid(h) && sep(h-1,last-1)<beam && sample(h-1).time-sample(last-1).time<0.25)++h;
        std::vector<Sample> p;
        for(auto i=l;i<h;++i)p.push_back(sample(i));
        const auto &noise=spikes.blocks()[spikes.candidates()[e.seed].noise_block_index].coordinates;
        const bool optical=resembles_crossing(p,beam,noise[0].scale,noise[1].scale,first-l,last-l);
        out.decisions.push_back(optical?Reason::optical:Reason::spatial_only);
    }
    return out;
}
} // namespace citlali::pipeline::point_bright
