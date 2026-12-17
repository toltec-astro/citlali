#pragma once
#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace timestream {
/// Fill only rejected samples, using the despiker's baseline + correlated
/// network signal + residual noise construction. The science mask is immutable.
/// Endpoint gaps use a constant baseline; an entirely missing channel remains
/// zero and excluded. Random state is local and reproducible across scheduling.
template<class Data, class Flags, class Response, class AptFlags>
void fill_gaps(Data &data, const Flags &flags, const Response &response,
               const AptFlags &apt_flags, std::uint64_t seed=0) {
    const Eigen::MatrixXd source=data;
    const auto n=data.rows(), nd=data.cols();
    for(Eigen::Index c=0;c<nd;++c) {
        std::vector<Eigen::Index> good;
        for(Eigen::Index t=0;t<n;++t)
            if(!flags(t,c) && std::isfinite(source(t,c))) good.push_back(t);
        if(apt_flags(c)!=0 || good.size()<2) {
            for(Eigen::Index t=0;t<n;++t) if(flags(t,c)) data(t,c)=0.;
            continue;
        }
        std::vector<double> differences;
        for(std::size_t j=1;j<good.size();++j)
            if(good[j]==good[j-1]+1)
                differences.push_back(std::abs(source(good[j],c)-source(good[j-1],c)));
        double sigma=0.;
        if(!differences.empty()) {
            auto mid=differences.begin()+differences.size()/2;
            std::nth_element(differences.begin(),mid,differences.end());
            sigma=*mid/(.6744897501960817*std::sqrt(2.));
        }
        std::mt19937_64 rng(seed+0x9e3779b97f4a7c15ULL*(c+1));
        std::normal_distribution<double> noise(0.,1.);
        const double rc=std::isfinite(response(c)) && response(c)!=0 ? response(c) : 1.;
        Eigen::Index t=0;
        while(t<n) {
            if(!flags(t,c)) {++t; continue;}
            const auto begin=t;
            while(t<n && flags(t,c)) ++t;
            const auto end=t;
            const auto left=begin>0 ? begin-1 : good.front();
            const auto right=end<n ? end : good.back();
            for(auto s=begin;s<end;++s) {
                const double f=left==right ? 0. : std::clamp(double(s-left)/(right-left),0.,1.);
                const double baseline=(1-f)*source(left,c)+f*source(right,c);
                double common=0.; int count=0;
                for(Eigen::Index d=0;d<nd;++d) {
                    if(d==c || apt_flags(d)!=0 || flags(s,d) || flags(left,d) || flags(right,d)) continue;
                    const double rd=std::isfinite(response(d)) && response(d)!=0 ? response(d) : 1.;
                    common+=(source(s,d)-(1-f)*source(left,d)-f*source(right,d))*rc/rd;
                    ++count;
                }
                data(s,c)=baseline+(count ? common/count : 0.)+sigma*noise(rng);
            }
        }
    }
}

/// Every filter output touched by a rejected input remains rejected for maps.
template<class Flags>
void expand_filter_mask(Flags &flags, Eigen::Index radius) {
    const Flags original=flags;
    for(Eigen::Index c=0;c<flags.cols();++c) {
        Eigen::Index count=0;
        for(Eigen::Index t=0;t<flags.rows();++t) {
            if(t==0) for(Eigen::Index j=0;j<=std::min(radius,flags.rows()-1);++j) count+=original(j,c);
            else {
                if(t-radius-1>=0) count-=original(t-radius-1,c);
                if(t+radius<flags.rows()) count+=original(t+radius,c);
            }
            flags(t,c)=count>0;
        }
    }
}
} // namespace timestream
