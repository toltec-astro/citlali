#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

namespace citlali::pipeline::point_reentry {
// Trial on original paired, dimensionless x/r within ONE detector/run.
// Half-open native rows. Missing samples cannot confirm a quiet flank.
using Row = std::int64_t;
using Pair = std::array<double,2>;
struct Interval { Row first, past_last; };
struct Anchor { Pair center{}, scale{}; };
struct Decision {
    Interval mask;
    bool left=false, right=false, incompatible=false;
};
inline double median(std::vector<double> &a) {
    std::sort(a.begin(),a.end());
    return 0.5*a[(a.size()-1)/2]+0.5*a[a.size()/2];
}

// Four consecutive half-second blocks. Compare robust levels to *within*
// block noise so a step or ramp cannot inflate its own allowance.
inline std::optional<Anchor> learn(Row first, Row block, const auto &sample) {
    std::array<std::vector<double>,2> values, levels, scales;
    Anchor out;
    for(int i=0;i<4;++i) {
        for(auto &v:values)v.clear();
        for(Row j=0;j<block;++j) {
            const auto pair=sample(first+i*block+j);
            if(!pair)return {};
            for(int c=0;c<2;++c) {
                if(!std::isfinite((*pair)[c]))return {};
                values[c].push_back((*pair)[c]);
            }
        }
        for(int c=0;c<2;++c) {
            auto &v=values[c];
            const double m=median(v);
            for(auto &x:v)x=std::abs(x-m);
            const double s=1.4826*median(v);
            if(!(s>0) || !std::isfinite(s) || v.back()/s>8)return {};
            levels[c].push_back(m);
            scales[c].push_back(s);
        }
    }
    for(int c=0;c<2;++c) {
        out.center[c]=median(levels[c]);
        out.scale[c]=median(scales[c]);
        if(scales[c].back()/scales[c].front()>3 ||
           (levels[c].back()-levels[c].front())/out.scale[c]>3)return {};
    }
    return out;
}

inline Decision consider(Interval run, Interval guarded, double dt, const auto &sample) {
    if(!(dt>0 && std::isfinite(dt)) || run.first<0 || guarded.first<run.first ||
       guarded.past_last>run.past_last || guarded.first>=guarded.past_last)
        throw std::invalid_argument("Invalid POINT paired reentry support");
    Decision out{run};
    const double n=std::ceil(0.5/dt);
    if(n<16 || n>(run.past_last-run.first)/4)return out;
    const Row block=static_cast<Row>(n), stride=block/2;
    // Leave another half second masked beyond the original event guard.
    std::optional<Anchor> pre,post;
    for(Row end=guarded.first-block;end>=run.first+4*block;end-=stride) {
        pre=learn(end-4*block,block,sample);
        if(pre){out.mask.first=end;out.left=true;break;}
    }
    for(Row start=guarded.past_last+block;start<=run.past_last-4*block;start+=stride) {
        post=learn(start,block,sample);
        if(post){out.mask.past_last=start;out.right=true;break;}
    }
    if(pre && post) {
        for(int c=0;c<2;++c) {
            const double lo=std::min(pre->scale[c],post->scale[c]);
            const double hi=std::max(pre->scale[c],post->scale[c]);
            if(hi/lo>3 || std::abs(pre->center[c]-post->center[c])/hi>3)
                out.incompatible=true;
        }
        // No invented offset and no stitching across a permanent step.
        if(out.incompatible) {
            if(out.mask.first-run.first>run.past_last-out.mask.past_last) {
                out.mask.past_last=run.past_last;out.right=false;
            } else {
                out.mask.first=run.first;out.left=false;
            }
        }
    }
    return out;
}
} // namespace citlali::pipeline::point_reentry
