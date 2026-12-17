#include <citlali/core/pipeline/ptc_inverse_noise.h>
#include <citlali/core/pipeline/fruit_cycle.h>
#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
#include <utility>

namespace citlali::pipeline {
namespace {
struct Moment {
    std::size_t count=0;
    long double mean=0, square=0;
    void add(long double x) {
        ++count;const auto delta=x-mean;mean+=delta/count;
        square+=delta*(x-mean);
    }
};
struct Regression {
    std::size_t count=0;
    long double x=0,y=0,xx=0,xy=0,slope=0,offset=0,sse=0;
    bool supported=false;
    void add(long double a,long double b) {
        ++count;const auto dx=a-x,dy=b-y;x+=dx/count;y+=dy/count;
        xx+=dx*(a-x);xy+=dx*(b-y);
    }
};
struct Datum { double value; Eigen::Index detector; };

// Only the central three order statistics are needed for every leave-one-out
// median. Selection is linear in detector count and shares the reference work
// across detectors; it does not construct a dense time x detector reference.
template<class Visitor>
void visit_references(const PtcMatrix &values,const PtcMask &eligible,
    const PtcMask &source_free,const std::vector<double> &means,Visitor visit) {
    std::vector<Datum> row;row.reserve(values.cols());
    for(Eigen::Index t=0;t<values.rows();++t) {
        row.clear();
        for(Eigen::Index d=0;d<values.cols();++d)if(eligible(t,d) && source_free(t,d)) {
            const double centered=values(t,d)-means[d];
            if(!std::isfinite(centered))throw std::overflow_error("PTC noise donor centering overflow");
            row.push_back({centered,d});
        }
        if(row.size()<2)continue;
        const auto mid=row.begin()+row.size()/2;
        const auto less=[](const Datum &a,const Datum &b){return a.value<b.value;};
        std::nth_element(row.begin(),mid,row.end(),less);
        const double middle=mid->value;
        const double lower=std::max_element(row.begin(),mid,less)->value;
        const double upper=row.size()%2?std::min_element(mid+1,row.end(),less)->value:middle;
        for(const auto &item:row) {
            double reference;
            if(row.size()%2) {
                const double a=item.value<middle?middle:lower;
                const double b=item.value>middle?middle:upper;
                reference=static_cast<double>((static_cast<long double>(a)+b)/2);
            } else reference=item.value<=lower?middle:lower;
            visit(t,item.detector,reference);
        }
    }
}

} // namespace

double ptc_map_coefficient(double reference_variance,double remaining_variance) {
    if(!(reference_variance>0) || !std::isfinite(reference_variance) ||
       !(remaining_variance>=0) || !std::isfinite(remaining_variance))
        throw std::invalid_argument("Invalid empirical PTC variance");
    return 1/std::max(reference_variance,remaining_variance);
}

std::vector<PtcDetectorNoiseEvidence> ptc_reference_noise(const PtcMatrix &values,
    const PtcMask &eligible,const PtcMask &source_free) {
    if(eligible.rows()!=values.rows() || eligible.cols()!=values.cols() ||
       source_free.rows()!=values.rows() || source_free.cols()!=values.cols())
        throw std::invalid_argument("PTC reference support axes differ");
    std::vector<PtcDetectorNoiseEvidence> evidence(values.cols());
    std::vector<double> means(values.cols(),0);
    std::vector<Regression> regressions(values.cols());
    for(Eigen::Index d=0;d<values.cols();++d) {
        Moment mean;
        for(Eigen::Index t=0;t<values.rows();++t)if(eligible(t,d)) {
            ++evidence[d].eligible_count;
            if(source_free(t,d))mean.add(values(t,d));
        }
        evidence[d].source_free_count=mean.count;
        means[d]=static_cast<double>(mean.mean);
    }
    visit_references(values,eligible,source_free,means,[&](auto t,auto d,double r) {
        regressions[d].add(r,values(t,d));
    });
    for(Eigen::Index d=0;d<values.cols();++d) {
        auto &e=evidence[d];auto &r=regressions[d];e.reference_count=r.count;
        if(!e.eligible_count)e.reference_reason="no-eligible-input";
        else if(r.count<=2)e.reference_reason="insufficient-source-free-reference-pairs";
        else if(!(r.xx>0) || !std::isfinite(r.xx))e.reference_reason="constant-or-nonfinite-reference";
        else {
            r.slope=r.xy/r.xx;r.offset=r.y-r.slope*r.x;
            const auto slope=static_cast<double>(r.slope),offset=static_cast<double>(r.offset);
            if(!std::isfinite(slope) || !std::isfinite(offset))e.reference_reason="nonfinite-reference-fit";
            else {e.reference_slope=slope;e.reference_offset=offset;r.supported=true;}
        }
    }
    // Direct residual power avoids cancellation in Syy-Sxy^2/Sxx and retains
    // every admitted disturbance, including long tails and isolated excursions.
    visit_references(values,eligible,source_free,means,[&](auto t,auto d,double x) {
        auto &r=regressions[d];if(!r.supported)return;
        const long double residual=static_cast<long double>(values(t,d))-r.offset-r.slope*x;
        r.sse+=residual*residual;
    });
    for(Eigen::Index d=0;d<values.cols();++d) {
        auto &e=evidence[d];const auto &r=regressions[d];
        if(!r.supported)continue;
        const double variance=static_cast<double>(r.sse/(r.count-2));
        const double coefficient=1/variance;
        if(!(variance>0) || !std::isfinite(variance) || !std::isfinite(coefficient) || !(coefficient>0))
            e.reference_reason="nonpositive-or-nonfinite-reference-variance";
        else {e.reference_variance=variance;e.cleaning_coefficient=coefficient;e.reference_reason="available";}
    }
    return evidence;
}
namespace {
// This screen handles individual shortages. Pairwise overlap is assessed
// separately on actual fit columns, after reference qualification.
void exclude_short_windows(PtcMask &admitted, const PtcMask &source_free,
    const PtcSolverRequest &request, std::vector<PtcDetectorNoiseEvidence> &removed) {
    for (;;) {
        std::vector<PtcDetectorNoiseEvidence> counts(admitted.cols());
        for (Eigen::Index t=0; t<admitted.rows(); ++t) {
            std::size_t simultaneous=0, donors=0;
            for (Eigen::Index d=0; d<admitted.cols(); ++d) {
                if (!admitted(t,d)) continue;
                ++simultaneous;
                if (source_free(t,d)) ++donors;
            }
            for (Eigen::Index d=0; d<admitted.cols(); ++d) {
                if (!admitted(t,d)) continue;
                auto &e=counts[d];
                ++e.eligible_count;
                if (!source_free(t,d)) continue;
                ++e.source_free_count;
                if (donors>=2) ++e.reference_count;
                if (simultaneous>=static_cast<std::size_t>(request.rank))
                    ++e.application_opportunities;
            }
        }
        const auto active_columns=std::count_if(counts.begin(),counts.end(),
            [](const auto &e){return e.eligible_count>0;});
        bool changed=false;
        for (Eigen::Index d=0; d<admitted.cols(); ++d) {
            if (!removed[d].window_exclusion.empty()) continue;
            auto &e=counts[d];
            if (!e.eligible_count) e.window_exclusion="no-eligible-input";
            else if (e.reference_count<=2) e.window_exclusion="insufficient-source-free-reference-pairs";
            else if (active_columns>=request.rank && admitted.rows()<=request.rank)
                e.window_exclusion="insufficient-segment-rows-for-centered-rank";
            else if (e.eligible_count<static_cast<std::size_t>(request.rank))
                e.window_exclusion="insufficient-observed-als-basis-update-rows";
            else if (active_columns>=request.rank && e.application_opportunities<2)
                e.window_exclusion="insufficient-source-free-map-variance-opportunities";
            else continue;
            e.reference_reason=e.window_exclusion;
            e.remaining_reason="reference-noise-unavailable";
            changed=changed || e.eligible_count>0;
            removed[d]=std::move(e);
            admitted.col(d).setZero();
        }
        // Every further pass has strictly fewer eligible columns. A detector
        // previously used as another's sole donor can no longer qualify it.
        if (!changed) return;
    }
}

}

PtcInverseNoiseResult inverse_noise_ptc(const PtcMatrix &values,
    const PtcMask &eligible,const PtcMask &source_free,PtcSolverRequest request,std::string scope,PointWeighting weighting,PointWindowSupport window_support) {
    if(weighting!=PointWeighting::inverse_noise && weighting!=PointWeighting::equal_control)
        throw std::invalid_argument("POINT unsupported weighting control");
    if(values.rows()<1 || values.cols()<1 || eligible.rows()!=values.rows() || eligible.cols()!=values.cols() ||
       source_free.rows()!=values.rows() || source_free.cols()!=values.cols() ||
       (eligible>1).any() || (source_free>1).any())
        throw std::invalid_argument("PTC inverse noise requires matching matrices and binary masks");
    for(Eigen::Index t=0;t<values.rows();++t)for(Eigen::Index d=0;d<values.cols();++d)
        if(eligible(t,d) && !std::isfinite(values(t,d)))
            throw std::invalid_argument("PTC inverse noise eligible calibrated value is nonfinite");
    PtcInverseNoiseResult out;out.scope=std::move(scope);out.fit.request=request;
    out.effective_eligible=eligible;
    std::vector<PtcDetectorNoiseEvidence> removed;
    if (window_support==PointWindowSupport::per_band_33_percent_v1) {
        if (request.method!=PtcMethod::observed_als || request.rank<=0)
            throw std::invalid_argument("window support requires the configured positive-rank observed ALS");
        if (request.rank>values.cols())
            throw std::invalid_argument("PTC configured rank exceeds network detector count");
        removed.resize(values.cols());
        exclude_short_windows(out.effective_eligible,source_free,request,removed);
    } else if (window_support!=PointWindowSupport::historical) {
        throw std::invalid_argument("PTC unknown window support policy");
    }
    out.detectors=ptc_reference_noise(values,out.effective_eligible,source_free);
    for (std::size_t d=0; d<removed.size(); ++d) {
        if (!removed[d].window_exclusion.empty()) out.detectors[d]=std::move(removed[d]);
    }
    for(auto &e:out.detectors) {
        e.weighting=weighting;
        if(e.cleaning_coefficient && weighting==PointWeighting::equal_control)e.cleaning_coefficient=1.;
    }
    out.cleaned.values=PtcMatrix::Zero(values.rows(),values.cols());
    out.cleaned.causes=PtcMask::Constant(values.rows(),values.cols(),17);
    for(Eigen::Index d=0;d<values.cols();++d) {
        if(out.detectors[d].reference_variance)out.fit_columns.push_back(d);
        else out.effective_eligible.col(d).setZero();
    }
    if(out.fit_columns.empty()) {
        out.fit.stopping_reason="no-detector-with-supported-reference-noise";
    } else {
        PtcMatrix whitened=PtcMatrix::Zero(values.rows(),out.fit_columns.size());
        PtcMask compact(values.rows(),out.fit_columns.size());
        for(std::size_t c=0;c<out.fit_columns.size();++c) {
            const auto d=out.fit_columns[c];const double sigma=weighting==PointWeighting::equal_control?1.:std::sqrt(*out.detectors[d].reference_variance);
            compact.col(c)=out.effective_eligible.col(d);
            for(Eigen::Index t=0;t<values.rows();++t)if(compact(t,c)) {
                whitened(t,c)=values(t,d)/sigma;
                if(!std::isfinite(whitened(t,c)))throw std::overflow_error("PTC inverse-noise whitening overflow");
            }
        }
        const auto applied=ptc_clean(whitened,compact,request,out.scope,out.prepared,out.fit);
        out.cleaned.failed_times=applied.failed_times;out.cleaned.factorizations=applied.factorizations;
        out.cleaned.factor_reuses=applied.factor_reuses;out.cleaned.seconds=applied.seconds;
        for(std::size_t c=0;c<out.fit_columns.size();++c) {
            const auto d=out.fit_columns[c];const double sigma=weighting==PointWeighting::equal_control?1.:std::sqrt(*out.detectors[d].reference_variance);
            out.cleaned.causes.col(d)=applied.causes.col(c);
            for(Eigen::Index t=0;t<values.rows();++t)if(applied.causes(t,c)==0) {
                const double value=applied.values(t,c)*sigma;
                if(!std::isfinite(value))out.cleaned.causes(t,d)=8;
                else {out.cleaned.values(t,d)=value;++out.cleaned.retained;}
            }
        }
    }
    for(Eigen::Index d=0;d<values.cols();++d) {
        auto &e=out.detectors[d];Moment remaining;
        for(Eigen::Index t=0;t<values.rows();++t)
            if(out.cleaned.causes(t,d)==0 && source_free(t,d))remaining.add(out.cleaned.values(t,d));
        e.remaining_count=remaining.count;
        if(!e.reference_variance)e.remaining_reason="reference-noise-unavailable";
        else if(remaining.count<2)e.remaining_reason="insufficient-source-free-cleaned-samples";
        else {
            const double variance=static_cast<double>(remaining.square/(remaining.count-1));
            if(!(variance>=0) || !std::isfinite(variance))e.remaining_reason="nonfinite-remaining-variance";
            else {
                e.remaining_variance=variance;
                e.map_coefficient=weighting==PointWeighting::equal_control?1.:ptc_map_coefficient(*e.reference_variance,variance);
                e.remaining_reason="available";
            }
        }
    }
    return out;
}

namespace {
// Only reached on the covariance initializer's support failure. Learn from
// the exact compact mask (after reference qualification), never the source
// training mask. One good partner cannot repair a different disjoint pair.
std::vector<PtcInverseNoiseFruitResult::OverlapLoss> point_overlap_losses(
    const PtcInverseNoiseResult &original, std::span<const int> channels) {
    const auto &cols=original.fit_columns;
    const auto &mask=original.prepared.eligible;
    const auto count=cols.size();
    if (mask.cols()!=static_cast<Eigen::Index>(count) ||
        std::set<int>(channels.begin(),channels.end()).size()!=channels.size())
        throw std::invalid_argument("POINT overlap channel identity differs");
    std::vector<std::vector<std::size_t>> edges(count);
    std::vector<std::size_t> zeros(count),degree(count),order;
    for (std::size_t i=0;i<count;++i) {
        if (mask.col(i).count()<2) throw std::logic_error("POINT unsupported covariance diagonal");
        for (std::size_t j=0;j<i;++j) {
            int common=0;
            for (Eigen::Index t=0;t<mask.rows() && common<2;++t)
                if (mask(t,i) && mask(t,j)) ++common;
            if (common>=2) continue;
            edges[i].push_back(j);
            edges[j].push_back(i);
            if (!common) {++zeros[i];++zeros[j];}
        }
    }
    // Same deterministic greedy cover as the diagnostic. Break ties by
    // fewer eligible samples then lower channel, independent of column order.
    auto tie=[&](std::size_t i) {
        return std::pair{original.detectors[cols[i]].eligible_count,channels[cols[i]]};
    };
    std::vector<bool> held(count,false);
    for (std::size_t i=0;i<count;++i) degree[i]=edges[i].size();
    for (;;) {
        std::size_t best=count;
        for (std::size_t i=0;i<count;++i) {
            if (held[i] || !degree[i]) continue;
            if (best==count || degree[i]>degree[best] ||
                (degree[i]==degree[best] && tie(i)<tie(best))) best=i;
        }
        if (best==count) break;
        held[best]=true;
        order.push_back(best);
        for (const auto j:edges[best]) if (!held[j]) --degree[j];
    }
    if (order.empty()) throw std::logic_error("POINT overlap failure without a conflicting pair");
    // Reinstate every redundant choice. This guarantees inclusion minimality,
    // not global minimum cardinality for arbitrary conflict graphs.
    std::vector<PtcInverseNoiseFruitResult::OverlapLoss> losses;
    for (auto it=order.rbegin();it!=order.rend();++it) {
        const auto i=*it;
        if (std::all_of(edges[i].begin(),edges[i].end(),[&](auto j){return held[j];}))
            held[i]=false;
        else losses.push_back({cols[i],edges[i].size(),zeros[i]});
    }
    return losses;
}
}

PtcInverseNoiseFruitResult inverse_noise_fruit(std::shared_ptr<const FruitResidual> residual,
    const PtcMask &source_free,PtcSolverRequest request,std::string scope,PointWeighting weighting,
    PointWindowSupport window_support,std::span<const int> point_channels) {
    if(!residual)throw std::invalid_argument("PTC inverse noise requires an exact FRUIT residual");
    if (!point_channels.empty() && (window_support!=PointWindowSupport::per_band_33_percent_v1 ||
        weighting!=PointWeighting::inverse_noise || point_channels.size()!=std::size_t(residual->values().cols())))
        throw std::invalid_argument("POINT overlap requires ordinary weighted window support and full channels");
    PtcInverseNoiseFruitResult out;out.residual=std::move(residual);
    auto learn=[&](const PtcMask &mask) {
        return inverse_noise_ptc(out.residual->values(),mask,source_free,request,scope,weighting,window_support);
    };
    out.noise=learn(out.residual->eligible());
    if (!point_channels.empty() && !out.noise.fit.converged &&
        out.noise.fit.stopping_reason=="insufficient-pairwise-initialization-overlap") {
        out.overlap_losses=point_overlap_losses(out.noise,point_channels);
        PtcMask admitted=out.residual->eligible();
        for (const auto &loss:out.overlap_losses) admitted.col(loss.column).setZero();
        // Relearn donors, variances and basis once from the original residual.
        // A new shortage, rank failure or nonconvergence retains its own cause.
        auto retry=learn(admitted);
        for (const auto &loss:out.overlap_losses) {
            const auto d=loss.column;
            const auto &before=out.noise.detectors[d];
            auto &after=retry.detectors[d];
            if (after.window_exclusion!="no-eligible-input" || after.map_coefficient ||
                (retry.cleaned.causes.col(d)==0).any())
                throw std::logic_error("POINT overlap exclusion leaked into cleaning");
            after.window_exclusion=after.reference_reason=out.noise.fit.stopping_reason;
            after.eligible_count=before.eligible_count;
            after.source_free_count=before.source_free_count;
            after.reference_count=before.reference_count;
        }
        out.noise=std::move(retry);
    }
    out.total=out.residual->rejoin(out.noise.cleaned);
    return out;
}
} // namespace citlali::pipeline
