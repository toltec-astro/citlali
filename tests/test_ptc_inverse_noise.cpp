#include <citlali/core/pipeline/ptc_inverse_noise.h>
#include <citlali/core/pipeline/ptc_empirical_map_handoff.h>
#include <citlali/core/pipeline/val_empirical_map_handoff.h>
#include <citlali/core/pipeline/fruit_cycle.h>
#include <citlali/core/mapmaking/forward_map.h>
#include <citlali/core/pipeline/source_disks.h>
#include <citlali/core/pipeline/fruit_pass.h>
#include <Eigen/SVD>
#include <Eigen/Eigenvalues>
#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <limits>

using namespace citlali::pipeline;
namespace {
PtcMatrix fixture(int n=240,int d=8) {
    PtcMatrix x(n,d);
    for(int t=0;t<n;++t)for(int j=0;j<d;++j)
        x(t,j)=50+5*j+(1+.08*j)*8*std::sin(.07*t)+(.2+.1*j)*
            (std::sin((.29+.03*j)*t+.51*j)+.4*std::cos((.43+.01*j)*t));
    return x;
}
PtcSolverRequest request(int rank=2) {
    PtcSolverRequest r;r.rank=rank;r.relative_objective_tolerance=1e-8;return r;
}
auto run(const PtcMatrix &x) {
    return inverse_noise_ptc(x,PtcMask::Ones(x.rows(),x.cols()),PtcMask::Ones(x.rows(),x.cols()),request(),"fixture");
}
double independent_reference_variance(const PtcMatrix &x,int detector) {
    const auto means=x.colwise().mean().eval();std::vector<double> refs(x.rows());
    for(int t=0;t<x.rows();++t) {
        std::vector<double> row;
        for(int d=0;d<x.cols();++d)if(d!=detector)row.push_back(x(t,d)-means[d]);
        std::sort(row.begin(),row.end());
        refs[t]=row.size()%2?row[row.size()/2]:(row[row.size()/2-1]+row[row.size()/2])/2;
    }
    long double mx=0,my=0,xx=0,xy=0,sse=0;
    for(int t=0;t<x.rows();++t){mx+=refs[t];my+=x(t,detector);}mx/=x.rows();my/=x.rows();
    for(int t=0;t<x.rows();++t){xx+=(refs[t]-mx)*(refs[t]-mx);xy+=(refs[t]-mx)*(x(t,detector)-my);}
    const long double slope=xy/xx;
    for(int t=0;t<x.rows();++t){const long double e=x(t,detector)-my-slope*(refs[t]-mx);sse+=e*e;}
    return static_cast<double>(sse/(x.rows()-2));
}
std::shared_ptr<const PtcMapPublication> publication(std::string name="publication",bool exclude=false) {
    PtcMapPublicationIdentity id{name,"application","cal","rtc","processing","observation","segment","support",
        0,0,1,{"detector-a","detector-b"},{10,11,12}};
    PtcMatrix x(3,2);x<<2,8,4,12,6,14;auto causes=PtcMask::Zero(3,2).eval();if(exclude)causes(1,1)=1;
    return PtcMapPublication::bind_verified_segment(std::move(id),x,causes,true);
}
PtcDetectorNoiseEvidence evidence(double reference,double remaining) {
    PtcDetectorNoiseEvidence e;e.eligible_count=3;e.source_free_count=3;e.reference_count=3;e.remaining_count=3;
    e.reference_variance=reference;e.remaining_variance=remaining;e.cleaning_coefficient=1/reference;
    e.map_coefficient=1/std::max(reference,remaining);e.reference_reason=e.remaining_reason="available";return e;
}
std::vector<PtcEmpiricalDetectorRecord> records() {
    return {{"detector-a",evidence(2,1)},{"detector-b",evidence(4,16)}};
}
auto coefficient(const std::shared_ptr<const PtcMapPublication> &q) {
    return PtcEmpiricalCoefficients::publish(q,"coefficient","exact-noise-plan",records(),"support");
}
citlali::mapmaking::MapCoordinateParent ast(const std::shared_ptr<const PtcMapPublication> &q) {
    return {q->identity().publication,q->identity().cal_parent,q->identity().rtc_grid,q->identity().detectors,q->identity().slots};
}
}

TEST(PtcInverseNoise, ReferenceIsIndependentLeaveOutMedianRegressionWithFullResidualPower) {
    for(int detectors:{7,8}) {
        auto x=fixture(240,detectors);x(40,0)+=25; // Tail is retained, never clipped by a robust scale.
        const auto result=run(x);ASSERT_TRUE(result.fit.converged)<<result.fit.stopping_reason;
        for(int d=0;d<detectors;++d) {
            ASSERT_TRUE(result.detectors[d].reference_variance);
            EXPECT_NEAR(*result.detectors[d].reference_variance,independent_reference_variance(x,d),1e-11);
            EXPECT_EQ(result.detectors[d].reference_count,x.rows());
        }
        const auto quiet=run(fixture(240,detectors));
        EXPECT_GT(*result.detectors[0].reference_variance,*quiet.detectors[0].reference_variance);
    }
}

TEST(PtcInverseNoise, CompleteWeightedCleaningMatchesIndependentWhitenedSvd) {
    const auto x=fixture();const auto result=run(x);ASSERT_TRUE(result.fit.converged)<<result.fit.stopping_reason;
    ASSERT_EQ(result.fit_columns.size(),x.cols());
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(result.prepared.centered,Eigen::ComputeThinV);
    const Eigen::MatrixXd basis=svd.matrixV().leftCols(2);
    PtcMatrix expected=result.prepared.centered-result.prepared.centered*basis*basis.transpose();
    for(int d=0;d<x.cols();++d)expected.col(d)*=std::sqrt(*result.detectors[d].reference_variance);
    EXPECT_LT((result.cleaned.values-expected).norm(),1e-9);
    EXPECT_EQ(result.cleaned.retained,x.size());EXPECT_TRUE((result.cleaned.causes==0).all());
    for(int d=0;d<x.cols();++d) {
        const auto &e=result.detectors[d];ASSERT_TRUE(e.remaining_variance);ASSERT_TRUE(e.map_coefficient);
        const double mean=result.cleaned.values.col(d).mean();
        const double variance=(result.cleaned.values.col(d).array()-mean).square().sum()/(x.rows()-1);
        EXPECT_NEAR(*e.remaining_variance,variance,1e-13);
        EXPECT_DOUBLE_EQ(*e.map_coefficient,1/std::max(*e.reference_variance,*e.remaining_variance));
        EXPECT_LE(*e.map_coefficient,*e.cleaning_coefficient);
    }
}

TEST(PtcInverseNoise, EqualNoiseReducesToExistingUniformCleaning) {
    PtcMatrix x(64,4);
    for(int t=0;t<64;++t) {
        const double a=(t&1)?8:-8,n=(t&2)?1:-1,m=(t&4)?1:-1;
        x.row(t)<<a+n,a-n,a+m,a-m;
    }
    const auto mask=PtcMask::Ones(x.rows(),x.cols()).eval();const auto r=request(1);
    const auto weighted=inverse_noise_ptc(x,mask,mask,r);ASSERT_TRUE(weighted.fit.converged);
    for(const auto &e:weighted.detectors)EXPECT_NEAR(*e.reference_variance,*weighted.detectors[0].reference_variance,1e-13);
    const auto prepared=PtcPrepared::prepare(x,mask);const auto uniform=ptc_apply(prepared,ptc_learn(prepared,r));
    EXPECT_LT((weighted.cleaned.values-uniform.values).norm(),1e-10);
}

TEST(PtcInverseNoise, EqualControlMatchesUnweightedSvdButKeepsNoiseQualificationAndFruit) {
    const auto x=fixture();auto mask=PtcMask::Ones(x.rows(),x.cols()).eval();auto free=mask;
    free.col(7).setZero(); // Unsupported noise must not acquire a unity fallback.
    const auto r=request();
    const auto equal=inverse_noise_ptc(x,mask,free,r,"equal",PointWeighting::equal_control);
    const auto weighted=inverse_noise_ptc(x,mask,free,r,"weighted");
    ASSERT_TRUE(equal.fit.converged);ASSERT_TRUE(weighted.fit.converged);
    EXPECT_EQ(equal.fit_columns,weighted.fit_columns);
    EXPECT_TRUE((equal.cleaned.causes==weighted.cleaned.causes).all());
    const PtcMatrix centered=x.leftCols(7).rowwise()-x.leftCols(7).colwise().mean();
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(centered,Eigen::ComputeThinV);
    const Eigen::MatrixXd basis=svd.matrixV().leftCols(r.rank);
    EXPECT_LT((equal.cleaned.values.leftCols(7)-(centered-centered*basis*basis.transpose())).norm(),1e-9);
    EXPECT_GT((equal.cleaned.values-weighted.cleaned.values).norm(),1e-5);
    for(int d=0;d<7;++d) {
        EXPECT_EQ(equal.detectors[d].reference_variance,weighted.detectors[d].reference_variance);
        EXPECT_EQ(equal.detectors[d].cleaning_coefficient,1.);
        EXPECT_EQ(equal.detectors[d].map_coefficient,1.);
    }
    EXPECT_FALSE(equal.detectors[7].map_coefficient);
    PtcMatrix operand=PtcMatrix::Constant(x.rows(),x.cols(),12.);
    const auto residual=FruitResidual::subtract("equal-fruit",PtcMatrix(x+operand),mask,operand,mask);
    const auto fruit=inverse_noise_fruit(residual,free,r,"equal",PointWeighting::equal_control);
    EXPECT_LT((fruit.total.leftCols(7)-fruit.noise.cleaned.values.leftCols(7)-operand.leftCols(7)).norm(),1e-10);
    EXPECT_THROW(inverse_noise_ptc(x,mask,free,r,"bad",static_cast<PointWeighting>(99)),std::invalid_argument);
}

TEST(PtcEmpiricalMap, EqualControlCannotMasqueradeAsNoiseWeightsOrRestoreUnavailableMeasurements) {
    const auto q=publication();auto data=records();
    for(auto &record:data) {
        record.noise.weighting=PointWeighting::equal_control;
        record.noise.cleaning_coefficient=record.noise.map_coefficient=1.;
    }
    EXPECT_THROW(PtcEmpiricalCoefficients::publish(q,"id","noise",data,"support"),std::invalid_argument);
    const auto g=PtcEmpiricalCoefficients::publish(q,"id","noise",data,"support",PointWeighting::equal_control);
    const auto admission=ValEmpiricalMapAdmission::bind(q,g,ast(q));
    EXPECT_EQ(g->value(admission.at(0,0,0).coefficient_qc,0,0),1.);
    EXPECT_EQ(g->value(admission.at(0,1,0).coefficient_qc,0,1),1.);
    EXPECT_NE(PtcEmpiricalCoefficients::family_for(PointWeighting::equal_control),PtcEmpiricalCoefficients::family);
    data[0].noise.reference_variance.reset();data[0].noise.reference_reason="unavailable";
    EXPECT_THROW(PtcEmpiricalCoefficients::publish(q,"id","noise",data,"support",PointWeighting::equal_control),std::invalid_argument);
}

TEST(PtcInverseNoise, CalibratedUnitScalingTransformsVariancesCoefficientsAndOutputs) {
    const auto x=fixture();const auto a=run(x),b=run(3*x);
    ASSERT_TRUE(a.fit.converged);ASSERT_TRUE(b.fit.converged);
    EXPECT_LT((b.cleaned.values-3*a.cleaned.values).norm(),1e-9);
    for(int d=0;d<x.cols();++d) {
        EXPECT_NEAR(*b.detectors[d].reference_variance,9**a.detectors[d].reference_variance,1e-10);
        EXPECT_NEAR(*b.detectors[d].remaining_variance,9**a.detectors[d].remaining_variance,1e-10);
        EXPECT_NEAR(*b.detectors[d].map_coefficient,*a.detectors[d].map_coefficient/9,1e-10);
    }
}

TEST(PtcInverseNoise, FrozenExclusionsAndProtectedTrainingDoNotBecomeObservedZerosOrMapVetoes) {
    auto x=fixture();auto mask=PtcMask::Ones(x.rows(),x.cols()).eval();mask.col(7).setZero();mask.block(30,1,10,2).setZero();
    auto source_free=PtcMask::Ones(x.rows(),x.cols()).eval();source_free.block(100,0,20,x.cols()).setZero();
    const auto r=request(1);const auto before=inverse_noise_ptc(x,mask,source_free,r);
    for(int t=0;t<x.rows();++t)for(int d=0;d<x.cols();++d)if(!mask(t,d))x(t,d)=NAN;
    const auto after=inverse_noise_ptc(x,mask,source_free,r);ASSERT_TRUE(after.fit.converged)<<after.fit.stopping_reason;
    EXPECT_DOUBLE_EQ((before.cleaned.values-after.cleaned.values).norm(),0);
    EXPECT_EQ(after.fit_columns.size(),7);EXPECT_FALSE(after.detectors[7].reference_variance);
    EXPECT_EQ(after.detectors[7].reference_reason,"no-eligible-input");
    EXPECT_EQ(after.cleaned.causes(105,0),0); // The source region is still applied/mapped.
    x.block(100,0,20,7).array()+=100;
    const auto protected_change=inverse_noise_ptc(x,mask,source_free,r);
    for(int d=0;d<7;++d)EXPECT_EQ(after.detectors[d].reference_variance,protected_change.detectors[d].reference_variance);
    EXPECT_EQ(protected_change.effective_eligible(105,0),1);
    mask(50,7)=1;EXPECT_THROW(inverse_noise_ptc(x,mask,source_free,r),std::invalid_argument);
}

TEST(PtcInverseNoise, FailedSolverCannotPublishMapWeightsOrSilentlyChangeMethod) {
    const auto x=fixture();auto mask=PtcMask::Ones(x.rows(),x.cols()).eval();mask.block(30,1,10,2).setZero();
    auto r=request();r.iteration_limit=1;
    const auto failed=inverse_noise_ptc(x,mask,mask,r);
    EXPECT_FALSE(failed.fit.converged);EXPECT_EQ(failed.fit.stopping_reason,"iteration-limit-not-converged");
    EXPECT_EQ(failed.fit.request.rank,r.rank);EXPECT_EQ(failed.fit.request.method,r.method);
    EXPECT_EQ(failed.cleaned.retained,0);
    for(const auto &e:failed.detectors){ASSERT_TRUE(e.reference_variance);EXPECT_FALSE(e.map_coefficient);}
}

TEST(PtcInverseNoise, UnsupportedVarianceDropsDetectorBeforeBasisAndNeverUsesUnityFallback) {
    auto x=fixture();auto mask=PtcMask::Ones(x.rows(),x.cols()).eval();auto free=mask;
    free.col(0).setZero();free(0,0)=free(1,0)=1;
    const auto r=inverse_noise_ptc(x,mask,free,request());ASSERT_TRUE(r.fit.converged);
    EXPECT_EQ(r.fit_columns.size(),7);EXPECT_FALSE(r.detectors[0].reference_variance);
    EXPECT_FALSE(r.detectors[0].map_coefficient);EXPECT_TRUE((r.effective_eligible.col(0)==0).all());
    EXPECT_EQ(r.detectors[0].reference_reason,"insufficient-source-free-reference-pairs");
    EXPECT_TRUE((r.cleaned.causes.col(0)!=0).all());
    x.setConstant(4);const auto constant=run(x);EXPECT_FALSE(constant.fit.converged);
    EXPECT_EQ(constant.cleaned.retained,0);EXPECT_TRUE(constant.fit_columns.empty());
    for(const auto &e:constant.detectors)EXPECT_EQ(e.reference_reason,"constant-or-nonfinite-reference");
    PtcMatrix identical(64,4);for(int t=0;t<64;++t)identical.row(t).setConstant((t&1)?1:-1);
    const auto zero=run(identical);EXPECT_EQ(zero.cleaned.retained,0);
    for(const auto &e:zero.detectors)EXPECT_EQ(e.reference_reason,"nonpositive-or-nonfinite-reference-variance");
}

TEST(PtcInverseNoise, HighNoiseDetectorHasLessInfluenceOnSharedMode) {
    PtcMatrix x=fixture(400,8);
    for(int t=0;t<x.rows();++t)x(t,7)+=40*std::sin(.83*t);
    const auto mask=PtcMask::Ones(x.rows(),x.cols()).eval();const auto r=request(1);
    const auto weighted=inverse_noise_ptc(x,mask,mask,r);ASSERT_TRUE(weighted.fit.converged);
    const auto prepared=PtcPrepared::prepare(x,mask);const auto uniform=ptc_apply(prepared,ptc_learn(prepared,r));
    EXPECT_LT(*weighted.detectors[7].cleaning_coefficient,*weighted.detectors[0].cleaning_coefficient/100);
    EXPECT_LT(weighted.cleaned.values.leftCols(7).squaredNorm(),uniform.values.leftCols(7).squaredNorm()/10);
}

TEST(PtcInverseNoise, FruitLearnsFromExactResidualAndRestoresOnlyOwnedOperand) {
    const auto residual_values=fixture();auto mask=PtcMask::Ones(residual_values.rows(),residual_values.cols()).eval();
    PtcMatrix operand=PtcMatrix::Zero(mask.rows(),mask.cols());operand.block(80,0,30,mask.cols()).setConstant(50);
    PtcMatrix original=residual_values+operand;auto source_free=mask;source_free.block(80,0,30,mask.cols()).setZero();
    const auto residual=FruitResidual::subtract("exact-CAL-current-model",original,mask,operand,mask);
    const auto r=inverse_noise_fruit(residual,source_free,request(),"cycle0");ASSERT_TRUE(r.noise.fit.converged);
    const auto independent=inverse_noise_ptc(residual->values(),mask,source_free,request(),"cycle0");
    EXPECT_EQ(r.residual.get(),residual.get());EXPECT_LT((r.total-r.noise.cleaned.values-operand).norm(),1e-11);
    EXPECT_EQ(r.noise.detectors[0].reference_variance,independent.detectors[0].reference_variance);
    EXPECT_EQ(r.noise.detectors[0].remaining_variance,independent.detectors[0].remaining_variance);
    auto unsupported=mask;unsupported(100,0)=0;
    const auto absent=FruitResidual::subtract("unsupported-model",original,mask,operand,unsupported);
    const auto excluded=inverse_noise_fruit(absent,source_free,request());EXPECT_NE(excluded.noise.cleaned.causes(100,0),0);
    EXPECT_EQ(excluded.total(100,0),0);EXPECT_THROW(inverse_noise_fruit({},source_free,request()),std::invalid_argument);
}

TEST(PtcEmpiricalMap, CoefficientsBindExactPublicationDetectorSupportAndConservativeRule) {
    const auto q=publication("publication",true);const auto g=coefficient(q);
    const auto admission=ValEmpiricalMapAdmission::bind(q,g,ast(q));
    const auto a=admission.at(0,0,0),b=admission.at(0,1,0);
    ASSERT_TRUE(a.pass());ASSERT_TRUE(b.pass());EXPECT_EQ(g->value(a.coefficient_qc,0,0),.5);
    EXPECT_EQ(g->value(b.coefficient_qc,0,1),.0625);
    EXPECT_FALSE(admission.at(1,1,0).pass());EXPECT_FALSE(admission.at(0,0,1).pass());
    EXPECT_FALSE(g->value(a.coefficient_qc,0,1));
    const auto foreign=publication();EXPECT_THROW(ValEmpiricalMapAdmission::bind(foreign,g,ast(foreign)),std::invalid_argument);
    EXPECT_FALSE(ValEmpiricalHandoffEvaluator::evaluate(*g,foreign,0,0,true).pass());
    auto reordered=records();std::swap(reordered[0],reordered[1]);
    EXPECT_THROW(PtcEmpiricalCoefficients::publish(q,"id","noise",reordered,"support"),std::invalid_argument);
    EXPECT_THROW(PtcEmpiricalCoefficients::publish(q,"id","noise",records(),"foreign-support"),std::invalid_argument);
    auto stale=records();stale[0].noise.map_coefficient=7;
    EXPECT_THROW(PtcEmpiricalCoefficients::publish(q,"id","noise",stale,"support"),std::invalid_argument);
    const auto before=ast(q);auto wrong=before;wrong.slots[0]=9;
    EXPECT_THROW(ValEmpiricalMapAdmission::bind(q,g,wrong),std::invalid_argument);
}

TEST(PtcEmpiricalMap, MissingRemainingVarianceHasNoCoefficientButFiniteZeroIsValid) {
    const auto q=publication();auto data=records();data[0].noise=evidence(2,0);
    data[1].noise.remaining_count=1;data[1].noise.remaining_variance.reset();data[1].noise.map_coefficient.reset();
    data[1].noise.remaining_reason="insufficient-source-free-cleaned-samples";
    const auto g=PtcEmpiricalCoefficients::publish(q,"id","noise",data,"support");
    const auto admission=ValEmpiricalMapAdmission::bind(q,g,ast(q));
    ASSERT_TRUE(admission.at(0,0,0).pass());EXPECT_EQ(g->value(admission.at(0,0,0).coefficient_qc,0,0),.5);
    EXPECT_TRUE(q->member(0,1));EXPECT_FALSE(admission.at(0,1,0).pass());
    EXPECT_FALSE(g->value(admission.at(0,1,0).coefficient_qc,0,1));
}

TEST(PtcEmpiricalMap, WeightedMapUsesCoefficientsWithoutPrecisionOrSourceMaskReinterpretation) {
    const auto q=publication();const auto g=coefficient(q);const auto admission=ValEmpiricalMapAdmission::bind(q,g,ast(q));
    std::vector<citlali::mapmaking::ForwardMapMember> members;
    for(std::size_t t=0;t<3;++t)for(std::size_t d=0;d<2;++d) {
        const auto decision=admission.at(t,d,0);ASSERT_TRUE(decision.pass());
        members.push_back({t*2+d,0,*g->value(decision.coefficient_qc,t,d)});
    }
    const auto op=citlali::mapmaking::ForwardMapOperator::resolve({1,1,"grid"},"domain",6,std::move(members),{0,{}});
    const auto mapped=op.apply("domain",std::span<const double>{q->values().data(),6});
    EXPECT_DOUBLE_EQ(op.normalization()[0],3*(.5+.0625));
    EXPECT_DOUBLE_EQ(mapped.signal[0],(.5*(2+4+6)+.0625*(8+12+14))/(3*(.5+.0625)));
    EXPECT_NE(PtcEmpiricalCoefficients::family,PtcUniformCoefficients::family);
    EXPECT_EQ(PtcEmpiricalCoefficients::interpretation,"empirical-analysis-coefficient-not-map-precision");
}

TEST(PtcInverseNoise, WindowSupportRemovesSparseDonorsBeforeLearningAndResetsNextSegment) {
    const auto policy=PointWindowSupport::per_band_33_percent_v1;
    auto x=fixture();
    auto mask=PtcMask::Ones(x.rows(),x.cols()).eval(),free=mask;
    free.col(7).setZero();
    free(0,7)=free(1,7)=1;
    x(0,7)+=1000.;
    x(1,7)-=1000.;
    auto absent=mask;absent.col(7).setZero();
    for (const auto weighting:{PointWeighting::inverse_noise,PointWeighting::equal_control}) {
        const auto fit=inverse_noise_ptc(x,mask,free,request(1),"physical segment A",weighting,policy);
        const auto control=inverse_noise_ptc(x,absent,free,request(1),"physical segment A",weighting);
        ASSERT_TRUE(fit.fit.converged)<<fit.fit.stopping_reason;
        EXPECT_EQ(fit.detectors[7].window_exclusion,"insufficient-source-free-reference-pairs");
        EXPECT_EQ(fit.detectors[7].reference_count,2u);
        EXPECT_FALSE(fit.detectors[7].map_coefficient);
        EXPECT_TRUE((fit.cleaned.causes.col(7)!=0).all());
        EXPECT_DOUBLE_EQ((fit.cleaned.values-control.cleaned.values).norm(),0.);
        for (int d=0; d<7; ++d) EXPECT_EQ(fit.detectors[d].reference_variance,control.detectors[d].reference_variance);
        const auto later=inverse_noise_ptc(fixture(),mask,mask,request(1),"physical segment B",weighting,policy);
        EXPECT_TRUE(later.detectors[7].window_exclusion.empty());
        EXPECT_TRUE(later.detectors[7].map_coefficient);
    }
}

namespace {
const std::vector<int> overlap_channels{90,70,14,105,17,52,44,33};
auto overlap_case(const PtcMask &mask, std::span<const int> channels,
                  PtcSolverRequest solver=request(1)) {
    const auto model=PtcMatrix::Constant(mask.rows(),mask.cols(),3.).eval();
    const auto residual=FruitResidual::subtract("network:1:segment",fixture(),mask,model,mask);
    return inverse_noise_fruit(residual,mask,solver,"segment",PointWeighting::inverse_noise,
                               PointWindowSupport::per_band_33_percent_v1,channels);
}
}

TEST(PointOverlap, HubRemovalMatchesExplicitMaskAndResetsNextWindow) {
    auto mask=PtcMask::Ones(240,8).eval();
    mask.col(0).setZero(); // compact columns no longer equal full columns
    mask.bottomRows(120).col(2).setZero();
    mask.topRows(120).col(4).setZero();
    mask.topRows(119).col(7).setZero();
    const auto strict=overlap_case(mask,{});
    ASSERT_EQ(strict.noise.fit.stopping_reason,"insufficient-pairwise-initialization-overlap");
    EXPECT_TRUE(strict.overlap_losses.empty());
    const auto recovered=overlap_case(mask,overlap_channels);
    ASSERT_EQ(recovered.overlap_losses.size(),1u);
    const auto loss=recovered.overlap_losses.front();
    EXPECT_EQ(loss.column,2u);
    EXPECT_EQ(loss.peers,2u);
    EXPECT_EQ(loss.zero_overlap,1u);
    const auto &noise=recovered.noise;
    ASSERT_TRUE(noise.fit.converged)<<noise.fit.stopping_reason;
    EXPECT_EQ(noise.detectors[2].eligible_count,120u);
    EXPECT_EQ(noise.detectors[2].window_exclusion,strict.noise.fit.stopping_reason);
    EXPECT_EQ(noise.detectors[0].window_exclusion,"no-eligible-input");
    EXPECT_FALSE(noise.detectors[2].map_coefficient);
    EXPECT_TRUE((noise.cleaned.causes.col(2)!=0).all());
    EXPECT_TRUE(recovered.total.col(2).isZero());
    EXPECT_EQ(recovered.residual->eligible().col(2).count(),120);
    mask.col(2).setZero();
    const auto explicit_mask=overlap_case(mask,{});
    EXPECT_DOUBLE_EQ((recovered.total-explicit_mask.total).norm(),0.);
    for (int d=0;d<8;++d)
        EXPECT_EQ(noise.detectors[d].map_coefficient,explicit_mask.noise.detectors[d].map_coefficient);
    mask.setOnes();
    const auto later=overlap_case(mask,overlap_channels);
    EXPECT_TRUE(later.overlap_losses.empty());
    EXPECT_TRUE(later.noise.detectors[2].map_coefficient);
}

TEST(PointOverlap, ExactBoundaryAndDeterministicTies) {
    auto mask=PtcMask::Ones(240,8).eval();
    mask.bottomRows(120).col(1).setZero();
    mask.topRows(120).col(2).setZero();
    // Equal support: channel 14 is lower than 70, despite coming second.
    auto fit=overlap_case(mask,overlap_channels);
    ASSERT_EQ(fit.overlap_losses.size(),1u);
    EXPECT_EQ(fit.overlap_losses[0].column,2u);
    mask(119,2)=1;
    fit=overlap_case(mask,overlap_channels);
    ASSERT_EQ(fit.overlap_losses.size(),1u);
    EXPECT_EQ(fit.overlap_losses[0].column,1u);
    EXPECT_EQ(fit.overlap_losses[0].zero_overlap,0u);
    mask(118,2)=1;
    EXPECT_TRUE(overlap_case(mask,overlap_channels).overlap_losses.empty());
}

TEST(PointOverlap, CannotHideBadIdentityOrUnrelatedSolverFailure) {
    auto mask=PtcMask::Ones(240,8).eval();
    auto solver=request();
    solver.iteration_limit=1;
    const auto failed=overlap_case(mask,overlap_channels,solver);
    EXPECT_FALSE(failed.noise.fit.converged);
    EXPECT_TRUE(failed.overlap_losses.empty());
    mask.bottomRows(120).col(1).setZero();
    mask.topRows(120).col(2).setZero();
    auto duplicate=overlap_channels;
    duplicate[1]=duplicate[2];
    EXPECT_THROW(overlap_case(mask,duplicate),std::invalid_argument);
    const auto retry=overlap_case(mask,overlap_channels,solver);
    EXPECT_EQ(retry.overlap_losses.size(),1u);
    EXPECT_FALSE(retry.noise.fit.converged);
    EXPECT_EQ(retry.noise.fit.stopping_reason,"iteration-limit-not-converged");
    EXPECT_EQ(retry.noise.cleaned.retained,0u);
}

TEST(PtcInverseNoise, WindowSupportRechecksPeerSupportAndPreservesNumericalFailures) {
    const auto policy=PointWindowSupport::per_band_33_percent_v1;
    auto x=fixture();
    auto mask=PtcMask::Ones(x.rows(),x.cols()).eval(),free=mask;
    // Detector 7 has two reference pairs, both shared with detector 6.
    // Detector 6 initially has three pairs. After 7 leaves, it has only one.
    free.block(0,0,2,6).setZero();free.rightCols(2).setZero();
    free.block(0,6,3,1).setOnes();free.block(0,7,2,1).setOnes();
    const auto result=inverse_noise_ptc(x,mask,free,request(1),"segment",PointWeighting::inverse_noise,policy);
    EXPECT_EQ(result.detectors[7].reference_count,2u);
    EXPECT_EQ(result.detectors[6].reference_count,1u);
    EXPECT_FALSE(result.detectors[6].map_coefficient);
    const auto short_map=fixture(4,8);
    const auto four=PtcMask::Ones(4,8).eval();
    EXPECT_THROW(inverse_noise_ptc(short_map,four,four,request(9),"invalid rank",PointWeighting::inverse_noise,policy),std::invalid_argument);
    const auto short_fit=inverse_noise_ptc(short_map,four,four,request(4),"short physical segment",PointWeighting::inverse_noise,policy);
    for (const auto &e:short_fit.detectors) {
        EXPECT_EQ(e.window_exclusion,"insufficient-segment-rows-for-centered-rank");
        EXPECT_EQ(e.reference_count,4u);
    }
    x.setConstant(4.);
    const auto flat=inverse_noise_ptc(x,mask,mask,request(1),"segment",PointWeighting::inverse_noise,policy);
    EXPECT_FALSE(flat.fit.converged);
    for (const auto &e:flat.detectors) {
        EXPECT_TRUE(e.window_exclusion.empty());EXPECT_EQ(e.reference_reason,"constant-or-nonfinite-reference");
    }
    x(0,7)=NAN;
    EXPECT_THROW(inverse_noise_ptc(x,mask,free,request(1),"segment",PointWeighting::inverse_noise,policy),std::invalid_argument);
}

TEST(SharedProcessing, MaskedDetectorProjectionMatchesIndependentCovariance) {
    // Channels 0..4 train. Channel 5 is excluded by the APT, 6 lacks two donors.
    Eigen::MatrixXd x=fixture(80,7);
    Eigen::MatrixXd k=x.array().sin();
    Eigen::Matrix<bool,Eigen::Dynamic,Eigen::Dynamic> skip(80,7);
    skip.setConstant(false);
    skip(5,0)=skip(31,3)=true;
    skip.col(6).setConstant(true);
    skip(0,6)=false;
    Eigen::VectorXd flags=Eigen::VectorXd::Zero(7);
    flags[5]=1;
    x(5,0)=1e12;
    x(31,3)=std::numeric_limits<double>::quiet_NaN();
    k(5,0)=-5e9;
    x.col(5).setConstant(-1e11);
    Eigen::MatrixXd cov(5,5);
    for(int i=0;i<5;++i)for(int j=0;j<5;++j) {
        double sum=0;
        int n=0;
        for(int t=0;t<80;++t)if(!skip(t,i) && !skip(t,j)) {
            sum+=x(t,i)*x(t,j);
            ++n;
        }
        cov(i,j)=sum/(n-1.);
    }
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> oracle(cov);
    const auto v=oracle.eigenvectors().rightCols(2).eval();
    const auto out=ptc_detector_group(x,skip,flags,2,k);
    ASSERT_EQ(out.basis.cols(),2);
    for(int t=0;t<80;++t)for(int d=0;d<7;++d) {
        double y=x(t,d),r=k(t,d);
        if(d<5 && !skip(t,d)) for(int j=0;j<5;++j)if(!skip(t,j)) {
            y-=v.row(d).dot(v.row(j))*x(t,j);
            r-=v.row(d).dot(v.row(j))*k(t,j);
        }
        if(std::isnan(y))EXPECT_TRUE(std::isnan(out.signal(t,d)));
        else EXPECT_NEAR(y,out.signal(t,d),1.e-8);
        EXPECT_NEAR(r,out.response(t,d),1.e-8);
    }
}

TEST(SharedProcessing, CompleteDataAgreeAcrossProjectionPolicies) {
    const auto x=fixture(240,8);
    PtcMask use=PtcMask::Ones(240,8);
    PtcPrepared p;
    PtcFit fit;
    auto req=request();
    const auto ordinary=ptc_clean(x,use,req,"complete",p,fit);
    ASSERT_TRUE(fit.converged);
    const auto detector=ptc_detector_group(p.centered,
        Eigen::Matrix<bool,Eigen::Dynamic,Eigen::Dynamic>::Constant(240,8,false),
        Eigen::VectorXd::Zero(8),2,{});
    EXPECT_LT((ordinary.values-detector.signal).cwiseAbs().maxCoeff(),1.e-9);
    req.projection=PtcProjection::masked_orthogonal;
    EXPECT_THROW(ptc_learn(p,req),std::invalid_argument);
}

TEST(SharedProcessing, ReferenceAndMapWeightsMatchWeightedPipeline) {
    auto x=fixture();
    PtcMask use=PtcMask::Ones(x.rows(),x.cols()),off=use;
    const auto ref=ptc_reference_noise(x,use,off);
    const auto actual=run(x);
    ASSERT_EQ(ref.size(),actual.detectors.size());
    for(std::size_t j=0;j<ref.size();++j) {
        const auto &e=actual.detectors[j];
        ASSERT_TRUE(ref[j].reference_variance && e.remaining_variance && e.map_coefficient);
        EXPECT_EQ(ref[j].reference_variance,e.reference_variance);
        EXPECT_DOUBLE_EQ(*e.map_coefficient,1./std::max(*ref[j].reference_variance,*e.remaining_variance));
    }
    EXPECT_DOUBLE_EQ(ptc_map_coefficient(4.,1.),.25);
    EXPECT_DOUBLE_EQ(ptc_map_coefficient(4.,8.),.125);
    EXPECT_THROW(ptc_map_coefficient(0.,1.),std::invalid_argument);
    off.resize(1,1);
    EXPECT_THROW(ptc_reference_noise(x,use,off),std::invalid_argument);
}

TEST(SharedProcessing, ProtectionUnitsEdgesAndSecondCenter) {
    const auto degrees=SourceDisks::tangent_degrees(15.);
    const double radius=15.*std::acos(-1.)/(180.*3600.);
    const auto radians=SourceDisks::tangent_radians(radius,SourceCenter{0,0},SourceCenter{5*radius,0});
    for(double r:{0.,.999,1.001,2.}) {
        EXPECT_EQ(degrees.source_free(0,r*15./3600.),radians.source_free(0,r*radius));
    }
    EXPECT_FALSE(degrees.source_free(15./3600.,0));
    EXPECT_TRUE(radians.source_free(radius,0));
    EXPECT_FALSE(radians.source_free(5.*radius,0));
    EXPECT_FALSE(radians.source_free(std::numeric_limits<double>::quiet_NaN(),0));
}

TEST(SharedProcessing, FeedbackUsesOnlyOriginalAndSurvivingSupport) {
    PtcMatrix data=PtcMatrix::Constant(4,2,20);
    PtcMask use=PtcMask::Ones(4,2);
    use(2,0)=0;
    data(2,0)=std::numeric_limits<double>::quiet_NaN();
    PtcMatrix model=PtcMatrix::Constant(4,2,7.);
    const auto residual=FruitResidual::subtract("test",data,use,model,PtcMask::Ones(4,2));
    PtcApplied filtered;
    filtered.values=residual->values();
    filtered.causes=(use==0).cast<std::uint8_t>();
    filtered.causes(3,0)=4;
    filtered.values(3,0)=0;
    model.setConstant(-5);
    const auto total=residual->rejoin(filtered);
    EXPECT_EQ(total(1,0),20.);
    EXPECT_EQ(total(2,0),0.);
    EXPECT_EQ(total(3,0),0.);
    filtered.causes(2,0)=0;
    EXPECT_THROW(residual->rejoin(filtered),std::logic_error);
}

TEST(SharedProcessing, InitialMapAndFeedbackBudgetsAgree) {
    auto step=FruitPass::from_map_count(0,5);
    for(int i=0;i<5;++i) {
        const auto feedback=FruitPass::from_feedback_count(i,4);
        EXPECT_EQ(step.index(),i);
        EXPECT_EQ(step.terminal(),feedback.terminal());
        EXPECT_EQ(step.uses_previous(),i!=0);
        if(i<4)step=step.next();
    }
    EXPECT_THROW(step.next(),std::logic_error);
    EXPECT_TRUE(FruitPass::from_feedback_count(0,0).terminal());
    EXPECT_THROW(FruitPass::from_feedback_count(5,4),std::invalid_argument);
    EXPECT_THROW(FruitPass::from_map_count(0,0),std::invalid_argument);
}
