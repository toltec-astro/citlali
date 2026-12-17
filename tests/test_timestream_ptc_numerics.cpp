#include <citlali/core/pipeline/timestream_ptc_numerics.h>
#include <Eigen/SVD>
#include <Eigen/Eigenvalues>
#include <gtest/gtest.h>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <random>
using namespace citlali::pipeline;
namespace {
PtcMatrix fixture(int n=120,int d=12) {
    PtcMatrix x(n,d);
    for(int t=0;t<n;++t)for(int j=0;j<d;++j)
        x(t,j)=10+j+std::sin(.07*t)*(1+.1*j)+std::cos(.13*t)*std::sin(.9*j)+.05*std::sin(.31*t+.62*j*j);
    return x;
}
PtcSolverRequest request(){PtcSolverRequest r;r.rank=2;r.relative_objective_tolerance=1e-7;return r;}
}
TEST(PtcNumerics, CompleteDataMatchesSvdAndDoesNotRestoreMean) {
    const auto x=fixture();auto p=PtcPrepared::prepare(x,PtcMask::Ones(x.rows(),x.cols()));auto fit=ptc_learn(p,request());
    ASSERT_TRUE(fit.converged)<<fit.stopping_reason;
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(p.centered,Eigen::ComputeThinV);
    const Eigen::MatrixXd b=svd.matrixV().leftCols(2);
    auto a=ptc_apply(p,fit);
    EXPECT_LT((a.values-(p.centered-p.centered*b*b.transpose())).norm(),1e-9);
    EXPECT_LT(a.values.colwise().mean().norm(),1e-12);EXPECT_EQ(a.retained,x.size());
    EXPECT_EQ(a.factorizations,1);EXPECT_EQ(a.factor_reuses,x.rows()-1);
}
TEST(PtcNumerics, IncompleteRowsAndGoodPartsOfFlaggedDetectorsContribute) {
    auto x=fixture();auto mask=PtcMask::Ones(x.rows(),x.cols()).eval();
    for(int t=0;t<x.rows();++t)mask(t,t%12)=0;
    auto p=PtcPrepared::prepare(x,mask);EXPECT_EQ(p.complete_times,0);EXPECT_EQ(p.eligible_count,120*11);
    auto f=ptc_learn(p,request());ASSERT_TRUE(f.converged)<<f.stopping_reason;
    auto modified=x;modified(4,3)+=100.;auto q=PtcPrepared::prepare(modified,mask);auto g=ptc_learn(q,request());
    EXPECT_NE(p.mean[3],q.mean[3]);EXPECT_GT((f.basis*f.basis.transpose()-g.basis*g.basis.transpose()).norm(),.01);
    EXPECT_EQ(ptc_apply(p,f).retained,120*11);
}
TEST(PtcNumerics, ExcludedDonorValuesIncludingNonfiniteNeverEnterArithmetic) {
    auto x=fixture();auto mask=PtcMask::Ones(x.rows(),x.cols()).eval();mask.block(20,2,15,2).setZero();
    auto p=PtcPrepared::prepare(x,mask);auto r=request();auto f=ptc_learn(p,r);auto a=ptc_apply(p,f);
    for(int t=20;t<35;++t){x(t,2)=NAN;x(t,3)=t%2?INFINITY:-INFINITY;}
    auto q=PtcPrepared::prepare(x,mask);auto g=ptc_learn(q,r);auto b=ptc_apply(q,g);
    EXPECT_EQ((p.mean-q.mean).norm(),0);EXPECT_EQ((f.basis-g.basis).norm(),0);EXPECT_EQ((a.values-b.values).norm(),0);
    EXPECT_EQ(a.retained,b.retained);EXPECT_EQ(a.causes(25,2),1);
    mask(25,2)=1;EXPECT_THROW(PtcPrepared::prepare(x,mask),std::invalid_argument);
}
TEST(PtcNumerics, NonconvergenceAndDeficiencyDoNotSwitchMethodsOrReduceRank) {
    auto x=fixture();auto m=PtcMask::Ones(x.rows(),x.cols()).eval();m.block(0,0,25,4).setZero();
    auto p=PtcPrepared::prepare(x,m);auto r=request();r.iteration_limit=1;auto f=ptc_learn(p,r);
    EXPECT_FALSE(f.converged);EXPECT_EQ(f.stopping_reason,"iteration-limit-not-converged");EXPECT_EQ(f.request.method,PtcMethod::observed_als);
    EXPECT_EQ(ptc_apply(p,f).retained,0);
    r=request();r.rank=13;EXPECT_FALSE(ptc_learn(p,r).converged);
    m.col(0).setZero();auto q=PtcPrepared::prepare(x,m);r=request();auto failed=ptc_learn(q,r);
    EXPECT_FALSE(failed.converged);EXPECT_EQ(failed.stopping_reason,"insufficient-pairwise-initialization-overlap");
}
TEST(PtcNumerics, FrozenMaskedResponseIsSameLocalLinearOperator) {
    auto x=fixture();auto m=PtcMask::Ones(x.rows(),x.cols()).eval();m.block(0,0,2,11).setZero();
    auto p=PtcPrepared::prepare(x,m);auto r=request();r.method=PtcMethod::pairwise_covariance;auto f=ptc_learn(p,r);ASSERT_TRUE(f.converged);
    PtcMatrix h=fixture()/30.;auto response=ptc_response(p,f,h);auto baseline=ptc_apply(p,f);
    auto perturbed=p;perturbed.centered+=h;auto injected=ptc_apply(perturbed,f);
    EXPECT_EQ(response.causes(0,11),4);EXPECT_EQ(response.retained,baseline.retained);
    EXPECT_LT((injected.values-baseline.values-response.values).norm(),1e-11);
    h(0,0)=NAN;EXPECT_EQ(ptc_response(p,f,h).causes(0,11),4);
    h(3,0)=NAN;EXPECT_EQ(ptc_response(p,f,h).causes(3,1),8);
}
TEST(PtcNumerics, PairwiseUsesDetectorMeansAndOverlapMinusOne) {
    auto x=fixture();auto mask=PtcMask::Ones(x.rows(),x.cols()).eval();mask.block(10,2,17,1).setZero();
    auto p=PtcPrepared::prepare(x,mask);auto r=request();r.method=PtcMethod::pairwise_covariance;auto f=ptc_learn(p,r);
    ASSERT_TRUE(f.converged);Eigen::MatrixXd c(x.cols(),x.cols());
    for(int d=0;d<x.cols();++d)for(int e=0;e<x.cols();++e) {
        double sum=0;int count=0;
        for(int t=0;t<x.rows();++t)if(mask(t,d)&&mask(t,e)){sum+=(x(t,d)-p.mean[d])*(x(t,e)-p.mean[e]);++count;}
        c(d,e)=sum/(count-1);
    }
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(c);const Eigen::MatrixXd b=eig.eigenvectors().rightCols(2);
    EXPECT_LT((b*b.transpose()-f.basis*f.basis.transpose()).norm(),1e-12);
}
TEST(PtcNumerics, UnsupportedLargeRankAndOneTimeRemainBoundedFailures) {
    auto x=fixture(1);auto p=PtcPrepared::prepare(x,PtcMask::Ones(x.rows(),x.cols()));auto r=request();r.rank=100000000;
    auto f=ptc_learn(p,r);EXPECT_FALSE(f.converged);auto a=ptc_apply(p,f);EXPECT_EQ(a.retained,0);EXPECT_EQ(a.causes(0,0),2);
}

TEST(PtcNumerics, UnresolvedCutoffDegeneracyDoesNotChooseArbitrarySubspace) {
    PtcMatrix x(6,3);x<<1,0,0,-1,0,0,0,1,0,0,-1,0,0,0,1,0,0,-1;
    auto p=PtcPrepared::prepare(x,PtcMask::Ones(6,3));auto r=request();r.rank=2;
    for(auto method:{PtcMethod::observed_als,PtcMethod::pairwise_covariance}) {
        r.method=method;auto f=ptc_learn(p,r);EXPECT_FALSE(f.converged);
        EXPECT_EQ(f.stopping_reason,"unresolved-eigenspace-cutoff-degeneracy");EXPECT_EQ(ptc_apply(p,f).retained,0);
    }
    r.rank=3;EXPECT_TRUE(ptc_learn(p,r).converged);
}

TEST(PtcNumerics, MaskedCountCovarianceMatchesCompletePcaAndKeepsSignedSpectrum) {
    auto x=fixture();auto p=PtcPrepared::prepare(x,PtcMask::Ones(x.rows(),x.cols()));
    auto r=request();r.method=PtcMethod::masked_covariance_count;auto f=ptc_learn(p,r);
    ASSERT_TRUE(f.converged)<<f.stopping_reason;
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(p.centered,Eigen::ComputeThinV);
    Eigen::MatrixXd b=svd.matrixV().leftCols(r.rank);
    EXPECT_LT((b*b.transpose()-f.basis*f.basis.transpose()).norm(),1e-10);
    EXPECT_LT((ptc_apply(p,f).values-(p.centered-p.centered*b*b.transpose())).norm(),1e-9);
    EXPECT_EQ(f.signed_spectrum.size(),12);EXPECT_EQ(f.overlap_counts,std::vector<std::size_t>{120});
    EXPECT_LE(f.eigen_relative_residual,f.eigen_residual_tolerance);
    EXPECT_EQ(f.iterations,0);
}
TEST(PtcNumerics, MaskedCountUsesEveryEligiblePairAndDoesNotRepairIndefiniteness) {
    auto x=fixture();auto mask=PtcMask::Ones(x.rows(),x.cols()).eval();
    for(int t=0;t<120;++t)mask(t,t%12)=0;
    for(int t=0;t<120;++t)x(t,t%12)=NAN;
    const auto p=PtcPrepared::prepare(x,mask);auto r=request();r.method=PtcMethod::masked_covariance_count;
    auto f=ptc_learn(p,r);ASSERT_TRUE(f.converged)<<f.stopping_reason;EXPECT_EQ(p.complete_times,0);
    Eigen::MatrixXd c(12,12);
    for(int d=0;d<12;++d)for(int e=0;e<12;++e){double sum=0;int n=0;
        for(int t=0;t<120;++t)if(mask(t,d)&&mask(t,e)){sum+=p.centered(t,d)*p.centered(t,e);++n;}
        c(d,e)=sum/n;}
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(c);Eigen::MatrixXd b=eig.eigenvectors().rightCols(2);
    EXPECT_LT((b*b.transpose()-f.basis*f.basis.transpose()).norm(),1e-10);
    EXPECT_LT(f.signed_spectrum.front(),0);EXPECT_GT(f.negative_to_positive_power,0);
    EXPECT_EQ(ptc_apply(p,f).retained,p.eligible_count);
}
TEST(PtcNumerics, MaskedCountUnsupportedPairsAndNoPositivePowerFailWithoutFallback) {
    auto x=fixture();auto m=PtcMask::Ones(x.rows(),x.cols()).eval();m.col(0).setZero();m(0,0)=m(1,0)=1;
    auto r=request();r.method=PtcMethod::masked_covariance_count;
    auto p=PtcPrepared::prepare(x,m);auto f=ptc_learn(p,r);
    EXPECT_FALSE(f.converged);EXPECT_EQ(f.stopping_reason,"masked-covariance-unsupported-pair-overlap");EXPECT_EQ(ptc_apply(p,f).retained,0);
    x.setConstant(7);p=PtcPrepared::prepare(x,PtcMask::Ones(x.rows(),x.cols()));f=ptc_learn(p,r);
    EXPECT_FALSE(f.converged);EXPECT_EQ(f.stopping_reason,"masked-covariance-too-few-positive-eigenvalues");
}
TEST(PtcNumerics, WarmInitializerResolvesCurrentObjectiveAndRejectsForeignState) {
    auto x=fixture();auto m=PtcMask::Ones(x.rows(),x.cols()).eval();m.block(20,2,15,2).setZero();
    auto p=PtcPrepared::prepare(x,m);auto r=request();auto f=ptc_learn(p,r);ASSERT_TRUE(f.converged);
    auto warm=PtcWarmStart::from_converged(f,m,"run/REF/rank2/nw11/segment0/ordered-detectors");
    x(5,4)+=.2;auto q=PtcPrepared::prepare(x,m);auto g=ptc_learn(q,r,&warm,warm.scope);
    ASSERT_TRUE(g.converged)<<g.stopping_reason;EXPECT_GE(g.iterations,2);EXPECT_GT(g.objective.size(),2);
    EXPECT_EQ(g.covariance_seconds,0);EXPECT_EQ(g.decomposition_seconds,0);EXPECT_NE(q.mean[4],p.mean[4]);
    EXPECT_LE(g.objective.back(),g.objective.front());EXPECT_EQ(ptc_apply(q,g).retained,q.eligible_count);
    auto wrong=ptc_learn(q,r,&warm,"run/C-core-plus/rank2/nw11/segment0/ordered-detectors");EXPECT_FALSE(wrong.converged);
    auto altered=m;altered(0,0)=0;auto other=PtcPrepared::prepare(x,altered);EXPECT_FALSE(ptc_learn(other,r,&warm,warm.scope).converged);
    r.relative_objective_tolerance*=2;EXPECT_FALSE(ptc_learn(q,r,&warm,warm.scope).converged);
    f.converged=false;EXPECT_THROW(PtcWarmStart::from_converged(f,m,"scope"),std::invalid_argument);
}

namespace {
PtcSolverRequest detector_request(PtcEigensolve solver) {
    PtcSolverRequest r;
    r.method=PtcMethod::pairwise_covariance;
    r.projection=PtcProjection::masked_orthogonal;
    r.rank=3;
    r.eigensolve=solver;
    return r;
}

struct DetectorFixture {
    PtcMatrix signal,kernel;
    PtcMask use;
    explicit DetectorFixture(int d,bool seven=false) : signal(512,d),kernel(512,d),use(512,d) {
        std::mt19937 rng(130337);
        std::normal_distribution<double> noise;
        for(int t=0;t<512;++t) {
            const double x=noise(rng),y=noise(rng),z=noise(rng);
            for(int j=0;j<d;++j) {
                use(t,j)=t!=37 && (t+7*j)%113>=4;
                signal(t,j)=use(t,j) ? 1.e-9*(3*x+y*std::sin(.3*j)+.5*z*std::cos(.4*j)
                                             +.12*noise(rng)) : NAN;
                if(seven && use(t,j))for(int mode=0;mode<4;++mode)
                    signal(t,j)+=1.e-9*(.4-.07*mode)*std::sin((.55+.12*mode)*j)
                                 *std::cos((.22+.1*mode)*t);
                kernel(t,j)=use(t,j) ? std::exp(-.01*std::pow(t-130-j%80,2)) : NAN;
            }
        }
    }
};

void compare_detector_fit(const PtcPrepared &p,const PtcMatrix &kernel,
                          const PtcFit &dense,const PtcFit &candidate) {
    ASSERT_TRUE(dense.converged)<<dense.stopping_reason;
    ASSERT_TRUE(candidate.converged)<<candidate.stopping_reason;
    EXPECT_TRUE(candidate.selected_eigenvalues.isApprox(dense.selected_eigenvalues,1.e-10));
    EXPECT_LT((candidate.basis*candidate.basis.transpose()-
               dense.basis*dense.basis.transpose()).norm(),1.e-10);
    const auto compare=[](const PtcApplied &a,const PtcApplied &b) {
        EXPECT_EQ(a.retained,b.retained);
        EXPECT_TRUE((a.causes==b.causes).all());
        EXPECT_TRUE(a.values.isApprox(b.values,1.e-9));
    };
    compare(ptc_apply(p,dense),ptc_apply(p,candidate));
    compare(ptc_response(p,dense,kernel),ptc_response(p,candidate,kernel));
}
}

TEST(PtcNumerics, DetectorLeadingModesPreserveMaskedSignalAndKernel) {
    for(bool seven:{false,true})for(int d:{32,64,128,256,512}) {
        SCOPED_TRACE(d);
        SCOPED_TRACE(seven);
        DetectorFixture data(d,seven);
        const auto p=PtcPrepared::prepare(data.signal,data.use,PtcPrepared::Centering::already_centered);
        const auto dense=ptc_learn(p,detector_request(PtcEigensolve::full));
        const auto candidate=ptc_learn(p,detector_request(PtcEigensolve::leading));
        compare_detector_fit(p,data.kernel,dense,candidate);
        EXPECT_EQ(candidate.initialization,d<64 ? dense.initialization :
                  "pairwise-covariance-leading-three-v1");
        const auto guarded=ptc_learn(p,detector_request(PtcEigensolve::leading_plus_four));
        compare_detector_fit(p,data.kernel,dense,guarded);
        if(seven || d<64) {
            EXPECT_EQ(guarded.initialization,d<64 ? dense.initialization :
                      "pairwise-covariance-leading-seven-v1");
        }
        const auto group=ptc_detector_group(data.signal,(data.use==0).matrix(),
                                             Eigen::VectorXd::Zero(d),3,data.kernel);
        const auto control=ptc_detector_group(data.signal,(data.use==0).matrix(),
                    Eigen::VectorXd::Zero(d),3,data.kernel,PtcEigensolve::full);
        EXPECT_STREQ(control.stats.route,"dense");
        EXPECT_EQ(group.stats.supplied,d);
        EXPECT_EQ(group.stats.active,d);
        EXPECT_EQ(group.stats.eligible,p.eligible_count);
        if(seven)EXPECT_STREQ(group.stats.route,d<64 ? "dense" : "seven");
        EXPECT_TRUE(group.eigenvalues.isApprox(dense.selected_eigenvalues,1.e-10));
        EXPECT_TRUE(std::isnan(group.signal(37,0)));
        EXPECT_TRUE(std::isnan(group.response(37,0)));
        const auto clean=ptc_apply(p,dense);
        const auto response=ptc_response(p,dense,data.kernel);
        const PtcMatrix cleaned=(data.use!=0).select(group.signal,0.);
        const PtcMatrix projected=(data.use!=0).select(group.response,0.);
        const PtcMatrix reference=(data.use!=0).select(control.signal,0.);
        const PtcMatrix reference_kernel=(data.use!=0).select(control.response,0.);
        EXPECT_TRUE(cleaned.isApprox(reference,1.e-9));
        EXPECT_TRUE(projected.isApprox(reference_kernel,1.e-9));
        EXPECT_TRUE(cleaned.isApprox(clean.values,1.e-9));
        EXPECT_TRUE(projected.isApprox(response.values,1.e-9));
    }
}

TEST(PtcNumerics, DetectorCutoffTiesAndEmptyPowerUseOriginalSolver) {
    for(double fourth:{6.,5.999,0.}) {
        PtcMatrix x=PtcMatrix::Zero(64,64);
        if(fourth) {
            x.diagonal().setOnes();
            x.diagonal().head(4)<<8.,7.,6.,fourth;
        }
        const auto p=PtcPrepared::prepare(x,PtcMask::Ones(64,64),PtcPrepared::Centering::already_centered);
        const auto dense=ptc_learn(p,detector_request(PtcEigensolve::full));
        const auto candidate=ptc_learn(p,detector_request(PtcEigensolve::leading));
        ASSERT_TRUE(candidate.converged);
        EXPECT_EQ(candidate.initialization,dense.initialization);
        EXPECT_EQ(candidate.basis,dense.basis);
        const auto guarded=ptc_learn(p,detector_request(PtcEigensolve::leading_plus_four));
        ASSERT_TRUE(guarded.converged);
        EXPECT_EQ(guarded.initialization,dense.initialization);
        EXPECT_EQ(guarded.basis,dense.basis);
    }
}

TEST(PtcNumerics, DetectorLeadingModesUseAlgebraicOrderWithIndefiniteOverlap) {
    // Six channels share two opposite samples per pair. Their 6x6 block
    // has diagonal 10/9, off-diagonal -2, and a mode below -8.
    PtcMatrix x=PtcMatrix::Zero(80,64);
    PtcMask use=PtcMask::Zero(80,64);
    int row=0;
    for(int i=0;i<6;++i)for(int j=i+1;j<6;++j) {
        x(row,i)=x(row+1,j)=1.;
        x(row,j)=x(row+1,i)=-1.;
        use(row,i)=use(row,j)=use(row+1,i)=use(row+1,j)=1;
        row+=2;
    }
    for(int j=6;j<9;++j) {
        use(row,j)=use(row+1,j)=1;
        x(row,j)=std::sqrt(13.-j);
        row+=2;
    }
    use.block(row,9,2,55).setOnes();
    const auto p=PtcPrepared::prepare(x,use,PtcPrepared::Centering::already_centered);
    for(auto method:{PtcEigensolve::leading,PtcEigensolve::leading_plus_four}) {
        const auto candidate=ptc_learn(p,detector_request(method));
        ASSERT_TRUE(candidate.converged);
        EXPECT_TRUE(candidate.selected_eigenvalues.isApprox(Eigen::Vector3d(7.,6.,5.),1.e-10));
        EXPECT_LT(candidate.basis.topRows(6).norm(),1.e-10);
    }
}

// Opt in explicitly. Rotate execution order and discard one warm-up.
// Group time includes preparation, learning and both projections.
TEST(PtcNumerics, DISABLED_DetectorPcaTiming) {
    constexpr PtcEigensolve solvers[]={PtcEigensolve::full,PtcEigensolve::leading,
                                       PtcEigensolve::leading_plus_four};
    constexpr const char *names[]={"full","three","seven"};
    for(bool seven:{false,true})for(int d:{32,64,128,256,512}) {
        DetectorFixture data(d,seven);
        std::vector<double> solve[3],total[3];
        int partial_count[3]={};
        for(int repeat=0;repeat<10;++repeat) {
            for(int arm=0;arm<3;++arm) {
                const int i=(repeat+arm)%3;
                PtcPrepared p;
                PtcFit fit;
                const auto start=std::chrono::steady_clock::now();
                const auto signal=ptc_clean(data.signal,data.use,detector_request(solvers[i]),"",p,fit,
                                            PtcPrepared::Centering::already_centered);
                const auto response=ptc_response(p,fit,data.kernel);
                const double ms=std::chrono::duration<double,std::milli>(
                    std::chrono::steady_clock::now()-start).count();
                ASSERT_TRUE(fit.converged)<<fit.stopping_reason;
                ASSERT_EQ(signal.retained,p.eligible_count);
                ASSERT_EQ(response.retained,p.eligible_count);
                if(repeat==0)continue;
                partial_count[i]+=fit.initialization.find("pairwise-covariance-leading-")==0;
                solve[i].push_back(1000*fit.decomposition_seconds);
                total[i].push_back(ms);
            }
        }
        auto median=[](std::vector<double> v){std::sort(v.begin(),v.end());return v[v.size()/2];};
        for(int i=0;i<3;++i) {
            std::cout<<"input_modes="<<(seven?7:3)<<" detectors="<<d<<" requested="<<names[i]
                     <<" partial="<<partial_count[i]<<"/9 solve_ms="<<median(solve[i])
                     <<" group_ms="<<median(total[i])<<" group_speedup="<<median(total[0])/median(total[i])
                     <<'\n';
        }
    }
}
