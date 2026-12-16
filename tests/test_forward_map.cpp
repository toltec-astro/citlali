#include <citlali/core/mapmaking/forward_map.h>
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <future>
#include <limits>

using namespace citlali::mapmaking;
namespace {
const ForwardMapGrid grid{2,3,"fixture-exact-AST-grid"};
const std::string domain="fixture-PTC-publication-ordered-occurrences";
auto op(std::vector<ForwardMapMember> members, double cut=0) {
    return ForwardMapOperator::resolve(grid,domain,6,std::move(members),{cut,{}});
}
}

TEST(ForwardMap, HalfOpenCentersEdgesAndOrientation) {
    EXPECT_EQ(containing_pixel(grid,0.5,0.5),0);
    EXPECT_EQ(containing_pixel(grid,1,1),0);
    EXPECT_EQ(containing_pixel(grid,1.5,1),1);
    EXPECT_EQ(containing_pixel(grid,3,2),5);
    EXPECT_EQ(containing_pixel(grid,std::nextafter(3.5,0.),1),2);
    EXPECT_FALSE(containing_pixel(grid,3.5,1));
    EXPECT_FALSE(containing_pixel(grid,1,2.5));
    EXPECT_FALSE(containing_pixel(grid,std::nextafter(0.5,0.),1));
    EXPECT_FALSE(containing_pixel(grid,NAN,1));
    EXPECT_FALSE(containing_pixel(grid,1,INFINITY));
}
TEST(ForwardMap, IndependentUnequalCoefficientCalculation) {
    // N=2*(-3)+1*6=0, Q=3: a measured zero, whereas pixel 1 is absent.
    const auto a=op({{0,0,2},{1,0,1},{3,4,0.5}});
    const std::array<double,6> z{-3,6,NAN,-8,INFINITY,NAN};
    const auto r=a.apply(domain,z);
    EXPECT_EQ(a.output_rows(),(std::vector<std::size_t>{0,4}));
    EXPECT_EQ(r.numerator,(std::vector<double>{0,0,0,0,-4,0}));
    EXPECT_EQ(a.normalization(),(std::vector<double>{3,0,0,0,0.5,0}));
    EXPECT_EQ(r.signal,(std::vector<double>{0,-8}));
    EXPECT_EQ(a.contributing_hits(),(std::vector<std::uint64_t>{2,0,0,0,1,0}));
}
TEST(ForwardMap, ConstantAndDeltaSameLinearCompanionOperator) {
    const auto a=op({{0,0,1},{1,0,3},{3,4,2}});
    const std::array<double,6> constant{7,7,NAN,7,NAN,NAN};
    EXPECT_EQ(a.apply(domain,constant).signal,(std::vector<double>{7,7}));
    const std::array<double,6> delta{0,4,NAN,0,NAN,NAN};
    EXPECT_EQ(a.apply(domain,delta).signal,(std::vector<double>{3,0}));
    const std::array<double,6> sum{7,11,NAN,7,NAN,NAN};
    EXPECT_EQ(a.apply(domain,sum).signal,(std::vector<double>{10,7}));
}
TEST(ForwardMap, ExplicitSupportSeparatesNormalizationAndScience) {
    const auto a=op({{0,0,1},{1,1,5},{2,2,10}},0.5);
    EXPECT_EQ(a.reference_normalization(),10);
    EXPECT_EQ(a.reference_index(),2);
    EXPECT_EQ(a.normalization_support(),(std::vector<std::uint8_t>{1,1,1,0,0,0}));
    EXPECT_EQ(a.science_support(),(std::vector<std::uint8_t>{0,1,1,0,0,0}));
    EXPECT_EQ(a.output_rows(),(std::vector<std::size_t>{1,2}));
}
TEST(ForwardMap, SmallPopulationSelectorAndEmptySupport) {
    // Independently tabulated zero-based order statistic for N=1..16,
    // including the first two departures from simply taking the maximum.
    const std::array<std::size_t,16> expected{0,1,2,3,4,5,6,7,7,8,9,10,11,12,13,14};
    for(std::size_t n=1;n<=expected.size();++n) {
        std::vector<ForwardMapMember> members;
        for(std::size_t i=0;i<n;++i)members.push_back({i,i,double(i+1)});
        auto a=ForwardMapOperator::resolve({1,n,"grid"},domain,n,members,{0,{}});
        EXPECT_EQ(a.reference_index(),expected[n-1]);
    }
    auto a=op({});
    EXPECT_EQ(a.reference_normalization(),0); EXPECT_FALSE(a.reference_index());
    EXPECT_TRUE(a.output_rows().empty());
    const std::array<double,6> absent{NAN,NAN,NAN,NAN,NAN,NAN};
    EXPECT_TRUE(a.apply(domain,absent).signal.empty());
    auto cut=ForwardMapOperator::resolve(grid,domain,6,{{0,0,1}},{2,"fixture-owner-same-cut-scope"});
    EXPECT_TRUE(cut.output_rows().empty()); // numerical no-row result, never a map product
}
TEST(ForwardMap, BadPlanAndPayloadNeverMutateResolvedOperator) {
    for(double c:std::array<double,4>{-1.,NAN,INFINITY,2.}) EXPECT_THROW(op({},c),std::invalid_argument);
    for(double c:std::array<double,4>{0.,-1.,NAN,INFINITY}) EXPECT_THROW(op({{0,0,c}}),std::invalid_argument);
    EXPECT_THROW(op({{0,0,1},{0,1,1}}),std::invalid_argument);
    EXPECT_THROW(op({{6,0,1}}),std::invalid_argument);
    EXPECT_THROW(op({{0,6,1}}),std::invalid_argument);
    auto a=op({{0,0,1}});
    const auto original=a.normalization();
    const std::array<double,6> bad{NAN,0,0,0,0,0};
    EXPECT_THROW(a.apply(domain,bad),std::invalid_argument);
    EXPECT_THROW(a.apply("same-shape-foreign-parent",bad),std::invalid_argument);
    EXPECT_THROW(a.apply(domain,std::span<const double>{bad.data(),5}),std::invalid_argument);
    EXPECT_EQ(a.normalization(),original);
}
TEST(ForwardMap, OverflowIsFailureNotSanitizedZero) {
    const double big=std::numeric_limits<double>::max();
    EXPECT_THROW(op({{0,0,big},{1,0,big}}),std::overflow_error);
    auto a=op({{0,0,2}});
    const std::array<double,6> values{big,0,0,0,0,0};
    EXPECT_THROW(a.apply(domain,values),std::overflow_error);
    EXPECT_EQ(a.normalization()[0],2);
    const double tiny=std::numeric_limits<double>::denorm_min();
    auto b=op({{0,0,tiny}});
    const std::array<double,6> half{0.5,0,0,0,0,0};
    EXPECT_THROW(b.apply(domain,half),std::overflow_error);
    EXPECT_THROW(op({{0,0,tiny}},0.5),std::overflow_error);
}
TEST(ForwardMap, NonzeroSubnormalRoundingCannotChangeConstantOrSupport) {
    const double tiny=std::numeric_limits<double>::denorm_min();
    const auto a=op({{0,0,tiny}});
    // These used to return 1, 2, 2 (and their negatives) instead of failing.
    for (double z:std::array<double,6>{0.75,1.5,2.5,-0.75,-1.5,-2.5}) {
        const std::array<double,6> values{z,0,0,0,0,0};
        EXPECT_THROW(a.apply(domain,values),std::overflow_error);
    }
    for (double z:std::array<double,5>{0,1,2,-1,-2}) {
        const std::array<double,6> values{z,0,0,0,0,0};
        EXPECT_EQ(a.apply(domain,values).signal,(std::vector<double>{z}));
    }
    // Reference*cut rounds to a nonzero subnormal, or threshold/10 does.
    EXPECT_THROW(op({{0,0,100*tiny}},0.751),std::overflow_error);
    EXPECT_THROW(op({{0,0,15*tiny}},1),std::overflow_error);
    EXPECT_NO_THROW(op({{0,0,100*tiny}},0.5));
    // Also catch an inexact result rounded up to the minimum normal value.
    const double normal=std::numeric_limits<double>::min();
    const auto edge=op({{0,0,normal}});
    const std::array<double,6> almost_one{std::nextafter(1.,0.),0,0,0,0,0};
    EXPECT_THROW(edge.apply(domain,almost_one),std::overflow_error);
}
TEST(ForwardMap, NormalizationRejectsInexactSubnormalButPreservesExact) {
    const double tiny=std::numeric_limits<double>::denorm_min();
    // Products and sums are exact: numerator=3*tiny, denominator=2.
    const auto a=op({{0,0,1},{1,0,1}});
    const std::array<double,6> inexact{tiny,2*tiny,0,0,0,0};
    EXPECT_THROW(a.apply(domain,inexact),std::overflow_error);
    const std::array<double,6> exact{tiny,tiny,0,0,0,0};
    EXPECT_EQ(a.apply(domain,exact).signal,(std::vector<double>{tiny}));
    const std::array<double,6> zero{tiny,-tiny,0,0,0,0};
    EXPECT_EQ(a.apply(domain,zero).signal,(std::vector<double>{0}));
}
TEST(ForwardMap, OrderBlockAssemblyAndConcurrentReadOnlyApplication) {
    std::vector<ForwardMapMember> members{{0,0,1},{1,0,1},{2,0,1},{3,2,1}};
    auto a=op(members);std::reverse(members.begin(),members.end());auto b=op(members);
    const std::array<double,6> values{1e16,1,-1e16,3,NAN,NAN};
    EXPECT_EQ(a.apply(domain,values).signal,b.apply(domain,values).signal);
    auto first=std::async(std::launch::async,[&]{return a.apply(domain,values);});
    auto second=std::async(std::launch::async,[&]{return a.apply(domain,values);});
    EXPECT_EQ(first.get().signal,second.get().signal);
}
TEST(ForwardMap, OriginalFootprintsUnionAndDoNotFollowDescendantPixels) {
    const std::vector<ForwardMapOriginal> originals{{4,0.25},{1,0.5},{5,0},{std::nullopt,1}};
    const std::vector<ForwardMapAncestor> ancestry{{0,true,false},{0,true,true},{0,true,true},
        {1,true,false},{2,true,true},{3,true,true}};
    const auto r=accumulate_original_footprints(grid,"ALIGN-exact-original-domain",originals,ancestry);
    EXPECT_EQ(r.upstream_eligible,(std::vector<double>{0,0.5,0,0,0.25,0}));
    EXPECT_EQ(r.retained,(std::vector<double>{0,0,0,0,0.25,0}));
    EXPECT_THROW(accumulate_original_footprints(grid,"",originals,ancestry),std::invalid_argument);
    const std::vector<ForwardMapAncestor> foreign{{4,true,true}}, invalid{{0,false,true}};
    EXPECT_THROW(accumulate_original_footprints(grid,"originals",originals,foreign),std::invalid_argument);
    EXPECT_THROW(accumulate_original_footprints(grid,"originals",originals,invalid),std::invalid_argument);
}

#include <citlali/core/pipeline/ptc_map_handoff.h>
using namespace citlali::pipeline;
namespace {
auto published_segment(bool empty=false) {
    PtcMapPublicationIdentity id{"q","application","CAL","RTC","processing","observation","segment","support",0,0,1,{"detector-A","detector-B"},{3,5}};
    PtcMatrix values(2,2);values<<1,2,3,NAN;
    PtcMask causes(2,2);causes<<0,0,0,1;if(empty)causes.setConstant(1);
    return PtcMapPublication::bind_verified_segment(id,values,causes,true);
}
}
TEST(PtcMapHandoff, ExplicitUniformSelectionExactSupportAndRequest) {
    const auto q=published_segment();
    const auto g=PtcUniformCoefficients::publish(q,{"owner-selection",std::string(PtcUniformCoefficients::family)},"g","support");
    ASSERT_TRUE(g);EXPECT_EQ(q->retained(),3);
    auto admitted=ValUniformHandoffEvaluator::evaluate(*g,q,0,0,true);EXPECT_TRUE(admitted.pass());EXPECT_EQ(g->value(admitted,0,0),1);
    EXPECT_FALSE(g->value(admitted,0,1)); // a decision cannot move between occurrences
    EXPECT_FALSE(ValUniformHandoffEvaluator::evaluate(*g,q,0,0,false).realized);
    EXPECT_FALSE(ValUniformHandoffEvaluator::evaluate(*g,q,1,1,true).applicable);
    EXPECT_FALSE(ValUniformHandoffEvaluator::evaluate(*g,published_segment(),0,0,true).structurally_bound);
    EXPECT_FALSE(PtcUniformCoefficients::publish(published_segment(true),{"selection",std::string(PtcUniformCoefficients::family)},"empty","support"));
    for(const auto &selection:std::vector<UniformSelection>{{"wrong","other-family"},{"missing",std::nullopt},{"conflicting",std::string(PtcUniformCoefficients::family),true}}) {
        const auto bad=PtcUniformCoefficients::publish(q,selection,"g-other","support");
        auto decision=ValUniformHandoffEvaluator::evaluate(*bad,q,0,0,true);EXPECT_TRUE(decision.realized);EXPECT_FALSE(decision.pass());
        decision.restrictions.fill(UniformFact::true_value);EXPECT_FALSE(bad->value(decision,0,0));
    }
    const auto bad=PtcUniformCoefficients::publish(q,{"selection",std::string(PtcUniformCoefficients::family)},"bad","wrong-support");
    EXPECT_FALSE(ValUniformHandoffEvaluator::evaluate(*bad,q,0,0,true).pass());
}
TEST(PtcMapHandoff, FourValuedFidelityAndStructuralFailures) {
    using F=UniformFact;
    EXPECT_EQ(uniform_all(std::array{F::conflict,F::unknown,F::false_value}),F::false_value);
    EXPECT_EQ(uniform_all(std::array{F::conflict,F::unknown}),F::conflict);
    EXPECT_EQ(uniform_all(std::array{F::true_value,F::unknown}),F::unknown);
    const auto q=published_segment();auto id=q->identity();
    id.slots={3,3};EXPECT_THROW(PtcMapPublication::bind_verified_segment(id,q->values(),q->causes(),true),std::invalid_argument);
    id=q->identity();id.detectors={"same","same"};EXPECT_THROW(PtcMapPublication::bind_verified_segment(id,q->values(),q->causes(),true),std::invalid_argument);
    id=q->identity();id.rank=0;EXPECT_THROW(PtcMapPublication::bind_verified_segment(id,q->values(),q->causes(),true),std::invalid_argument);
    EXPECT_THROW(PtcMapPublication::bind_verified_segment(q->identity(),q->values(),q->causes(),false),std::invalid_argument);
}

#include <citlali/core/mapmaking/forward_map_admission.h>
#include <citlali/core/pipeline/val_map_handoff.h>
TEST(ForwardMapAdmission, ExactParentsAndSeparateProducerAndMapDecisions) {
    const auto q=published_segment();const auto g=PtcUniformCoefficients::publish(q,{"selection",std::string(PtcUniformCoefficients::family)},"g","support");
    MapCoordinateParent ast{q->identity().publication,q->identity().cal_parent,q->identity().rtc_grid,q->identity().detectors,q->identity().slots};
    const auto use=ValMapAdmission::bind(q,g,ast);
    EXPECT_TRUE(use.at(0,0,cal_available).pass());
    auto rejected=use.at(0,0,cal_direct_replacement_or_exclusion);EXPECT_TRUE(rejected.coefficient_qc.pass());EXPECT_FALSE(rejected.pass());
    rejected.eligible=true;EXPECT_FALSE(rejected.pass()); // public axes cannot forge evaluator seal
    EXPECT_FALSE(use.at(1,1,cal_available).pass());EXPECT_FALSE(use.at(0,0,cal_available,false).realized);
    ast.slots={3,6};EXPECT_THROW(ValMapAdmission::bind(q,g,ast),std::invalid_argument);
    ast.slots=q->identity().slots;ast.rtc_grid="foreign";EXPECT_THROW(ValMapAdmission::bind(q,g,ast),std::invalid_argument);
}
TEST(ForwardMap, AstCenteredTanGridPreservesOrientationAndMargin) {
    const auto w=AstRtcTanGrid::centered(1.,0.5,2.,4./3600,2./3600);
    EXPECT_EQ(w.columns,7);EXPECT_EQ(w.rows,5);EXPECT_EQ(w.crpix1,4);EXPECT_EQ(w.crpix2,3);
    auto [x,y]=w.continuous_pixel(2./3600,2./3600);EXPECT_DOUBLE_EQ(x,3);EXPECT_DOUBLE_EQ(y,4);
    EXPECT_THROW(AstRtcTanGrid::centered(1,0.5,0,0,0),std::invalid_argument);
}

TEST(ForwardMap, SourceOffsetAltAzUsesCorrectedElevationAndTelescopeCorrections) {
    NativeTelescopeData d;
    auto v=[](double a,double b){Eigen::VectorXd x(2);x<<a,b;return x;};
    d["TelTime"]=v(10,12);d["TelAzAct"]=v(2*pi+0.42,2*pi+0.44);
    d["SourceAz"]=v(.4,.42);d["TelElAct"]=v(.62,.66);d["SourceEl"]=v(.6,.64);
    d["TelAzCor"]=v(.001,.003);d["TelElCor"]=v(.01,.01);
    const RawTelescopeTrajectory tr(d);
    NativePointingOffsetModel offsets({{"az",v(2,4)},{"alt",v(-3,-1)}},v(10,12));
    const auto times=v(10,11);
    auto s=evaluate_ast_rtc_schedule(tr,offsets,0,0,times,AstRtcMapFrame::delta_source_altaz);
    const auto xy=s.detector_tangent_deg(5,7);
    for(int i=0;i<2;++i){const double el=.61+.02*i;
        const double az=.02*std::cos(el)-(.001+.001*i)+(std::cos(el)*5-std::sin(el)*7+2+i)*pi/180/3600;
        const double alt=.01+(std::cos(el)*7+std::sin(el)*5-3+i)*pi/180/3600;
        EXPECT_NEAR(xy(i,0),az*180/pi,1e-12);EXPECT_NEAR(xy(i,1),alt*180/pi,1e-12);
        EXPECT_NEAR(s.elevation_deg[i],el*180/pi,1e-13);
    }
    EXPECT_TRUE(s.detector_tangent_deg(NAN,0).array().isNaN().all());
    EXPECT_EQ(tr.telescope_data().at("TelAzAct")[0],2*pi+.42);
    auto bad=d;bad.erase("SourceAz");
    EXPECT_THROW(evaluate_ast_rtc_schedule(RawTelescopeTrajectory(bad),offsets,0,0,times,AstRtcMapFrame::delta_source_altaz),std::invalid_argument);
    EXPECT_THROW(evaluate_ast_rtc_schedule(tr,offsets,0,0,v(9,11),AstRtcMapFrame::delta_source_altaz),std::invalid_argument);
    const auto grid=AstRtcTanGrid::source_offset(1,2./3600,3./3600);
    EXPECT_EQ(grid.crval1_deg,0);EXPECT_EQ(grid.crval2_deg,0);EXPECT_EQ(grid.cdelt1_deg,-1./3600);
}
TEST(ForwardMap, SourceOffsetZeroAndDetectorRotationSign) {
    auto v=[](double a){return Eigen::VectorXd::Constant(2,a).eval();};
    NativeTelescopeData d{{"TelTime",v(1)},{"TelAzAct",v(.7)},{"SourceAz",v(.7)},
      {"TelElAct",v(pi/2)},{"SourceEl",v(pi/2)},{"TelAzCor",v(0)},{"TelElCor",v(0)}};
    d["TelTime"][1]=2;
    NativePointingOffsetModel off({{"az",v(0)},{"alt",v(0)}},d["TelTime"]);
    const auto s=evaluate_ast_rtc_schedule(RawTelescopeTrajectory(d),off,0,0,d["TelTime"],AstRtcMapFrame::delta_source_altaz);
    EXPECT_TRUE(s.detector_tangent_deg(0,0).isZero());
    const auto xy=s.detector_tangent_deg(4,3);
    EXPECT_NEAR(xy(0,0)*3600,-3,1e-14);EXPECT_NEAR(xy(0,1)*3600,4,1e-14);
    EXPECT_TRUE(s.outside_source_radius(0,0,35).isZero());
    EXPECT_TRUE((s.outside_source_radius(36,0,35)==1).all());
    EXPECT_TRUE((s.outside_source_radius(43,0,42.5)==1).all());
    EXPECT_TRUE((s.outside_source_radius(51,0,50)==1).all());
    EXPECT_TRUE(s.outside_source_radius(NAN,0,35).isZero());
    EXPECT_THROW(s.outside_source_radius(0,0,0),std::invalid_argument);
    EXPECT_THROW(s.outside_source_radius(0,0,NAN),std::invalid_argument);
    auto wrong_frame=s;wrong_frame.frame=AstRtcMapFrame::fk5_tan;
    EXPECT_THROW(wrong_frame.outside_source_radius(0,0,35),std::invalid_argument);
}

#include "../src/citlali/cli/point_native_schedule.h"
#include <citlali/core/pipeline/rtc_point_bright.h>

TEST(PointBright, ProtectionUsesNetworkTimeOnBothSlews) {
    auto pair=[](double a,double b){Eigen::VectorXd v(2);v<<a,b;return v;};
    for(bool forward:{true,false}) {
        NativeTelescopeData d;
        d["TelTime"]=pair(0,1);
        d["TelAzAct"]=forward?pair(.4,.402):pair(.402,.4);
        d["SourceAz"]=pair(.4,.4);
        d["TelElAct"]=d["SourceEl"]=pair(.6,.6);
        d["TelAzCor"]=d["TelElCor"]=pair(0,0);
        const RawTelescopeTrajectory trajectory(d);
        const NativePointingOffsetModel offsets({{"az",pair(0,0)},{"alt",pair(0,0)}},pair(0,1));
        for(double phase:{0.,.025}) {
            const double t=(forward?.09:.89)+phase;
            const std::array<double,4> native{-.1,t,t+.04,1.1};
            const auto s=point_bright::schedule(trajectory,offsets,7,11,
                [&](auto i){return native.at(i-7);});
            ASSERT_TRUE(s.sky);
            EXPECT_FALSE(s.has(7));EXPECT_FALSE(s.has(10));
            ASSERT_TRUE(s.has(8));ASSERT_TRUE(s.has(9));
            const auto xy=s.sky->detector_tangent_deg(0,0);
            point_bright::Sample p{t,3600*xy(0,0),3600*xy(0,1),0,0};
            EXPECT_EQ(point_bright::inside(p,35.),forward?(phase==0):(phase>0));
        }
    }
}

TEST(PointBright, PreserveIndependentVetoesAndControl) {
    using namespace point_bright;
    for(auto arm:{Arm::standard,Arm::spatial,Arm::optical}) {
        EXPECT_FALSE(retain(arm,eligible(Reason::optical,true,true,true)));
        EXPECT_FALSE(retain(arm,eligible(Reason::optical,false,false,true)));
        EXPECT_FALSE(retain(arm,eligible(Reason::optical,false,true,false)));
        for(auto reason:{Reason::outside,Reason::incomplete,Reason::unknown})
            EXPECT_FALSE(retain(arm,reason));
        EXPECT_EQ(retain(arm,Reason::optical),arm!=Arm::standard);
        EXPECT_EQ(retain(arm,Reason::spatial_only),arm==Arm::spatial);
    }
}

TEST(PointBright, OpticalRequiresResolvedPeakAndConsistentPair) {
    using namespace point_bright;
    for(double sign:{-1.,1.}) {
        std::vector<Sample> p;
        for(int i=-8;i<=8;++i) {
            double beam=sign*20*std::exp(-2.772588722239781*i*i/25.);
            p.push_back({i*.008192,sign*i,0,beam+.1*i,0});
        }
        EXPECT_TRUE(resembles_crossing(p,5,1,1,4,13));
        EXPECT_FALSE(resembles_crossing(p,5,1,1,1,5));
        p[5].r=200;
        EXPECT_FALSE(resembles_crossing(p,5,1,1,4,13));
        p[5].r=0;p[8].x=200;
        EXPECT_FALSE(resembles_crossing(p,5,1,1,4,13));
        p[8].time=p[7].time;
        EXPECT_FALSE(resembles_crossing(p,5,1,1,4,13));
    }
}
#include "../src/citlali/cli/cal_ast_frame.h"

TEST(PointSourceFrame, VaryingNeptune137574HeaderCannotSupplyACelestialCenter) {
    using citlali::cli::detail::cal_sky_center;
    // Both the original and the telescope file bound by the failed POINT run.
    Eigen::VectorXd ra(2), dec(2);
    ra << 0.035627136924286845, 0.035627137020075826;
    dec.setConstant(-0.00941079670284913);
    EXPECT_FALSE(cal_sky_center(ra, dec, true));
    EXPECT_THROW(cal_sky_center(ra, dec, false), std::invalid_argument);

    // An exactly fixed header remains an authoritative celestial center.
    ra[1] = ra[0];
    for (const bool horizontal_point : {false, true}) {
        const auto fixed = cal_sky_center(ra, dec, horizontal_point);
        ASSERT_TRUE(fixed);
        EXPECT_EQ(fixed->ra_rad, ra[0]);
        EXPECT_EQ(fixed->dec_rad, dec[0]);
    }

    dec[1] = std::nextafter(dec[0], 0.);
    EXPECT_FALSE(cal_sky_center(ra, dec, true));
    EXPECT_THROW(cal_sky_center(ra, dec, false), std::invalid_argument);
}

TEST(PointSourceFrame, InvalidHeaderDoesNotSelectHorizontalFallback) {
    using citlali::cli::detail::cal_sky_center;
    const Eigen::VectorXd fixed = Eigen::VectorXd::Zero(2);
    const Eigen::VectorXd empty;
    for (const bool horizontal_point : {false, true}) {
        EXPECT_THROW(cal_sky_center(empty, empty, horizontal_point), std::invalid_argument);
        Eigen::VectorXd ra = fixed;
        ra[1] = std::numeric_limits<double>::quiet_NaN();
        EXPECT_THROW(cal_sky_center(ra, fixed, horizontal_point), std::invalid_argument);
        Eigen::VectorXd dec = fixed;
        dec[1] = std::numeric_limits<double>::infinity();
        EXPECT_THROW(cal_sky_center(fixed, dec, horizontal_point), std::invalid_argument);
        dec[1] = 2.;
        EXPECT_THROW(cal_sky_center(fixed, dec, horizontal_point), std::invalid_argument);
        ra[1] = .1;
        const Eigen::VectorXd singleton = Eigen::VectorXd::Zero(1);
        EXPECT_THROW(cal_sky_center(ra, singleton, horizontal_point), std::invalid_argument);
    }
}

TEST(PointSourceFrame, OnlyDeclaredHorizontalPointCanProceedWithoutAFixedCenter) {
    using citlali::cli::detail::allows_horizontal_point_cal;
    auto request = YAML::Load("{development_reference: configurable-point-v1, mode: POINT, observation: 137574, subobservation: 0, scan: 2}");
    auto effective = YAML::Load(R"(
runtime: {reduction_type: pointing}
successor:
  schema: citlali-point-v2
  migration: replace-legacy-point-controls-v2
  map: {method: containing-pixel, frame: delta-source-AltAz}
)");
    EXPECT_TRUE(allows_horizontal_point_cal(request, 137574, 0, 2, effective));
    EXPECT_FALSE(allows_horizontal_point_cal(request, 137554, 0, 2, effective));
    auto other = YAML::Clone(request);
    other["rtc_source_probe"] = YAML::Load("{mode: diagnostic}");
    EXPECT_FALSE(allows_horizontal_point_cal(other, 137574, 0, 2, effective));
    other = YAML::Clone(request);
    other["mode"] = "SCIENCE";
    EXPECT_FALSE(allows_horizontal_point_cal(other, 137574, 0, 2, effective));
    other["development_reference"] = "configurable-science-bracket-m0-v1";
    EXPECT_FALSE(allows_horizontal_point_cal(other, 137574, 0, 2, effective));
    auto changed = YAML::Clone(effective);
    changed["successor"]["map"]["frame"] = "radec";
    EXPECT_FALSE(allows_horizontal_point_cal(request, 137574, 0, 2, changed));
    changed = YAML::Clone(effective);
    changed["successor"]["schema"] = "citlali-point-v1";
    EXPECT_FALSE(allows_horizontal_point_cal(request, 137574, 0, 2, changed));
}

TEST(PointSourceFrame, SavedCalRejectsChangedFrameOrFabricatedCenter) {
    using namespace citlali::cli::detail;
    const std::optional<CalSkyCenter> center{CalSkyCenter{.035, -.009}};
    YAML::Node horizontal;
    write_cal_ast_frame(horizontal, std::nullopt);
    ASSERT_EQ(horizontal["AST_frame"].as<std::string>(), "delta-source-AltAz");
    EXPECT_EQ(horizontal["AST_center_status"].as<std::string>(), "no-fixed-celestial-center-in-telescope-header");
    EXPECT_FALSE(horizontal["AST_center_ra_rad"].IsDefined());
    EXPECT_FALSE(horizontal["AST_center_dec_rad"].IsDefined());
    EXPECT_NO_THROW(require_cal_ast_frame(horizontal, std::nullopt));
    EXPECT_THROW(require_cal_ast_frame(horizontal, center), std::exception);
    auto tampered = YAML::Clone(horizontal);
    tampered["AST_center_ra_rad"] = center->ra_rad;
    EXPECT_THROW(require_cal_ast_frame(tampered, std::nullopt), std::exception);
    tampered = YAML::Clone(horizontal);
    tampered["AST_frame"] = "J2000-radec-gnomonic-tangent";
    EXPECT_THROW(require_cal_ast_frame(tampered, std::nullopt), std::exception);
    tampered = YAML::Clone(horizontal);
    tampered["AST_role"] = "foreign coordinate role";
    EXPECT_THROW(require_cal_ast_frame(tampered, std::nullopt), std::exception);
    tampered.remove("AST_role");
    EXPECT_THROW(require_cal_ast_frame(tampered, std::nullopt), std::exception);

    YAML::Node fixed;
    write_cal_ast_frame(fixed, center);
    EXPECT_EQ(fixed["AST_frame"].as<std::string>(), "J2000-radec-gnomonic-tangent");
    EXPECT_EQ(fixed["AST_method"].as<std::string>(), "bounded-v2-radec-gnomonic-detector-offset-v1");
    EXPECT_EQ(fixed["AST_coordinate_unit"].as<std::string>(), "degree");
    EXPECT_FALSE(fixed["AST_center_status"].IsDefined());
    EXPECT_EQ(fixed["AST_center_ra_rad"].as<double>(), center->ra_rad);
    EXPECT_EQ(fixed["AST_center_dec_rad"].as<double>(), center->dec_rad);
    EXPECT_NO_THROW(require_cal_ast_frame(fixed, center));
    EXPECT_THROW(require_cal_ast_frame(fixed, std::nullopt), std::exception);
    fixed["AST_center_dec_rad"] = 1.;
    EXPECT_THROW(require_cal_ast_frame(fixed, center), std::exception);
}

TEST(ForwardMap, WeightedPointPreservesRelativeNetworkPhaseAtMovingSourceMask) {
    NativeTelescopeData d;
    auto pair = [](double a, double b) { Eigen::VectorXd v(2); v << a,b; return v; };
    d["TelTime"] = pair(0, 1);
    d["TelAzAct"] = pair(.4, .4 + .002);
    d["SourceAz"] = pair(.4, .4);
    d["TelElAct"] = d["SourceEl"] = pair(.6, .6);
    d["TelAzCor"] = d["TelElCor"] = pair(0, 0);
    const RawTelescopeTrajectory trajectory(d);
    const NativePointingOffsetModel offsets({{"az",pair(0,0)},{"alt",pair(0,0)}}, pair(0,1));
    for (double phase : {0., .025}) {
        std::vector<double> native{.02+phase,.1+phase,.18+phase,.26+phase}, used;
        const auto s = citlali::cli::detail::weighted_point_native_schedule(
                native, 1, 2, 2, trajectory, offsets, 0, 0, used);
        ASSERT_EQ(used, (std::vector<double>{.1+phase,.26+phase}));
        const auto xy = s.source_offset.detector_tangent_deg(0, 0);
        const auto mask = s.source_offset.outside_source_radius(0, 0, 38.);
        for (int i = 0; i < 2; ++i) {
            const double xdeg = used[i] * .002 * std::cos(.6) * 180. / std::acos(-1.);
            EXPECT_NEAR(xy(i,0), xdeg, 1e-12);
            EXPECT_NEAR(xy(i,1), 0, 1e-12);
            EXPECT_EQ(mask[i], xdeg * 3600. > 38.);
        }
    }
}

TEST(ForwardMap, WeightedSciencePreservesRelativeNetworkPhaseAtMovingPointing) {
    NativeTelescopeData d;
    auto pair = [](double a, double b) { Eigen::VectorXd v(2); v << a,b; return v; };
    d["TelTime"] = pair(0,1);
    d["TelRa"] = pair(.4,.406);
    d["TelDec"] = d["ActParAng"] = pair(0,0);
    d["TelAzAct"] = pair(.4,.402);
    d["SourceAz"] = pair(.4,.4);
    d["TelElAct"] = d["SourceEl"] = pair(.6,.6);
    d["TelAzCor"] = d["TelElCor"] = pair(0,0);
    const RawTelescopeTrajectory trajectory(d);
    const NativePointingOffsetModel offsets({{"az",pair(0,0)},{"alt",pair(0,0)}}, pair(0,1));
    for (double phase : {0., .025}) {
        std::vector<double> native{.02+phase,.1+phase,.18+phase,.26+phase}, used;
        const auto pointing = citlali::cli::detail::weighted_point_native_schedule(
            native,1,2,2,trajectory,offsets,.4,0.,used,true);
        ASSERT_EQ(used, (std::vector<double>{.1+phase,.26+phase}));
        ASSERT_TRUE(pointing.celestial);
        const auto xy = pointing.celestial->detector_tangent_deg(0,0);
        for (int i=0; i<2; ++i) {
            EXPECT_NEAR(xy(i,0), std::tan(.006*used[i])*180/std::acos(-1.), 1e-12);
            EXPECT_NEAR(xy(i,1), 0, 1e-12);
        }
    }
}

namespace {
void check_weighted_native_map(bool science, bool center_available = true) {
    using citlali::cli::detail::weighted_point_native_schedule;
    using citlali::cli::detail::append_weighted_native_map_member;
    auto pair=[](double a,double b){Eigen::VectorXd x(2);x<<a,b;return x;};
    const double arcsec=std::acos(-1.)/(180.*3600.);
    constexpr double ra=.4, elevation=.6;
    // Deliberately different AltAz and celestial rates expose a frame mix-up.
    for (const int direction:{-1,1}) {
        SCOPED_TRACE(direction);
        NativeTelescopeData tel;
        tel["TelTime"]=pair(0.,1.);
        tel["TelAzAct"]=pair(.4,.4+direction*128.*arcsec/std::cos(elevation));
        tel["SourceAz"]=pair(.4,.4);
        tel["TelElAct"]=tel["SourceEl"]=pair(elevation,elevation);
        tel["TelRa"]=pair(ra,ra+direction*96.*arcsec);
        tel["TelDec"]=tel["ActParAng"]=tel["TelAzCor"]=tel["TelElCor"]=pair(0.,0.);
        const RawTelescopeTrajectory trajectory(tel);
        const NativePointingOffsetModel offsets({{"az",pair(0,0)},{"alt",pair(0,0)}},tel["TelTime"]);
        const auto wcs=science ? AstRtcTanGrid::centered(ra,0.,1.,100./3600.,2./3600.) :
                                 AstRtcTanGrid::source_offset(1.,100./3600.,2./3600.);
        const ForwardMapGrid grid{wcs.rows,wcs.columns,"native-two-phase-grid"};
        std::vector<double> values,expected_weight(grid.rows*grid.columns,0.),expected_signal(expected_weight.size(),0.);
        std::vector<ForwardMapMember> members;
        for (int nw=0;nw<2;++nw) {
            const double phase=nw/32.;
            std::vector<double> native{.01,.0625,.1,.125,.20,.25,.30,.375,.45,.5},assigned;
            for (std::size_t i=0;i<native.size();++i) {
                native[i]+=phase;
                if (nw==0 && i>=6) native[i]+=.125; // Missing native readout between physical occurrences.
            }
            const std::optional<AstRtcFk5Center> center =
                center_available ? std::optional{AstRtcFk5Center{ra,0.}} : std::nullopt;
            const auto pointing=weighted_point_native_schedule(native,1,2,5,trajectory,offsets,center,assigned,science);
            const PtcMatrix coordinates=pointing.map_coordinates(0.,0.);
            const auto network=std::to_string(nw), detector="physical-channel-"+network;
            // The segment starts at slot 1. Indexing by compact row after the
            // gap would move the surviving samples into the wrong pixels.
            PtcMapPublicationIdentity id{"ptc-"+network,"apply-"+network,"cal-"+network,
                "rtc-"+network,"processing","observation","physical-scan","support-"+network,
                nw,0,1,{detector},{1,2,3,4}};
            PtcMatrix data(4,1);
            for (int t=0;t<4;++t) data(t,0)=100*nw+t+1;
            auto causes=PtcMask::Zero(4,1).eval();
            std::vector<std::vector<std::uint16_t>> cal(1,std::vector<std::uint16_t>(5,cal_available));
            if (nw==0) causes(1,0)=1;
            else cal[0][4]=cal_rtc_unavailable;
            const auto q=PtcMapPublication::bind_verified_segment(id,data,causes,true);
            const double variance=nw ? 4. : 2.;
            PtcDetectorNoiseEvidence noise;
            noise.eligible_count=noise.source_free_count=noise.reference_count=noise.remaining_count=3;
            noise.reference_reason=noise.remaining_reason="available";
            noise.reference_variance=noise.remaining_variance=variance;
            noise.cleaning_coefficient=noise.map_coefficient=1./variance;
            const auto g=PtcEmpiricalCoefficients::publish(q,"coeff-"+network,"fit-"+network,
                {{detector,noise}},id.support_reference);
            const auto admission=ValEmpiricalMapAdmission::bind(q,g,
                {id.publication,id.cal_parent,id.rtc_grid,id.detectors,id.slots});
            for (std::size_t t=0;t<4;++t) {
                const auto pixel=append_weighted_native_map_member(*q,*g,admission,t,0,cal,coordinates,
                                                                   wcs,grid,true,values,members);
                const bool available=nw==0 ? t!=1 : t!=3;
                EXPECT_EQ(pixel.has_value(),available);
                // Analytic motion and network phase put every occurrence on a
                // distinct integer pixel, including the two absent ones.
                const auto seconds=(t+1)/8.+phase+((nw==0 && t>=2) ? .125 : 0.);
                const int shift=direction*std::lround((science ? 96. : 128.)*seconds);
                const auto column=static_cast<std::size_t>(static_cast<int>(grid.columns/2)-shift);
                const auto expected=(grid.rows/2)*grid.columns+column;
                if (available) {
                    ASSERT_TRUE(pixel);EXPECT_EQ(*pixel,expected);
                    ASSERT_LT(expected,expected_weight.size());
                    expected_weight[expected]=1./variance;expected_signal[expected]=data(t,0);
                }
            }
        }
        ASSERT_EQ(members.size(),6u);
        const auto map=ForwardMapOperator::resolve(grid,"two-native-networks",values.size(),std::move(members),{0,{}});
        const auto image=map.apply("two-native-networks",values);
        EXPECT_EQ(map.normalization(),expected_weight);
        ASSERT_EQ(map.contributing_hits().size(),expected_weight.size());
        std::vector<std::size_t> expected_rows;
        for (std::size_t p=0;p<expected_weight.size();++p) {
            EXPECT_EQ(map.contributing_hits()[p],expected_weight[p]>0. ? 1u : 0u);
            if (expected_weight[p]>0.) expected_rows.push_back(p);
        }
        ASSERT_EQ(expected_rows.size(),6u);
        ASSERT_EQ(map.output_rows(),expected_rows);
        ASSERT_EQ(image.signal.size(),expected_rows.size());
        for (std::size_t row=0;row<expected_rows.size();++row) {
            const auto pixel=expected_rows[row];
            EXPECT_DOUBLE_EQ(image.signal[row],expected_signal[pixel]) << "pixel " << pixel;
        }
    }
}
}

TEST(ForwardMap, WeightedPointMapsNativePhasesBothSlewsAndLeavesGap) {
    check_weighted_native_map(false);
}
TEST(ForwardMap, WeightedScienceMapsNativePhasesBothSlewsAndLeavesGap) {
    check_weighted_native_map(true);
}

TEST(PointSourceFrame, CenterlessNativePointMapsBothSlewsAndGapsWhileScienceRejects) {
    check_weighted_native_map(false, false);
    EXPECT_THROW(check_weighted_native_map(true, false), std::invalid_argument);
}
