#include <citlali/core/engine/kidsproc.h>
#include <citlali/core/engine/telescope.h>
#include <citlali/core/mapmaking/naive_mm.h>
#include <citlali/core/timestream/rtc/rtcproc.h>
#include <citlali/core/timestream/ptc/ptcproc.h>
#include <gtest/gtest.h>
#include <spdlog/sinks/stdout_color_sinks.h>

using Flags=Eigen::Matrix<bool,Eigen::Dynamic,Eigen::Dynamic>;
TEST(Gaps, FillPreservesMaskAndMeasurementsIsDeterministicAndHandlesEdges) {
    Eigen::MatrixXd x(20,4);
    for(int t=0;t<20;++t) for(int d=0;d<4;++d) x(t,d)=10+d+.1*t;
    Flags f=Flags::Zero(20,4);
    f.block(0,0,3,1).setOnes(); f.block(6,1,5,1).setOnes();
    f.block(17,2,3,1).setOnes(); f.col(3).setOnes();
    auto original=x; auto mask=f;
    x=f.select(Eigen::MatrixXd::Constant(20,4,1e30),x);
    auto y=x;
    Eigen::VectorXd response=Eigen::VectorXd::Ones(4),apt=Eigen::VectorXd::Zero(4);
    timestream::fill_gaps(x,f,response,apt,42);
    timestream::fill_gaps(y,f,response,apt,42);
    EXPECT_TRUE((f.array()==mask.array()).all()); EXPECT_EQ(x,y);
    EXPECT_TRUE(x.allFinite()); EXPECT_LT(x.cwiseAbs().maxCoeff(),100.);
    for(int t=0;t<20;++t) for(int d=0;d<4;++d) if(!f(t,d)) EXPECT_EQ(x(t,d),original(t,d));
    EXPECT_TRUE(x.col(3).isZero());
}

TEST(Gaps, FilterSupportIsExcludedAndUnrelatedSamplesAreUnchanged) {
    Eigen::MatrixXd a(30,1),b;
    for(int t=0;t<30;++t) a(t,0)=std::sin(.3*t);
    b=a; b(15,0)=500.;
    timestream::Filter filter{}; filter.n_terms=2;
    filter.filter=Eigen::VectorXd::Constant(5,.2);
    filter.convolve(a); filter.convolve(b);
    Flags flags=Flags::Zero(30,1); flags(15,0)=true;
    timestream::expand_filter_mask(flags,2);
    EXPECT_EQ(flags.count(),5);
    for(int t=0;t<30;++t) if(!flags(t,0)) EXPECT_EQ(a(t,0),b(t,0));
}

TEST(Gaps, PcaIgnoresFilledValuesAndReportsInsufficientSupport) {
    if(!spdlog::get("citlali_logger")) spdlog::stdout_color_mt("citlali_logger");
    Eigen::MatrixXd x(5,3); x<<1,1,1,2,2,2,3,3,3,4,4,4,5,5,5;
    Flags f=Flags::Zero(5,3); f(2,0)=true; f.row(4).setOnes();
    Eigen::MatrixXd basis=Eigen::MatrixXd::Constant(3,1,1/std::sqrt(3.));
    Eigen::VectorXd values=Eigen::VectorXd::Ones(1);
    Eigen::MatrixXd a=x,b=x; b(2,0)=1e20;
    timestream::Cleaner cleaner{}; cleaner.stddev_limit=0;
    auto rejected=cleaner.remove_eig_values<timestream::Cleaner::EigenBackend>(x,f,values,basis,a,1);
    cleaner.remove_eig_values<timestream::Cleaner::EigenBackend>(b,f,values,basis,b,1);
    EXPECT_TRUE(rejected(4)); EXPECT_EQ(rejected.count(),1);
    EXPECT_NEAR(a(2,1),0.,1e-12); EXPECT_NEAR(b(2,1),a(2,1),1e-12);
    EXPECT_NEAR(a(2,2),0.,1e-12); EXPECT_NEAR(b(2,2),a(2,2),1e-12);
}

TEST(Gaps, RtcFillFilterAndMapNeverGiveFilledSamplesWeight) {
    if(!spdlog::get("citlali_logger")) spdlog::stdout_color_mt("citlali_logger");
    const int n=24,nd=2;
    timestream::TCData<timestream::TCDataKind::RTC,Eigen::MatrixXd> raw{};
    raw.scans.data=Eigen::MatrixXd::Ones(n,nd); raw.scans.data(10,0)=1e15;
    raw.flags.data=Flags::Zero(n,nd); raw.flags.data(10,0)=true;
    raw.index.data=0; raw.scan_indices.data.resize(4); raw.scan_indices.data<<0,n-5,0,n-1;
    raw.tel_data.data["TelElAct"]=Eigen::VectorXd::Constant(n,.9);
    for(auto key:{"alt_phys","az_phys"}) raw.tel_data.data[key]=Eigen::VectorXd::Zero(n);
    for(auto key:{"alt","az"}) raw.pointing_offsets_arcsec.data[key]=Eigen::VectorXd::Zero(n);
    engine::Calib calib{}; calib.n_dets=nd; calib.n_arrays=1;
    calib.arrays=Eigen::VectorXI::Zero(1);
    calib.nw_limits[0]={0,nd}; calib.array_limits[0]={0,nd};
    for(auto key:{"flag","nw","array","x_t","y_t"}) calib.apt[key]=Eigen::VectorXd::Zero(nd);
    calib.apt["responsivity"]=Eigen::VectorXd::Ones(nd);
    timestream::RTCProc rtc{}; rtc.run_tod_filter=true; rtc.filter.n_terms=2;
    rtc.filter.filter=Eigen::VectorXd::Constant(5,.2);
    engine::Telescope telescope{};
    timestream::TCData<timestream::TCDataKind::PTC,Eigen::MatrixXd> out{};
    auto indices=rtc.run(raw,out,calib,telescope,1.,"detector");
    ASSERT_EQ(out.flags.data.col(0).count(),5); ASSERT_EQ(out.flags.data.col(1).count(),0);
    EXPECT_LT(out.scans.data.cwiseAbs().maxCoeff(),2.);
    out.weights.data=Eigen::VectorXd::Ones(nd);
    mapmaking::MapBuffer map{},coadd{}; map.n_rows=3;map.n_cols=3;map.pixel_size_rad=1.;map.map_grouping="detector";
    for(int d=0;d<nd;++d) {map.signal.push_back(Eigen::MatrixXd::Zero(3,3));map.weight.push_back(Eigen::MatrixXd::Zero(3,3));map.coverage.push_back(Eigen::MatrixXd::Zero(3,3));}
    mapmaking::NaiveMapmaker maker{}; std::string axes="altaz";
    maker.populate_maps_naive(out,map,coadd,indices,axes,calib.apt,1.,true,false);
    EXPECT_DOUBLE_EQ(map.weight[0].sum(),out.scans.data.rows()-5);
    EXPECT_DOUBLE_EQ(map.weight[1].sum(),out.scans.data.rows());
}
