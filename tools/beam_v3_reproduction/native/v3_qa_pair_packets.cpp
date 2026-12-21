// Export accepted optical x and the physical sample mask on each padded raw scan.
#include <kids/io/toltec.h>
#include <kids/reduce/timestream.h>
#include <yaml-cpp/yaml.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <vector>
#include "v3_checked_binding.h"

namespace kr = kids::reduce;
namespace ki = kids::io;
namespace fs = std::filesystem;
using I = kr::Index;
using Route = YAML::Node;
constexpr double nan_value = std::numeric_limits<double>::quiet_NaN();
static_assert(std::endian::native == std::endian::little && sizeof(double) == 8);

template<typename T>
void binary(const fs::path &path, const std::vector<T> &values) {
    std::ofstream f(path, std::ios::binary);
    f.exceptions(std::ios::failbit | std::ios::badbit);
    f.write(reinterpret_cast<const char *>(values.data()), values.size()*sizeof(T));
    f.close();
}

template<typename V, typename T>
I index_of(const V &values, const T &id) {
    const auto it=std::find(values.begin(),values.end(),id);
    if (it==values.end()) throw std::runtime_error("Missing required channel or resonator");
    return it-values.begin();
}

void replay(const Route &req, const fs::path &folder) {
    const auto raw_path=req["raw"].as<std::string>();
    const auto cal=ki::read_model_params_header(raw_path,0,ki::resolve_stubs(req["stubs"],raw_path));
    if (cal.model.name=="S21WithGainLinTrend" || cal.model.version!=2)
        throw std::runtime_error("Expected V3 nonlinear physical calibration");
    ki::ToltecAcquisition acq(raw_path);
    const auto &channels=acq.info().channels;
    const auto norm=kr::iq_normalization(acq.info().accumlen.value(),cal.accumlen.value());
    const auto packets=acq.packet_counts().value();
    const kr::TimeStreamSolver solver(cal,channels);
    const auto policy=kr::SampleAcceptance::physical;
    const auto exclude=kr::sample_exclusion_mask(policy);
    const auto routes=req["detectors"];
    const size_t cols=routes.size();
    std::vector<I> column(cols);
    std::set<std::string> selected;
    for (size_t i=0;i<cols;++i) {
        Route d=routes[i];
        column[i]=index_of(channels,d["channel"].as<I>());
        if (d["apt_flag"].as<int>()!=0)
            throw std::runtime_error("Packet selection contains a pre-excluded detector");
        if (d["group"]) selected.insert(d["group"].as<std::string>());
    }
    const std::vector<std::string> groups(selected.begin(),selected.end());
    for (const auto &scan:req["scans"]) {
        const I lo=scan["first"].as<I>(), hi=scan["last"].as<I>();
        const auto prefix=folder/std::to_string(scan["scan"].as<int>());
        const auto raw=acq.read({lo,hi+1},channels);
        const I n=raw.i.rows();
        kr::Matrix x(n,channels.size()),r(n,channels.size());
        kr::Mask flags(n,channels.size());
        kr::SolveWorkspace work;
        kr::solve_into(raw.i,raw.q,solver,norm,x,r,flags,work,policy);
        std::vector<kr::JointTimeStreamResult> joint;
        if (!groups.empty()) {
            std::vector<bool> reset(n,false);
            for (I s=1;s<n;++s) reset[s]=packets.at(lo+s)-packets.at(lo+s-1)!=1u;
            joint=kr::solve_joint_timestream(raw.i,raw.q,solver,norm,nullptr,reset,.25,groups);
        }
        std::map<std::string,const kr::JointTimeStreamResult*> by_group;
        for (const auto &g:joint) {
            check_joint_calibration(req["groups"][g.calibration.group_id],g.calibration);
            by_group.emplace(g.calibration.group_id,&g);
        }
        std::vector<std::uint8_t> good(n*cols);
        std::vector<double> values(n*cols,nan_value);
        for (size_t i=0;i<cols;++i) {
            Route d=routes[i];
            const I c=column[i];
            const bool apt=d["apt_flag"].as<int>()==0;
            const kr::JointTimeStreamResult *g=nullptr;
            I component=0;
            if (d["group"]) {
                g=by_group.at(d["group"].as<std::string>());
                const auto &a=g->calibration;
                const I p=index_of(a.channels,d["channel"].as<I>());
                component=p*a.resonator_ids.size()+index_of(a.resonator_ids,d["resonator"].as<std::string>());
                if (d["tone_freq"].as<double>()!=a.model.probes(p))
                    throw std::runtime_error("APT joint coordinate frequency differs");
            }
            for (I s=0;s<n;++s) {
                const size_t at=s*cols+i;
                const double v=g?g->x(s,component):x(s,c);
                auto f=g?g->flags(s):flags(s,c);
                if (!std::isfinite(v) && !(f&exclude)) f|=kr::nonfinite_output;
                good[at]=apt && std::isfinite(v) && !(f&exclude);
                values[at]=v;
            }
        }
        binary(prefix.string()+".ok.u8",good);
        binary(prefix.string()+".xs.f64",values);
    }
}

int main(int argc,char **argv) {
    try {
        if (argc!=3) throw std::runtime_error("Expected network request file and raw output directory");
        replay(YAML::LoadFile(argv[1]),argv[2]);
    } catch (const std::exception &e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
