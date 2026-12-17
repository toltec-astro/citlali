#pragma once
#include <citlali/core/timestream/beam_native_support.h>

#include <Eigen/Core>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Adapter for the explicit --beam-v3 packet entry point. UIDs here identify a
// row in the acquisition bound by the launch receipt. No cross-tune UID join.
namespace independent_beam {

inline void require(bool ok, const std::string &message) {
    if (!ok) throw std::runtime_error("BEAM input: " + message);
}

inline std::filesystem::path input(const char *name) {
    const char *value = std::getenv(name);
    require(value && std::filesystem::path(value).is_absolute(), name);
    return value;
}

struct Row { int uid, nw, channel, admitted, joint, column; };
struct Network {
    std::vector<Row> rows;
    std::size_t width = 0;
};
struct Site { int array, nw, channel; bool withhold; double az, el; };
struct Inputs {
    std::filesystem::path packets;
    std::map<int, Network> networks;
    std::map<int, Site> sites;
};

inline Inputs read_inputs() {
    Inputs result{input("BEAM_V3_PACKETS"), {}, {}};
    std::ifstream ledger(input("BEAM_V3_LEDGER"));
    std::string line, extra;
    std::getline(ledger, line);
    require(line == "uid nw channel admitted joint column", "unexpected acquisition ledger header");
    std::set<int> uids;
    while (std::getline(ledger, line)) {
        std::istringstream in(line);
        Row r{};
        require(bool(in >> r.uid >> r.nw >> r.channel >> r.admitted >> r.joint >> r.column)
                && !(in >> extra), "malformed acquisition ledger row");
        require(r.nw >= 0 && r.nw < 13 && r.uid >= 0 && uids.insert(r.uid).second,
                "invalid network or duplicate acquisition UID");
        auto &net = result.networks[r.nw];
        require(r.channel == static_cast<int>(net.rows.size()) &&
                (r.admitted == 0 || r.admitted == 1) && (r.joint == 0 || r.joint == 1),
                "invalid probe order or fit disposition");
        require(r.column == (r.admitted ? static_cast<int>(net.width) : -1), "unbound packet column");
        net.width += r.admitted;
        net.rows.push_back(r);
    }
    require(ledger.eof() && !ledger.bad() && !uids.empty(), "empty or truncated acquisition ledger");
    std::ifstream positions(input("BEAM_V3_SITES"));
    std::getline(positions, line);
    std::istringstream header(line);
    std::vector<std::string> names;
    for (std::string name; header >> name;) names.push_back(name);
    require(names == std::vector<std::string>{"uid","array","nw","channel","state","az_arcsec","el_arcsec"},
            "unexpected protection table header");
    while (std::getline(positions, line)) {
        std::istringstream in(line);
        int uid;
        std::string state;
        Site site{};
        require(bool(in >> uid >> site.array >> site.nw >> site.channel >> state >> site.az >> site.el)
                && !(in >> extra), "malformed protection table");
        site.withhold = state == "withhold";
        require((state == "protect" || site.withhold) && std::isfinite(site.az) && std::isfinite(site.el)
                && uids.count(uid) && result.sites.emplace(uid, site).second, "invalid protection identity");
    }
    require(positions.eof() && !positions.bad(), "unreadable protection table");
    return result;
}

// Internal columns survive per-scan Calib copies but are never appended to APT
// publication headers. Their values are derived solely from this occurrence.
inline constexpr auto center_az = "_commissioning_protect_az_arcsec";
inline constexpr auto center_el = "_commissioning_protect_el_arcsec";
inline constexpr auto excluded = "_commissioning_excluded";

template<class Calib, class Align>
void bind(Calib &cal, const Align &align, const Inputs &data, double min_spacing, const std::vector<Eigen::Index> &clock_ids) {
    static_assert(std::endian::native == std::endian::little && sizeof(double)==8 &&
                  std::numeric_limits<double>::is_iec559);
    const auto n = cal.n_dets;
    auto &apt = cal.apt;
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    apt[center_az] = Eigen::VectorXd::Constant(n,nan);
    apt[center_el] = Eigen::VectorXd::Constant(n,nan);
    apt[excluded] = Eigen::VectorXd::Zero(n);
    require(data.networks.size() == cal.nw_limits.size() &&
            align.network_times.size() == data.networks.size() && clock_ids.size() == data.networks.size(), "raw/APT network count mismatch");
    Eigen::Index offset = 0;
    for (const auto &[nw, net] : data.networks) {
        const auto [begin,end] = cal.nw_limits.at(nw);
        const auto slot = beam_clock_slot(clock_ids,nw);
        require(nw >= 0
                && begin == offset && end-begin == static_cast<Eigen::Index>(net.rows.size())
                && end <= n, "unexpected acquisition layout");
        offset = end;
        const auto &raw = align.network_times.at(slot);
        require(raw.size() > 1 && raw.allFinite() && std::is_sorted(raw.data(),raw.data()+raw.size()),
                "invalid raw network clock");
        const auto prefix = data.packets / ("nw" + std::to_string(nw));
        auto cells = static_cast<std::uintmax_t>(raw.size()) * net.width;
        require(std::filesystem::file_size(prefix/"0.xs.f64") == cells*sizeof(double)
                && std::filesystem::file_size(prefix/"0.ok.u8") == cells, "native packet dimensions");
        for (const auto &r : net.rows) {
            auto col = begin+r.channel;
            require(apt.at("uid")(col)==r.uid && apt.at("nw")(col)==nw &&
                    apt.at("kids_tone")(col)==r.channel, "acquisition APT row/packet mismatch");
            auto site = data.sites.find(r.uid);
            bool hold = !r.admitted;
            if (site != data.sites.end()) {
                const auto &s = site->second;
                require(s.array==apt.at("array")(col) && s.nw==nw && s.channel==r.channel,
                        "protect/withhold row does not match actual acquisition APT");
                hold = hold || s.withhold;
                if (!s.withhold) { apt[center_az](col) = s.az; apt[center_el](col) = s.el; }
            }
            apt[excluded](col) = hold;
            if (hold) apt.at("flag")(col) = 1;
            // Jointly solved components already account for their close tones.
            // Preserve the historical spacing decision for independent fits.
            const auto &f=apt.at("tone_freq");
            double spacing=std::numeric_limits<double>::infinity();
            if (col>begin) spacing=std::min(spacing,std::abs(f(col)-f(col-1)));
            if (col+1<end) spacing=std::min(spacing,std::abs(f(col+1)-f(col)));
            apt.at("duplicate_tone")(col) = !r.joint && spacing<min_spacing;
        }
    }
    require(offset==n,"incomplete acquisition detector coverage");
}

template<class T>
std::vector<T> read_rows(const std::filesystem::path &file, std::size_t first, std::size_t count) {
    std::ifstream stream(file,std::ios::binary);
    require(stream.is_open(),"cannot open " + file.string());
    stream.seekg(static_cast<std::streamoff>(first*sizeof(T)));
    std::vector<T> data(count);
    if (count) stream.read(reinterpret_cast<char*>(data.data()),static_cast<std::streamsize>(count*sizeof(T)));
    require(bool(stream),"incomplete " + file.string());
    return data;
}

template<class Rtc, class Align, class Calib, class Selected, class Ambiguous>
void consume_selected_rows(Rtc &r,const Align &a,const Calib &cal,const Inputs &data,double fs,
                           const std::vector<Eigen::Index> &clock_ids, Selected selected, Ambiguous ambiguous) {
    require(fs>0 && std::isfinite(fs),"invalid sampling rate");
    auto &x=r.scans.data;
    auto &flags=r.flags.data;
    const auto start=r.scan_indices.data(2), stop=r.scan_indices.data(3);
    require(start>=0 && stop>=start && stop<a.common_time.size() && stop-start+1==x.rows()
            && flags.rows()==x.rows() && flags.cols()==x.cols(),"sample window mismatch");
    const double half=.5/fs;
    for (const auto &[nw,net] : data.networks) {
        const auto &raw=a.network_times.at(beam_clock_slot(clock_ids,nw));
        const auto [begin,end]=cal.nw_limits.at(nw);
        Eigen::Matrix<bool,Eigen::Dynamic,Eigen::Dynamic> native=flags.middleCols(begin,end-begin);
        flags.middleCols(begin,end-begin).setConstant(true);
        auto first=raw.data(), last=first+raw.size();
        auto lower=std::lower_bound(first,last,a.common_time(start)-half);
        auto upper=std::upper_bound(lower,last,a.common_time(stop)+half);
        if (lower==upper || !net.width) continue;
        const auto base=static_cast<std::size_t>(lower-first)*net.width;
        const auto count=static_cast<std::size_t>(upper-lower)*net.width;
        auto dir=data.packets/("nw"+std::to_string(nw));
        auto values=read_rows<double>(dir/"0.xs.f64",base,count);
        auto valid=read_rows<unsigned char>(dir/"0.ok.u8",base,count);
        const auto &ineligible=cal.apt.at(excluded);
        std::vector<std::pair<int,Eigen::Index>> active;
        active.reserve(net.width);
        for (const auto &probe : net.rows) {
            const auto col=begin+probe.channel;
            if (probe.admitted && !ineligible(col)) active.emplace_back(probe.column,col);
        }
        for (Eigen::Index i=0; i<x.rows(); ++i) {
            auto t=a.common_time(start+i);
            auto k=std::lower_bound(lower,upper,t-half);
            if (k==upper || std::abs(*k-t)>=half) continue;
            if (k+1<upper && *(k+1)<t+half) {
                ambiguous(nw,i);
                continue;
            }
            if (!selected(nw,i,k-first,*k,t)) continue;
            auto row=static_cast<std::size_t>(k-lower)*net.width;
            for (const auto &[column,col] : active) {
                auto j=row+column;
                if (valid[j]>1 || (valid[j] && !std::isfinite(values[j])))
                    throw std::runtime_error("Invalid physical x sample");
                if (!valid[j] || native(i,col-begin)) continue;
                x(i,col)=values[j];
                flags(i,col)=false;
            }
        }
    }
}

// Only the archived input-ledger fixture has a packet-only Chunk type.
template<class Rtc, class Align, class Calib>
requires (!requires(Rtc r) { r.beam_native_support; })
void consume(Rtc &r,const Align &a,const Calib &cal,const Inputs &data,double fs,const std::vector<Eigen::Index> &clock_ids) {
    consume_selected_rows(r,a,cal,data,fs,clock_ids,[](auto...){return true;},[](auto...){});
}

template<class Rtc, class Align, class Calib>
void consume(Rtc &r,const Align &a,const Calib &cal,const Inputs &data,double fs,
             const BeamObservationTiming &timing) {
    auto support = std::make_shared<BeamScanSupport>(timing,data,cal,r.scans.data.rows());
    consume_selected_rows(r,a,cal,data,fs,timing.network_ids,[&](int nw, Eigen::Index i, Eigen::Index row,
                                              double native_time, double grid_time) {
        return support->assign(timing,nw,i,row,native_time,grid_time);
    },[&](int nw,Eigen::Index i) { support->mark_ambiguous(nw,i); });
    support->evaluate(timing);
    r.beam_native_support = std::move(support);
}

template<class Apt, class Func>
void for_excluded(const Apt &apt,Func action) {
    const auto &held=apt.at(excluded);
    for (Eigen::Index i=0;i<held.size();++i) {
        if (held(i)) {
            require(apt.at("flag")(i)!=0,"excluded row lost its APT flag");
            action(i);
        }
    }
}

} // namespace independent_beam
