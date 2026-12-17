#pragma once
#include <citlali/core/pipeline/ptc_inverse_noise.h>
#include <citlali/core/pipeline/source_disks.h>
#include <citlali/core/timestream/beam_native_support.h>
#include <cmath>
#include <map>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace citlali::pipeline {
// These two arms share source protection, interpolation and the guarded N+4 solver.
enum class BeamTreatment { ordinary, control, weighting };
inline BeamTreatment beam_treatment(const char *value) {
    if (!value) return BeamTreatment::ordinary;
    const std::string_view key(value);
    if (key=="control") return BeamTreatment::control;
    if (key=="weighting") return BeamTreatment::weighting;
    throw std::invalid_argument("Expected BEAM interpolation trial control or weighting");
}

struct BeamNoiseCounts {
    std::size_t active=0, unknown=0, samples=0, protected_samples=0, origin_only=0;
    std::size_t positive=0, limited=0, unavailable=0, after_reset=0;
    std::size_t weighted_samples=0, weighted_crossings=0;
};

// One scan owns its evidence. A column refers only to its original detector.
// The largest temporary planes cover one network. No cross-network donors.
struct BeamNoiseTrial {
    BeamTreatment treatment=BeamTreatment::ordinary;
    std::map<int,BeamNoiseCounts> networks;
    std::vector<int> nw;
    std::vector<std::optional<double>> reference;

    template<class Proc,class Chunk,class Apt>
    void learn(const Proc &proc,const Chunk &chunk,const Apt &apt,bool measurement) {
        const auto &support=chunk.beam_native_support;
        const auto &x=chunk.scans.data;
        if(!support || support->detector_count()!=x.cols() ||
           chunk.flags.data.rows()!=x.rows() || chunk.flags.data.cols()!=x.cols() ||
           !nw.empty()) throw std::logic_error("BEAM noise trial scan mismatch");
        std::map<int,std::vector<Eigen::Index>> groups;
        const auto origin=SourceDisks::tangent_radians(proc.mask_radius_arcsec*std::acos(-1.)/648000.,
                                                       SourceCenter{0.,0.});
        const bool learn_noise=measurement && treatment==BeamTreatment::weighting;
        if(learn_noise) reference.resize(x.cols());
        for(Eigen::Index d=0;d<x.cols();++d) {
            const int id=support->detector_network(apt,d,chunk.flags.data.col(d));
            nw.push_back(id);
            groups[id].push_back(d);
        }
        for(const auto &[id,cols]:groups) {
            auto &counts=networks[id];
            const auto &native=support->network_samples(id);
            PtcMatrix data;
            PtcMask use,off;
            if(learn_noise) {
                data=PtcMatrix::Zero(x.rows(),cols.size());
                use=PtcMask::Zero(x.rows(),cols.size());
                off=PtcMask::Zero(x.rows(),cols.size());
            }
            for(std::size_t j=0;j<cols.size();++j) {
                const auto d=cols[j];
                if(apt.at("flag")(d)!=0 || chunk.flags.data.col(d).all())continue;
                auto disks=proc.known_detector_disks(chunk,apt,d,proc.source_mask_radius_arcsec);
                double lat=0.,lon=0.;
                const bool implicit=!proc.resolve_mask_center_rad(chunk,apt,"detector",d,lat,lon);
                ++counts.active;
                if(!disks.active())++counts.unknown;
                for(Eigen::Index t=0;t<x.rows();++t) {
                    if(chunk.flags.data(t,d))continue;
                    const auto &s=native.at(t);
                    if(s.association!=independent_beam::BeamAssociation::pointed ||
                       !std::isfinite(x(t,d)))throw std::logic_error("Invalid live BEAM noise sample");
                    const bool free=disks.source_free(s.az_rad,s.el_rad);
                    ++counts.samples;
                    if(!free)++counts.protected_samples;
                    if(implicit && free && !origin.source_free(s.az_rad,s.el_rad))++counts.origin_only;
                    if(learn_noise) {
                        use(t,j)=1;
                        off(t,j)=free;
                        data(t,j)=x(t,d);
                    }
                }
            }
            if(learn_noise) {
                const auto facts=ptc_reference_noise(data,use,off);
                for(std::size_t j=0;j<cols.size();++j)
                    reference[cols[j]]=facts[j].reference_variance;
            }
        }
    }

    // Keep the exact legacy coefficient if it is below the cap. No fallback
    // turns a missing measurement into a positive one. Existing resets follow.
    void limit(Eigen::VectorXd &weights) {
        if(weights.size()!=static_cast<Eigen::Index>(nw.size()))
            throw std::logic_error("BEAM weight axis mismatch");
        for(Eigen::Index d=0;d<weights.size();++d) {
            auto &w=weights(d);
            if(!(w>0.) || !std::isfinite(w))continue;
            auto &counts=networks.at(nw[d]);
            ++counts.positive;
            if(treatment!=BeamTreatment::weighting)continue;
            const auto &v=reference.at(d);
            if(!v) { ++counts.unavailable; continue; }
            if(w>1. / *v) {
                ++counts.limited;
                w=ptc_map_coefficient(*v,1. / w);
            }
        }
    }

    template<class Proc,class Chunk,class Apt>
    void measure(const Proc &proc,const Chunk &chunk,const Apt &apt) {
        for(Eigen::Index d=0;d<chunk.weights.data.size();++d) {
            if(!(chunk.weights.data(d)>0.) || !std::isfinite(chunk.weights.data(d)) ||
               apt.at("flag")(d)!=0 || chunk.flags.data.col(d).all()) continue;
            auto &counts=networks.at(nw.at(d));
            ++counts.after_reset;
            const auto disks=proc.known_detector_disks(chunk,apt,d,proc.source_mask_radius_arcsec);
            const auto &samples=chunk.beam_native_support->network_samples(nw[d]);
            for(Eigen::Index t=0;t<chunk.flags.data.rows();++t)if(!chunk.flags.data(t,d)) {
                ++counts.weighted_samples;
                const auto &s=samples.at(t);
                if(!disks.source_free(s.az_rad,s.el_rad))++counts.weighted_crossings;
            }
        }
    }
};
} // namespace citlali::pipeline
