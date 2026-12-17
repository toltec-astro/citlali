#pragma once
#include <Eigen/Core>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <optional>
#include <memory>

namespace independent_beam { class BeamScanSupport; }

namespace citlali::pipeline {
// Projectors supply a plane in the same units and slot x detector order as
// the current input. No coordinate lookup or selection occurs at rejoin.
// Row-major for compact CAL segments, column-major for native scan buffers.
template<class Plane>
class FruitTransfer {
    Plane operand_;
    void check(const Plane &values) const {
        if(values.rows()!=operand_.rows() || values.cols()!=operand_.cols())
            throw std::invalid_argument("FRUIT projection axis mismatch");
    }
public:
    explicit FruitTransfer(Plane operand):operand_(std::move(operand)) {}
    void project(Eigen::Index t,Eigen::Index d,double value) {
        if(t<0 || d<0 || t>=operand_.rows() || d>=operand_.cols() || !std::isfinite(value))
            throw std::logic_error("FRUIT unsupported projection");
        operand_(t,d)=value;
    }
    const Plane &operand() const { return operand_; }

    // Eligible combines data validity with projection support. Unsupported
    // payloads may contain sentinels and cannot be reintroduced on rejoin.
    template<class Eligible>
    void subtract(const Plane &input,Plane &residual,Eligible eligible) {
        check(input);
        check(residual);
        for(Eigen::Index k=0;k<input.size();++k) {
            if(!eligible(k)) {
                operand_.data()[k]=0;
                continue;
            }
            const double v=input.data()[k]-operand_.data()[k];
            if(!std::isfinite(v))throw std::invalid_argument("FRUIT nonfinite subtraction");
            residual.data()[k]=v;
        }
    }
    template<class Retained>
    void rejoin(Plane &cleaned,Retained retained) const {
        check(cleaned);
        for(Eigen::Index k=0;k<cleaned.size();++k)if(retained(k)) {
            const double v=cleaned.data()[k]+operand_.data()[k];
            if(!std::isfinite(v))throw std::overflow_error("FRUIT nonfinite rejoin");
            cleaned.data()[k]=v;
        }
    }
};

// Stack-owned, one measurement pass. Bind to the exact native scan, which
// owns network IDs, detector order, native row numbers, UTC and gap support.
// Project the diagnostic kernel independently, only on kernel-feedback passes.
class DetectorFruit {
    using Transfer=FruitTransfer<Eigen::MatrixXd>;
    std::optional<Transfer> signal_,kernel_;
    const Eigen::MatrixXd *scan_=nullptr;
    std::shared_ptr<const independent_beam::BeamScanSupport> support_;
    bool subtracted_=false,restored_=false;
public:
    DetectorFruit()=default;
    DetectorFruit(const DetectorFruit &)=delete;
    DetectorFruit &operator=(const DetectorFruit &)=delete;
    template<class Chunk>
    void begin(const Chunk &chunk,bool kernel) {
        if(scan_ || !chunk.beam_native_support)throw std::logic_error("FRUIT requires one native scan");
        scan_=&chunk.scans.data;
        support_=chunk.beam_native_support;
        const auto &x=chunk.scans.data;
        signal_.emplace(Eigen::MatrixXd::Zero(x.rows(),x.cols()));
        if(kernel)kernel_.emplace(Eigen::MatrixXd::Zero(x.rows(),x.cols()));
    }
    void project(Eigen::Index t,Eigen::Index d,double value,bool kernel) {
        auto &plane=kernel ? kernel_ : signal_;
        if(subtracted_ || !plane)throw std::logic_error("FRUIT projection outside active scan");
        plane->project(t,d,value);
    }
    template<class Chunk>
    void apply(Chunk &chunk,bool restore) {
        const auto &flags=chunk.flags.data;
        if(!signal_ || scan_!=&chunk.scans.data || support_!=chunk.beam_native_support ||
           restore!=subtracted_ || restored_ || flags.rows()!=signal_->operand().rows() ||
           flags.cols()!=signal_->operand().cols() || chunk.pointing.data.contains("lat") ||
           chunk.pointing.data.contains("lon"))
            throw std::logic_error("FRUIT stale, ambiguous or repeated native transfer");
        const auto retained=[&](Eigen::Index k){return !flags.data()[k];};
        auto transfer=[&](Transfer &op,Eigen::MatrixXd &data) {
            if(restore)op.rejoin(data,retained);
            else op.subtract(data,data,retained);
        };
        transfer(*signal_,chunk.scans.data);
        if(kernel_)transfer(*kernel_,chunk.kernel.data);
        subtracted_=true;
        restored_=restore;
    }
};
} // namespace citlali::pipeline
