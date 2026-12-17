#pragma once
#include <cmath>
#include <optional>
#include <initializer_list>
#include <stdexcept>

namespace citlali::pipeline {
// Same source-relative AltAz tangent frame for samples and centers.
// A training exclusion never changes a sample's data validity.
struct SourceCenter { double az, el; };
class SourceDisks {
public:
    enum class Edge { protected_pixel, free_pixel };

    static SourceDisks tangent_arcseconds(double radius_arcsec,Edge edge=Edge::protected_pixel) {
        return SourceDisks(radius_arcsec, 1., SourceCenter{0.,0.}, {}, edge);
    }
    static SourceDisks tangent_degrees(double radius_arcsec,Edge edge=Edge::protected_pixel) {
        return SourceDisks(radius_arcsec, 3600., SourceCenter{0.,0.}, {}, edge);
    }
    static SourceDisks tangent_radians(double radius_rad,
            std::optional<SourceCenter> current, std::optional<SourceCenter> registered={},
            Edge edge=Edge::free_pixel) {
        return SourceDisks(radius_rad, 1., current, registered, edge);
    }
    bool active() const { return radius_>0 && (current_ || registered_); }
    bool source_free(double az,double el) const {
        if(!std::isfinite(az) || !std::isfinite(el))return false;
        auto outside=[&](const std::optional<SourceCenter> &c) {
            if(!c)return true;
            const double r=std::hypot(az-c->az,el-c->el)*scale_;
            return edge_==Edge::free_pixel ? r>=radius_ : r>radius_;
        };
        return outside(current_) && outside(registered_);
    }
private:
    SourceDisks(double radius,double scale,std::optional<SourceCenter> current,
                std::optional<SourceCenter> registered,Edge edge)
      :radius_(radius),scale_(scale),current_(current),registered_(registered),edge_(edge) {
        if(!std::isfinite(radius) || radius<0)throw std::invalid_argument("Invalid source radius");
        for(auto c:{current,registered})if(c && (!std::isfinite(c->az)||!std::isfinite(c->el)))
            throw std::invalid_argument("Nonfinite source center");
    }
    double radius_,scale_;
    std::optional<SourceCenter> current_,registered_;
    Edge edge_;
};
} // namespace citlali::pipeline
