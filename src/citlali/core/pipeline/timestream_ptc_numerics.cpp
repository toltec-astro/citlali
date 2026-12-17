#include <citlali/core/pipeline/timestream_ptc_numerics.h>
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Spectra/SymEigsSolver.h>
#include <Eigen/QR>
#include <chrono>
#include <cmath>
#include <map>
#include <stdexcept>

namespace citlali::pipeline {
namespace {
using Clock=std::chrono::steady_clock;
double seconds(Clock::time_point start){return std::chrono::duration<double>(Clock::now()-start).count();}
std::vector<PtcPattern> patterns(const PtcMask &m,bool transpose) {
    std::map<std::vector<Eigen::Index>,std::vector<Eigen::Index>> grouped;
    for(Eigen::Index i=0;i<(transpose?m.cols():m.rows());++i) {
        std::vector<Eigen::Index> entries;
        for(Eigen::Index j=0;j<(transpose?m.rows():m.cols());++j)
            if(transpose?m(j,i):m(i,j))entries.push_back(j);
        grouped[entries].push_back(i);
    }
    std::vector<PtcPattern> result;
    for(auto &[entries,occurrences]:grouped)result.push_back({entries,std::move(occurrences)});
    return result;
}
struct Inverse { Eigen::MatrixXd value; int rank=0; bool finite=false; };
Inverse inverse(const Eigen::MatrixXd &g,double tolerance) {
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(g);
    Inverse out;
    if(solver.info()!=Eigen::Success || !solver.eigenvalues().allFinite())return out;
    const auto &e=solver.eigenvalues();const double cut=std::max(0.,e.maxCoeff())*tolerance;
    Eigen::VectorXd reciprocals=e;
    for(Eigen::Index i=0;i<e.size();++i){const bool use=e[i]>cut;out.rank+=use;reciprocals[i]=use?1./e[i]:0.;}
    out.value=solver.eigenvectors()*reciprocals.asDiagonal()*solver.eigenvectors().transpose();
    out.finite=out.value.allFinite();return out;
}
Eigen::MatrixXd coefficients(const PtcPrepared &p,const Eigen::MatrixXd &b,PtcFit &fit) {
    Eigen::MatrixXd a=Eigen::MatrixXd::Zero(p.centered.rows(),b.cols());
    for(const auto &pattern:p.time_patterns) {
        if(pattern.entries.empty())continue;
        Eigen::MatrixXd selected(pattern.entries.size(),b.cols());
        for(std::size_t j=0;j<pattern.entries.size();++j)selected.row(j)=b.row(pattern.entries[j]);
        const auto inv=inverse(selected.transpose()*selected,fit.request.relative_rank_tolerance);
        if(!inv.finite)throw std::runtime_error("coefficient-normal-matrix-failure");
        ++fit.coefficient_factorizations;fit.coefficient_factor_reuses+=pattern.occurrences.size()-1;
        const Eigen::MatrixXd projector=inv.value*selected.transpose();
        Eigen::VectorXd z(pattern.entries.size());
        for(auto t:pattern.occurrences) {
            for(std::size_t j=0;j<pattern.entries.size();++j)z[j]=p.centered(t,pattern.entries[j]);
            a.row(t)=(projector*z).transpose();
        }
    }
    return a;
}
double objective(const PtcPrepared &p,const Eigen::MatrixXd &b,const Eigen::MatrixXd &a) {
    double sum=0;
    for(Eigen::Index t=0;t<p.centered.rows();++t)for(Eigen::Index d=0;d<p.centered.cols();++d)
        if(p.eligible(t,d)){const double r=p.centered(t,d)-a.row(t).dot(b.row(d));sum+=r*r;}
    return sum;
}
// The detector-map projection needs only the largest algebraic modes.
// Pairwise normalization can give a negative eigenvalue of large magnitude.
// A successful iteration alone cannot rule out a missed leading direction.
bool try_partial(const PtcSolverRequest &r,Eigen::Index size) {
    return r.eigensolve!=PtcEigensolve::full &&
           r.projection==PtcProjection::masked_orthogonal && r.rank==3 && size>=64;
}

bool leading_three(const Eigen::MatrixXd &covariance,PtcFit &out) {
    Eigen::MatrixXd a=covariance.selfadjointView<Eigen::Lower>();
    const double scale=a.cwiseAbs().maxCoeff();
    if(!(scale>0.))return false;
    a/=scale;
    if(!a.allFinite())return false;
    const bool guarded=out.request.eigensolve==PtcEigensolve::leading_plus_four;
    const int wanted=guarded ? 7 : 3;
    Eigen::VectorXd values;
    Eigen::MatrixXd basis;
    try {
        Spectra::DenseSymMatProd<double> op(a);
        Spectra::SymEigsSolver<Spectra::DenseSymMatProd<double>> solver(op,wanted,24);
        solver.init(); // Spectra uses a fixed seed local to this solve.
        constexpr auto order=Spectra::SortRule::LargestAlge;
        if(solver.compute(order,8,1.e-13,order)!=wanted ||
           solver.info()!=Spectra::CompInfo::Successful)return false;
        const auto spectrum=solver.eigenvalues();
        if(spectrum.size()!=wanted || !spectrum.allFinite())return false;
        if(guarded && spectrum[3]>=.99*spectrum[2])return false;
        values=spectrum.head(3);
        basis=solver.eigenvectors(3);
    } catch(const std::runtime_error &) {
        // A numerical breakdown in the optional solve leaves the input intact.
        return false;
    }
    if(values.size()!=3 || basis.rows()!=a.rows() || basis.cols()!=3 ||
       !values.allFinite() || !basis.allFinite() ||
       values[0]<values[1] || values[1]<values[2] || values[2]<=1.e-8*a.norm())
        return false;
    const Eigen::MatrixXd weighted=basis*values.asDiagonal();
    if(!((basis.transpose()*basis-Eigen::Matrix3d::Identity()).norm()<=1.e-12 &&
         (a*basis-weighted).norm()<=1.e-12*values[2]))return false;

    // On the orthogonal complement, R = A - V diag(lambda) V^T has
    // exactly the same quadratic form as A. Bound its maximum there
    // below 99% of mode three. A tie or an overlooked stronger mode
    // goes back to the original dense solve. The Frobenius bound often
    // suffices. Otherwise test positive definiteness of limit I - R.
    const double limit=.99*values[2];
    a.noalias()-=weighted*basis.transpose();
    if(!(a.norm()<limit)) {
        a=-a;
        a.diagonal().array()+=limit;
        Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>> check(a);
        if(check.info()!=Eigen::Success || !a.diagonal().allFinite())return false;
    }
    values*=scale;
    if(!values.allFinite() || values[2]<=0.)return false;
    out.selected_eigenvalues=std::move(values);
    out.basis=std::move(basis);
    out.initialization=guarded ? "pairwise-covariance-leading-seven-v1" :
                                 "pairwise-covariance-leading-three-v1";
    return true;
}

void initialize(const PtcPrepared &p,PtcFit &out) {
    const auto started=Clock::now();
    const Eigen::MatrixXd mask=p.eligible.cast<double>().matrix();
    const Eigen::MatrixXd counts=mask.transpose()*mask;
    const Eigen::MatrixXd numerator=p.centered.transpose()*p.centered;
    Eigen::MatrixXd covariance(numerator.rows(),numerator.cols());
    for(Eigen::Index d=0;d<covariance.rows();++d)for(Eigen::Index e=0;e<covariance.cols();++e) {
        if(counts(d,e)<=1) {
            if(out.request.projection!=PtcProjection::masked_orthogonal || d==e)
                throw std::runtime_error("insufficient-pairwise-initialization-overlap");
            covariance(d,e)=0.;
            continue;
        }
        covariance(d,e)=numerator(d,e)/(counts(d,e)-1.);
    }
    out.covariance_seconds=seconds(started);const auto eig_at=Clock::now();
    if(!covariance.allFinite())throw std::runtime_error("covariance-nonfinite");
    if(try_partial(out.request,covariance.rows()) && leading_three(covariance,out)) {
        out.decomposition_seconds=seconds(eig_at);
        return;
    }
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(covariance);
    if(eig.info()!=Eigen::Success || !eig.eigenvalues().allFinite())throw std::runtime_error("covariance-decomposition-failed");
    const auto &values=eig.eigenvalues();
    const bool strict=out.request.projection==PtcProjection::observed_least_squares;
    if(strict && values[values.size()-out.request.rank]<=std::max(0.,values.maxCoeff())*out.request.relative_rank_tolerance)
        throw std::runtime_error("requested-basis-rank-unavailable");
    if(strict && out.request.rank<values.size() &&
       values[values.size()-out.request.rank]-values[values.size()-out.request.rank-1]
            <=std::max(0.,values.maxCoeff())*out.request.relative_rank_tolerance)
        throw std::runtime_error("unresolved-eigenspace-cutoff-degeneracy");
    // Pairwise covariance need not be PSD. Negative trailing eigenvalues are
    // retained as a known limitation; every selected mode must be positive.
    out.selected_eigenvalues=values.tail(out.request.rank).reverse();
    out.basis=eig.eigenvectors().rightCols(out.request.rank).rowwise().reverse();
    out.decomposition_seconds=seconds(eig_at);
}
void initialize_masked_count(const PtcPrepared &p,PtcFit &out) {
    const auto started=Clock::now();
    const Eigen::MatrixXd mask=p.eligible.cast<double>().matrix();
    const Eigen::MatrixXd counts=mask.transpose()*mask;
    // Never multiply excluded NaN/Inf placeholders by zero.
    Eigen::MatrixXd safe=Eigen::MatrixXd::Zero(p.centered.rows(),p.centered.cols());
    for(Eigen::Index t=0;t<safe.rows();++t)for(Eigen::Index d=0;d<safe.cols();++d)
        if(p.eligible(t,d))safe(t,d)=p.centered(t,d);
    if(!safe.allFinite())throw std::runtime_error("masked-covariance-nonfinite-eligible-value");
    const Eigen::MatrixXd numerator=safe.transpose()*safe;
    std::map<std::size_t,std::size_t> histogram;
    for(Eigen::Index i=0;i<counts.size();++i)++histogram[std::size_t(counts.data()[i])];
    for(auto [count,frequency]:histogram){out.overlap_counts.push_back(count);out.overlap_frequencies.push_back(frequency);}
    if(counts.minCoeff()<std::max(out.request.rank+1,2))throw std::runtime_error("masked-covariance-unsupported-pair-overlap");
    const Eigen::MatrixXd covariance=numerator.array()/counts.array();
    out.covariance_seconds=seconds(started);const auto eig_at=Clock::now();
    if(!covariance.allFinite())throw std::runtime_error("masked-covariance-nonfinite");
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(covariance);
    if(eig.info()!=Eigen::Success || !eig.eigenvalues().allFinite())throw std::runtime_error("masked-covariance-eigensolver-failed");
    const auto &values=eig.eigenvalues();out.signed_spectrum.assign(values.data(),values.data()+values.size());
    const double positive=values.cwiseMax(0.).sum(),negative=-values.cwiseMin(0.).sum();
    out.negative_to_positive_power=positive>0?negative/positive:std::numeric_limits<double>::quiet_NaN();
    out.most_negative_to_largest_positive=values.maxCoeff()>0?std::max(0.,-values.minCoeff())/values.maxCoeff():std::numeric_limits<double>::quiet_NaN();
    if(positive<=0 || (values.array()>0).count()<out.request.rank)throw std::runtime_error("masked-covariance-too-few-positive-eigenvalues");
    out.eigen_relative_residual=(covariance*eig.eigenvectors()-eig.eigenvectors()*values.asDiagonal()).norm()/std::max(covariance.norm(),1e-300);
    out.eigen_residual_tolerance=100*std::numeric_limits<double>::epsilon()*covariance.rows();
    if(!std::isfinite(out.eigen_relative_residual) || out.eigen_relative_residual>out.eigen_residual_tolerance)
        throw std::runtime_error("masked-covariance-eigen-residual-failed");
    out.basis=eig.eigenvectors().rightCols(out.request.rank).rowwise().reverse();
    out.decomposition_seconds=seconds(eig_at);out.initialization="masked-pair-overlap-count-eigenspace-v1";
}
PtcApplied apply(const PtcPrepared &p,const PtcFit &fit,const PtcMatrix &values) {
    const auto start=Clock::now();PtcApplied out;
    out.values=PtcMatrix::Zero(values.rows(),values.cols());out.causes=PtcMask::Ones(values.rows(),values.cols());
    for(const auto &pattern:p.time_patterns) {
        if(pattern.entries.empty())continue;
        const bool fit_valid=fit.converged && fit.basis.rows()==values.cols() && fit.basis.cols()==fit.request.rank;
        const bool orthogonal=fit.request.projection==PtcProjection::masked_orthogonal;
        Eigen::MatrixXd selected;Inverse inv;
        if(fit_valid) {
            selected.resize(pattern.entries.size(),fit.request.rank);
            for(std::size_t j=0;j<pattern.entries.size();++j)selected.row(j)=fit.basis.row(pattern.entries[j]);
            if(!orthogonal) {
                inv=inverse(selected.transpose()*selected,fit.request.relative_rank_tolerance);
                ++out.factorizations;out.factor_reuses+=pattern.occurrences.size()-1;
            }
        }
        const bool rank_ok=fit_valid && (orthogonal || (inv.finite && inv.rank==fit.request.rank));
        Eigen::MatrixXd projector;
        if(rank_ok) {
            if(orthogonal)projector=selected.transpose();
            else projector=inv.value*selected.transpose();
        }
        Eigen::VectorXd z(pattern.entries.size());
        for(auto t:pattern.occurrences) {
            std::uint8_t cause=!fit_valid?2:!rank_ok?4:0;
            for(std::size_t j=0;j<pattern.entries.size();++j)z[j]=values(t,pattern.entries[j]);
            if(!z.allFinite())cause|=8;
            Eigen::VectorXd cleaned;
            if(!cause){cleaned=z-selected*(projector*z);if(!cleaned.allFinite())cause=8;}
            if(cause)++out.failed_times;
            for(std::size_t j=0;j<pattern.entries.size();++j) {
                const auto d=pattern.entries[j];out.causes(t,d)=cause;
                if(!cause){out.values(t,d)=cleaned[j];++out.retained;}
            }
        }
    }
    out.seconds=seconds(start);return out;
}
}
PtcPrepared PtcPrepared::prepare(const PtcMatrix &values,const PtcMask &mask,Centering centering) {
    const auto start=Clock::now();
    if(values.rows()<1 || mask.rows()!=values.rows() || mask.cols()!=values.cols() || (mask>1).any())
        throw std::invalid_argument("PTC requires rectangular CAL values and explicit binary eligibility");
    PtcPrepared p;p.eligible=mask;p.centered=PtcMatrix::Zero(values.rows(),values.cols());p.mean=Eigen::VectorXd::Zero(values.cols());
    for(Eigen::Index d=0;d<values.cols();++d) {
        if(centering==Centering::learn)
            p.mean[d]=ptc_column_mean(values,d,[&](Eigen::Index t){return mask(t,d);});
        for(Eigen::Index t=0;t<values.rows();++t)if(mask(t,d)) {
            if(!std::isfinite(values(t,d)))throw std::invalid_argument("PTC admitted CAL value is nonfinite");
            p.centered(t,d)=values(t,d)-p.mean[d];
            ++p.eligible_count;
        }
    }
    for(Eigen::Index t=0;t<values.rows();++t)if(values.cols()>0 && mask.row(t).all())++p.complete_times;
    p.time_patterns=patterns(mask,false);p.detector_patterns=patterns(mask,true);p.preparation_seconds=seconds(start);return p;
}
PtcWarmStart PtcWarmStart::from_converged(const PtcFit &fit,const PtcMask &eligible,std::string scope) {
    if(!fit.converged || fit.request.method!=PtcMethod::observed_als || scope.empty())
        throw std::invalid_argument("PTC warm initializer requires converged same-method provenance");
    return {fit.basis,eligible,fit.request,std::move(scope)};
}
PtcFit ptc_learn(const PtcPrepared &p,PtcSolverRequest request,const PtcWarmStart *warm,const std::string &scope) {
    if((request.method!=PtcMethod::observed_als && request.method!=PtcMethod::pairwise_covariance && request.method!=PtcMethod::masked_covariance_count) || request.rank<=0 || request.iteration_limit<1 || !std::isfinite(request.relative_objective_tolerance) ||
       request.relative_objective_tolerance<=0 || request.relative_objective_tolerance>=1 ||
       !std::isfinite(request.relative_rank_tolerance) || request.relative_rank_tolerance<=0 || request.relative_rank_tolerance>=1)
        throw std::invalid_argument("PTC numerical request is invalid");
    if(request.projection!=PtcProjection::observed_least_squares &&
       (request.projection!=PtcProjection::masked_orthogonal ||
        request.method!=PtcMethod::pairwise_covariance))
        throw std::invalid_argument("PTC incompatible projection and fit method");
    const auto started=Clock::now();PtcFit out;out.request=request;
    try {
        if(p.centered.cols()<2)throw std::runtime_error("fewer-than-two-admitted-detectors");
        if(request.rank>p.centered.cols() || (request.projection!=PtcProjection::masked_orthogonal && request.rank>=p.centered.rows()))throw std::runtime_error("requested-rank-exceeds-shape");
        auto at=Clock::now();
        if(warm) {
            if(request.method!=PtcMethod::observed_als || warm->request.method!=request.method ||
               scope.empty() || warm->scope!=scope || warm->request.rank!=request.rank ||
               warm->request.iteration_limit!=request.iteration_limit ||
               warm->request.relative_objective_tolerance!=request.relative_objective_tolerance ||
               warm->request.relative_rank_tolerance!=request.relative_rank_tolerance ||
               warm->eligible.rows()!=p.eligible.rows() || warm->eligible.cols()!=p.eligible.cols() ||
               (warm->eligible!=p.eligible).any() || warm->basis.rows()!=p.centered.cols() ||
               warm->basis.cols()!=request.rank || !warm->basis.allFinite() ||
               (warm->basis.transpose()*warm->basis-Eigen::MatrixXd::Identity(request.rank,request.rank)).norm()>1e-8)
                throw std::runtime_error("incompatible-warm-initializer-no-cold-retry");
            out.basis=warm->basis;out.initialization="previous-converged-same-trajectory-basis;full-current-resolve";
        } else if(request.method==PtcMethod::masked_covariance_count)initialize_masked_count(p,out);
        else initialize(p,out);
        out.initialization_seconds=seconds(at);
        if(request.projection==PtcProjection::masked_orthogonal) {
            out.converged=true;
            out.stopping_reason="noniterative-complete";
            out.fit_seconds=seconds(started);
            return out;
        }
        at=Clock::now();auto a=coefficients(p,out.basis,out);out.coefficient_seconds+=seconds(at);
        at=Clock::now();out.objective.push_back(objective(p,out.basis,a));out.check_seconds+=seconds(at);
        if(request.method==PtcMethod::pairwise_covariance || request.method==PtcMethod::masked_covariance_count){out.converged=true;out.stopping_reason="noniterative-complete";}
        int small=0;
        for(int iteration=0;request.method==PtcMethod::observed_als && iteration<request.iteration_limit;++iteration) {
            at=Clock::now();Eigen::MatrixXd next=Eigen::MatrixXd::Zero(out.basis.rows(),out.basis.cols());
            for(const auto &pattern:p.detector_patterns) {
                Eigen::MatrixXd selected(pattern.entries.size(),request.rank);
                for(std::size_t j=0;j<pattern.entries.size();++j)selected.row(j)=a.row(pattern.entries[j]);
                const auto inv=inverse(selected.transpose()*selected,request.relative_rank_tolerance);
                // An unidentified detector loading must not be silently dropped.
                if(!inv.finite || inv.rank!=request.rank)throw std::runtime_error("basis-update-deficient-support");
                const Eigen::MatrixXd projector=inv.value*selected.transpose();Eigen::VectorXd z(pattern.entries.size());
                for(auto d:pattern.occurrences) {
                    for(std::size_t j=0;j<pattern.entries.size();++j)z[j]=p.centered(pattern.entries[j],d);
                    next.row(d)=(projector*z).transpose();
                }
            }
            if(!next.allFinite() || inverse(next.transpose()*next,request.relative_rank_tolerance).rank!=request.rank)
                throw std::runtime_error("basis-update-lost-requested-rank");
            Eigen::HouseholderQR<Eigen::MatrixXd> qr(next);
            out.basis=qr.householderQ()*Eigen::MatrixXd::Identity(next.rows(),request.rank);
            out.basis_seconds+=seconds(at);
            // New basis: no old basis-dependent factorization is reused.
            at=Clock::now();a=coefficients(p,out.basis,out);out.coefficient_seconds+=seconds(at);
            at=Clock::now();const double loss=objective(p,out.basis,a),previous=out.objective.back();
            out.objective.push_back(loss);++out.iterations;out.check_seconds+=seconds(at);
            if(!std::isfinite(loss) || loss>previous+1e-10*std::max(1.,previous))throw std::runtime_error("objective-nonfinite-or-increased");
            const double decrease=(previous-loss)/std::max(previous,1e-300);
            if(decrease<=request.relative_objective_tolerance || loss<=1e-24*p.centered.squaredNorm())++small;else small=0;
            if(small>=2){out.converged=true;out.stopping_reason="two-small-relative-objective-decreases";break;}
        }
        if(!out.converged)out.stopping_reason="iteration-limit-not-converged";
    } catch(const std::runtime_error &e){out.converged=false;out.stopping_reason=e.what();}
    out.fit_seconds=seconds(started);return out;
}
PtcApplied ptc_apply(const PtcPrepared &p,const PtcFit &fit){return apply(p,fit,p.centered);}
PtcApplied ptc_clean(const PtcMatrix &values,const PtcMask &eligible,PtcSolverRequest request,
    const std::string &scope,PtcPrepared &prepared,PtcFit &fit,PtcPrepared::Centering centering) {
    prepared=PtcPrepared::prepare(values,eligible,centering);
    fit=ptc_learn(prepared,request,nullptr,scope);
    return ptc_apply(prepared,fit);
}
PtcApplied ptc_response(const PtcPrepared &p,const PtcFit &fit,const PtcMatrix &response) {
    if(response.rows()!=p.centered.rows() || response.cols()!=p.centered.cols())throw std::invalid_argument("PTC response differs from CAL grid");
    return apply(p,fit,response);
}
PtcDetectorGroup ptc_detector_group(const Eigen::MatrixXd &signal,
    const Eigen::Matrix<bool,Eigen::Dynamic,Eigen::Dynamic> &excluded,
    const Eigen::VectorXd &detector_flags,Eigen::Index cut,Eigen::MatrixXd response,PtcEigensolve solver) {
    const auto started=Clock::now();
    const auto rows=signal.rows(),cols=signal.cols();
    if(rows<=0 || cols<=0 || excluded.rows()!=rows || excluded.cols()!=cols ||
       detector_flags.size()!=cols || cut<0 ||
       (response.size() && (response.rows()!=rows || response.cols()!=cols)))
        throw std::invalid_argument("PTC invalid detector group axes or cut");
    PtcDetectorGroup out{signal,std::move(response),Eigen::MatrixXd(cols,0),{}};
    std::vector<Eigen::Index> active;
    for(Eigen::Index d=0;d<cols;++d)
        if(detector_flags[d]==0 && rows-excluded.col(d).count()>1)active.push_back(d);
    const Eigen::Index n=static_cast<Eigen::Index>(active.size());
    out.stats.supplied=cols;
    out.stats.active=n;
    if(n<2 || !cut)return out;
    PtcMatrix values(rows,n),kernel;
    if(out.response.size())kernel.resize(rows,n);
    PtcMask use(rows,n);
    for(Eigen::Index j=0;j<n;++j) {
        const auto d=active[j];
        values.col(j)=signal.col(d);
        use.col(j)=(!excluded.col(d).array()).cast<std::uint8_t>();
        if(kernel.size())kernel.col(j)=out.response.col(d);
    }
    PtcSolverRequest request;
    request.method=PtcMethod::pairwise_covariance;
    request.projection=PtcProjection::masked_orthogonal;
    request.eigensolve=solver;
    request.rank=static_cast<int>(std::min(cut,n-1));
    PtcPrepared prepared;
    PtcFit fit;
    const auto cleaned=ptc_clean(values,use,request,"",prepared,fit,
                                 PtcPrepared::Centering::already_centered);
    if(!fit.converged)throw std::runtime_error("PTC detector group: "+fit.stopping_reason);
    const auto response_fit=kernel.size() ? ptc_response(prepared,fit,kernel) : PtcApplied{};
    out.basis=Eigen::MatrixXd::Zero(cols,request.rank);
    out.eigenvalues=fit.selected_eigenvalues;
    for(Eigen::Index j=0;j<n;++j) {
        const auto d=active[j];
        out.basis.row(d)=fit.basis.row(j);
        for(Eigen::Index t=0;t<rows;++t)if(use(t,j)) {
            if(cleaned.causes(t,j) || (kernel.size() && response_fit.causes(t,j)))
                throw std::runtime_error("PTC detector projection failed on admitted samples");
            out.signal(t,d)=cleaned.values(t,j);
            if(kernel.size())out.response(t,d)=response_fit.values(t,j);
        }
    }
    out.stats.eligible=prepared.eligible_count;
    out.stats.solve_s=fit.decomposition_seconds;
    out.stats.group_s=seconds(started);
    out.stats.route=!try_partial(request,n) ? "dense" :
        fit.initialization=="pairwise-covariance-eigenspace-v1" ? "fallback" :
        solver==PtcEigensolve::leading_plus_four ? "seven" : "three";
    return out;
}
} // namespace citlali::pipeline
