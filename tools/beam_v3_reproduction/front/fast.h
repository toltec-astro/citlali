#pragma once
// Private derivative of kidscpp 1f04c1a1751e6f49f4203dc84f2a2e4e7e601d56.
// One instance per selected physical group, owned by one ordered native stream.
#include <kids/model/joint.h>
#include <kids/model/flags.h>
#include <memory>
#include <chrono>
#include <set>
#include <iomanip>
#include <fstream>

namespace kids::reduce::trial {
struct Turns { bool ready=false; double left=0, right=0, threshold=0; };
// A group with competing solutions or physical-limit failures stays on the
// full search for this observation. This warning history survives gap resets.
// Numerical anchor and previous_clean remain the checkpoint's responsibility.
struct AmbiguityGuard {
  static constexpr std::uint64_t warmup=4096;
  std::int64_t first=-1;
  std::uint16_t cause=0;
  void observe(std::uint64_t row,std::uint16_t flags) {
    if (first<0 && (flags & (ambiguous_solution | outside_domain))) {
      first=static_cast<std::int64_t>(row);
      cause=flags;
    }
  }
  bool allow(std::uint64_t row) const { return row>=warmup && first<0; }
};
inline void check_guard() {
  AmbiguityGuard clean;
  clean.observe(20,condition_high);
  if (clean.allow(4095) || !clean.allow(4096))
    throw std::runtime_error("Incorrect shortcut warmup");
  for (std::uint16_t bit : {ambiguous_solution,outside_domain}) {
    AmbiguityGuard g;
    g.observe(20,bit);
    g.observe(1100,0);
    if (g.allow(4100) || g.first!=20 || g.cause!=bit)
      throw std::runtime_error("Lost startup protection");
    AmbiguityGuard later;
    later.observe(8192,bit|condition_high);
    later.observe(9000,outside_domain);
    if (later.allow(9200) || later.first!=8192 || !clean.allow(9200))
      throw std::runtime_error("Lost or shared group protection");
  }
}
struct Counts {
  std::uint64_t shortcuts=0, local_bad=0, large_step=0, large_residual=0,
      mandatory=0, exhaustive=0, first_svd_hits=0, svds=0, trials=0,
      turns=0, iterations=0, reused_local=0, extended=0;
};
/// Stationary softening response y=y0+a/(1+4y²) on a declared stable branch.
inline std::pair<double,double> detuning(double y0, double a, std::string_view branch, Turns &cache, Counts &metrics) {
  const auto nan = std::numeric_limits<double>::quiet_NaN();
  if (!std::isfinite(y0) || !std::isfinite(a) || a < 0 || (branch == "unique" && a > .75))
    return {nan,nan};
  if (a == 0) return {y0,1.};
  const auto slope = [a](double y) { const auto q=1+4*y*y; return 1+8*a*y/(q*q); };
  auto low=y0, high=y0+a;
  if (a > 4/(3*std::sqrt(3.))) {
    // Same loss and drive for every probe of this resonator at this state.
    if (!cache.ready) {
      ++metrics.turns;
      const auto bisect=[&](double l,double h) {
      const auto sign=slope(l)>0;
      for (int i=0;i<100;++i) { const auto mid=(l+h)/2; if ((slope(mid)>0)==sign) l=mid; else h=mid; }
      return (l+h)/2;
    };
    const auto middle=-1/(2*std::sqrt(3.));
    const auto left=bisect(-a-1,middle),right=bisect(middle,0);
    const auto turn=branch=="increasing" ? left:right;
    const auto threshold=turn-a/(1+4*turn*turn);
    cache = {true,left,right,threshold};
    }
    const auto left=cache.left, right=cache.right, threshold=cache.threshold;
    const auto lower=branch=="increasing" ? y0<threshold:y0<=threshold;
    if (lower) high=std::min(high,left); else low=std::max(low,right);
  }
  double y=std::clamp(y0+a/(1+4*y0*y0),low,high);
  for (int i=0;i<60;++i) {
    const auto residual=y-y0-a/(1+4*y*y);
    if (std::abs(residual)<=2e-14*(1+std::abs(y0))) return {y,slope(y)};
    if (residual>0) high=y; else low=y;
    const auto trial=y-residual/slope(y);
    y=trial>=low && trial<=high ? trial:(low+high)/2;
  }
  return {nan,nan};
}
class FastSolver {
  using Svd=Eigen::JacobiSVD<Matrix>;
  struct Start {
    Eigen::VectorXd state, predicted;
    Svd svd;
    bool finite=false;
  };
  std::vector<std::unique_ptr<Start>> fixed;
  std::vector<JointSolveResult> candidates;
  JointSolveResult local;
  Svd work_svd;
  Eigen::VectorXd observed, state_work, prediction, residual, step, trial, test;
  Matrix derivatives;
  std::vector<Turns> turns;
public:
  Counts counts;
  explicit FastSolver(
      JointModel model, double rank_rtol = 1e-8,
      double condition_max = std::numeric_limits<double>::infinity(),
      bool continuation = true, double state_step_max = .25)
      : model_(std::move(model)), rank_rtol_(rank_rtol),
        condition_max_(condition_max), continuation_(continuation),
        state_step_max_(state_step_max) {
    if (!std::isfinite(state_step_max_) || state_step_max_ <= 0)
      throw Error(ErrorCode::model_params, "state_step_max must be positive finite");
    const auto m = model_.probes.size(), n = model_.fr.size();
    turns.resize(m ? n : 0);
    if (m == 1 && n == 1) continuation_ = false;
    if (!model_.b.size()) model_.b = Eigen::VectorXd::Zero(n);
    if (model_.b.size() != n || !model_.b.allFinite() || (model_.b.array() < 0).any() ||
        (model_.nonlinear_branch != "unique" && model_.nonlinear_branch != "increasing" &&
         model_.nonlinear_branch != "decreasing"))
      throw Error(ErrorCode::model_params, "invalid nonlinear drive or branch");
    if (!m || !n || model_.r.size() != n || model_.gain.size() != m ||
        model_.coupling.rows() != m || model_.coupling.cols() != n ||
        model_.iq_covariance.rows() != 2 * m ||
        model_.iq_covariance.cols() != 2 * m || !model_.probes.allFinite() ||
        !model_.fr.allFinite() || !model_.r.allFinite() ||
        !model_.gain.allFinite() || !model_.coupling.allFinite() ||
        !model_.iq_covariance.allFinite() ||
        (model_.probes.array() <= 0).any() || (model_.fr.array() <= 0).any() ||
        (model_.r.array() <= 0).any() || !std::isfinite(rank_rtol_) ||
        rank_rtol_ <= 0 || rank_rtol_ >= 1 || std::isnan(condition_max_) ||
        condition_max_ <= 1)
      throw Error(ErrorCode::model_params,
                  "invalid joint physical calibration");
    if (model_.nonlinear_branch == "unique" &&
        (model_.b.array() / (2 * model_.r.array().cube()) > .75).any())
      throw Error(ErrorCode::model_params, "nonunique reference response");
    if (!model_.iq_covariance.isApprox(model_.iq_covariance.transpose()))
      throw Error(ErrorCode::model_params,
                  "joint IQ covariance must be symmetric");
    Eigen::LLT<Matrix> factor(model_.iq_covariance);
    if (factor.info() != Eigen::Success)
      throw Error(ErrorCode::model_params,
                  "joint IQ covariance must be positive definite");
    whitening_ = factor.matrixL().solve(Matrix::Identity(2 * m, 2 * m));
    Eigen::VectorXd predicted;
    Matrix jac;
    response(Eigen::VectorXd::Zero(2 * n), predicted, jac);
    if (!predicted.allFinite() || !jac.allFinite())
      throw Error(ErrorCode::model_params, "nonfinite joint response");
    Eigen::JacobiSVD<Matrix> svd(whitening_ * jac,
                                 Eigen::ComputeThinU | Eigen::ComputeThinV);
    singular_values_ = svd.singularValues();
    rank_ =
        (singular_values_.array() > rank_rtol_ * singular_values_(0)).count();
    condition_ = rank_ == 2 * n
                     ? singular_values_(0) / singular_values_(2 * n - 1)
                     : std::numeric_limits<double>::infinity();
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    covariance_ = Matrix::Constant(2 * n, 2 * n, nan);
    noise_amplification_ = Eigen::VectorXd::Constant(2 * n, nan);
    if (rank_ != 2 * n) {
      flags_ = singular_response;
    } else {
      Matrix inverse =
          svd.matrixV() * singular_values_.cwiseInverse().asDiagonal();
      covariance_ = inverse * inverse.transpose();
      Matrix whitened = whitening_ * jac;
      for (Eigen::Index j = 0; j < n; ++j) {
        Eigen::JacobiSVD<Matrix> local(whitened.middleCols(2 * j, 2),
                                       Eigen::ComputeThinV);
        Matrix li = local.matrixV() *
                    local.singularValues().cwiseInverse().asDiagonal();
        Matrix known = li * li.transpose();
        for (Eigen::Index a = 0; a < 2; ++a)
          noise_amplification_(2 * j + a) =
              std::sqrt(covariance_(2 * j + a, 2 * j + a) / known(a, a));
      }
      if (condition_ > condition_max_)
        flags_ = condition_high;
    }
    prepare();
  }
  /// Reference-state SampleFlag bits; no shared calibration uncertainty
  /// included.
  auto flags() const { return flags_; }
  /// State covariance in the documented scaled coordinates; NaN if unresolved.
  const auto &covariance() const { return covariance_; }
  /// Noise standard deviation relative to all other detector states known.
  const auto &noise_amplification() const { return noise_amplification_; }
  auto rank() const { return rank_; }
  double condition() const { return condition_; }
  const auto &singular_values() const { return singular_values_; }

private:
  AmbiguityGuard guard_;
  void prepare() {
    const auto n=model_.fr.size();
    const Eigen::VectorXd zero=Eigen::VectorXd::Zero(2*n);
    std::vector<Eigen::VectorXd> starts{zero};
    for (double scale:{.5,2.}) {
      Eigen::VectorXd state=zero;
      for (Index j=0;j<n;++j) state(2*j)=scale-1;
      starts.push_back(state);
    }
    for (double shift:{-1.,1.}) {
      Eigen::VectorXd state=zero;
      for (Index j=0;j<n;++j) state(2*j+1)=shift;
      starts.push_back(state);
    }
    std::vector<Index> order(n); std::iota(order.begin(),order.end(),0);
    std::sort(order.begin(),order.end(),[&](Index a,Index b){return model_.fr(a)<model_.fr(b);});
    for (Index j=1;j<n;++j) {
      Eigen::VectorXd state=zero;
      const auto a=order[j-1],b=order[j];
      state(2*a+1)=(model_.fr(b)/model_.fr(a)-1)/(2*model_.r(a));
      state(2*b+1)=(model_.fr(a)/model_.fr(b)-1)/(2*model_.r(b));
      starts.push_back(state);
    }
    candidates.resize(starts.size());
    for (const auto &seed:starts) {
      auto entry=std::make_unique<Start>();
      entry->state=seed;
      Matrix jac;
      response(seed,entry->predicted,jac);
      entry->finite=entry->predicted.allFinite() && jac.allFinite();
      if (entry->finite) factor(entry->svd,jac);
      fixed.push_back(std::move(entry));
    }
  }
  void factor(Svd &svd,const Matrix &jac) {
    ++counts.svds;
    svd.compute(whitening_*jac,Eigen::ComputeThinU | Eigen::ComputeThinV);
    svd.setThreshold(rank_rtol_);
  }

public:
  const AmbiguityGuard &guard() const { return guard_; }
  JointSolveResult run(Samples i,Samples q,double normalization,
                       JointSolveCheckpoint &cp,const std::vector<bool> &reset,
                       bool shortcut,double limit) {
    const auto n=model_.fr.size(), m=model_.probes.size(), nt=i.rows();
    if (i.cols()!=m || q.cols()!=m || q.rows()!=nt || reset.size()!=static_cast<std::size_t>(nt)
        || !std::isfinite(normalization) || normalization<=0 || !(limit>=1e-6) || !std::isfinite(limit)
        || (cp.state.size() && (cp.state.size()!=2*n || !cp.state.allFinite())))
      throw Error(ErrorCode::shape,"unexpected trial sample or checkpoint");
    const Eigen::VectorXd zero=Eigen::VectorXd::Zero(2*n);
    Eigen::VectorXd anchor=cp.state.size() ? cp.state : zero;
    JointSolveResult out;
    out.fr.resize(nt,n); out.r.resize(nt,n);
    out.flags.resize(nt); out.residual_norm.resize(nt);
    out.rank.resize(nt); out.condition.resize(nt);
    auto emit=[&](Index s,const JointSolveResult &a) {
      out.fr.row(s)=a.fr.row(0); out.r.row(s)=a.r.row(0); out.flags(s)=a.flags(0);
      out.rank(s)=a.rank(0); out.condition(s)=a.condition(0); out.residual_norm(s)=a.residual_norm(0);
    };
    constexpr auto failure_mask=std::uint16_t(~std::uint16_t(condition_high));
    auto state_of=[&](const JointSolveResult &c,Index sample) {
      Eigen::VectorXd state(2*n);
      for (Index j=0;j<n;++j) {
        state(2*j)=c.r(sample,j)/model_.r(j)-1;
        state(2*j+1)=(c.fr(sample,j)/model_.fr(j)-1)/(2*model_.r(j));
      }
      return state;
    };

    observed.resize(2*m);
    for (Index sample=0;sample<nt;++sample,++cp.occurrence) {
      const bool gap=reset[sample];
      if (gap) anchor=zero;
      observed << i.row(sample).transpose(), q.row(sample).transpose();
      const bool finite=observed.allFinite();
      observed/=normalization;
      solve_one(anchor,nullptr,local);
      if (!finite) {
        emit(sample,local);
        cp.previous_clean=false;
        anchor=zero;
        continue;
      }
      const bool eligible=shortcut && guard_.allow(cp.occurrence) && continuation_ && !gap && cp.previous_clean && cp.occurrence%64!=0;
      cp.previous_clean=false;
      if (eligible) {
        const double score=std::pow(local.residual_norm(0),2);
        if (local.flags(0)!=0 || !std::isfinite(score)) ++counts.local_bad;
        else if (score>limit) ++counts.large_residual;
        else {
          const Eigen::VectorXd state=state_of(local,0);
          if (state.allFinite() && (state-anchor).cwiseAbs().maxCoeff()<=state_step_max_) {
            emit(sample,local);
            anchor=state;
            cp.previous_clean=true;
            ++counts.shortcuts;
            if (score>1e-6) ++counts.extended;
            continue;
          }
          ++counts.large_step;
        }
        ++counts.reused_local;
      } else ++counts.mandatory;
      ++counts.exhaustive;
      for (std::size_t k=0;k<fixed.size();++k)
        solve_one(fixed[k]->state,fixed[k].get(),candidates[k]);
      // Preserve the reference result when every start fails.
      emit(sample,candidates.front());
      auto row_of=[](std::size_t) { return Index{0}; };
      auto candidate=[&](std::size_t k)->const JointSolveResult & {
        return k==candidates.size() ? local:candidates[k];
      };
      auto admissible=[&](std::size_t k) {
        const auto &c=candidate(k); auto row=row_of(k);
        return !(c.flags(row)&failure_mask) && (!continuation_ ||
            (state_of(c,row)-anchor).cwiseAbs().maxCoeff()<=state_step_max_);
      };
      std::size_t chosen=candidates.size();
      double best=std::numeric_limits<double>::infinity();
      bool numerical=false;
      // Prefer the local solution within numerical residual tolerance.
      for (std::size_t offset=0;offset<=candidates.size();++offset) {
        const auto k=offset ? offset-1:candidates.size();
        const auto &c=candidate(k); auto row=row_of(k);
        numerical |= !(c.flags(row)&failure_mask);
        const double score=std::pow(c.residual_norm(row),2);
        if (admissible(k) && score<best-1e-6) {chosen=k;best=score;}
      }
      if (!std::isfinite(best)) {
        if (numerical) out.flags(sample)=outside_domain;
        guard_.observe(cp.occurrence,out.flags(sample));
        out.r.row(sample).setConstant(std::numeric_limits<double>::quiet_NaN());
        out.fr.row(sample).setConstant(std::numeric_limits<double>::quiet_NaN());
        continue;
      }
      const auto &accepted=candidate(chosen); const auto row=row_of(chosen);
      out.r.row(sample)=accepted.r.row(row); out.fr.row(sample)=accepted.fr.row(row);
      out.flags(sample)=accepted.flags(row); out.residual_norm(sample)=accepted.residual_norm(row);
      out.rank(sample)=accepted.rank(row); out.condition(sample)=accepted.condition(row);
      const auto state=state_of(accepted,row);
      Eigen::VectorXd predicted; Matrix jac; response(state,predicted,jac);
      for (std::size_t k=0;k<=candidates.size();++k) {
        const auto &c=candidate(k); const auto other=row_of(k);
        if (!admissible(k) || std::abs(std::pow(c.residual_norm(other),2)-best)>9.) continue;
        if ((whitening_*jac*(state_of(c,other)-state)).norm()>5.) {
          out.flags(sample)|=ambiguous_solution;
          out.r.row(sample).setConstant(std::numeric_limits<double>::quiet_NaN());
          out.fr.row(sample).setConstant(std::numeric_limits<double>::quiet_NaN());
          break;
        }
      }
      if (continuation_ && !(out.flags(sample)&failure_mask)) anchor=state;
      guard_.observe(cp.occurrence,out.flags(sample));
      cp.previous_clean=out.flags(sample)==0;
    }

    if (continuation_) cp.state=anchor;
    return out;
  }
private:
  bool continuation_;
  double state_step_max_;
  void solve_one(const Eigen::VectorXd &initial,const Start *cached,JointSolveResult &out) {
    const auto n=model_.fr.size();
    const double nan=std::numeric_limits<double>::quiet_NaN();
    constexpr Index s=0;
    out.fr.setConstant(1,n,nan); out.r.setConstant(1,n,nan);
    out.condition.setConstant(1,condition_); out.rank.setConstant(1,static_cast<int>(rank_));
    out.flags.resize(1); out.flags(s)=flags_; out.residual_norm.setConstant(1,nan);
    if (rank_!=2*n) {out.flags(s)=singular_response;return;}
    if (!observed.allFinite()) {out.flags(s)|=nonfinite_input;return;}
    auto &state=state_work;
    state=initial;
    bool converged=false;
    int iteration=0;
    for (;iteration<30;++iteration) {
      ++counts.iterations;
      const bool reuse=iteration==0 && cached;
      if (reuse) {
        if (!cached->finite) {out.flags(s)|=nonfinite_output;break;}
        ++counts.first_svd_hits;
      } else {
        response(state,prediction,derivatives);
        if (!prediction.allFinite() || !derivatives.allFinite()) {out.flags(s)|=nonfinite_output;break;}
        factor(work_svd,derivatives);
      }
      const auto &predicted=reuse ? cached->predicted : prediction;
      residual=whitening_*(observed-predicted);
      const Svd &svd=reuse ? cached->svd : work_svd;
      out.rank(s) = static_cast<int>(svd.rank());
      out.condition(s) = svd.rank() == 2 * n
          ? svd.singularValues()(0) / svd.singularValues()(2 * n - 1)
          : std::numeric_limits<double>::infinity();
      if (svd.rank() != 2 * n) {
        out.flags(s) |= singular_response;
        break;
      }
      const auto &values = svd.singularValues();
      if (values(0) / values(2 * n - 1) > condition_max_)
        out.flags(s) |= condition_high;
      step = svd.solve(residual);
      if (step.cwiseAbs().maxCoeff() < 1e-9) {
        converged = true;
        break;
      }
      bool accepted = false;
      for (double scale = 1.; scale >= 1. / 1024; scale *= .5) {
        auto &candidate=trial;
        candidate = state + scale * step;
        bool physical = true;
        for (Eigen::Index j = 0; j < n; ++j)
          physical &= candidate(2 * j) > -1 &&
                      1 + 2 * model_.r(j) * candidate(2 * j + 1) > 0;
        if (!physical)
          continue;
        ++counts.trials;
        evaluate<false>(candidate,test,nullptr);
        if ((whitening_ * (observed - test)).squaredNorm() <
            residual.squaredNorm()) {
          state = candidate;
          accepted = true;
          break;
        }
      }
      if (!accepted) {
        converged = step.cwiseAbs().maxCoeff() < 1e-7;
        if (!converged) out.flags(s) |= stalled;
        break;
      }
    }
    if (!converged) {
      if (!(out.flags(s) & (singular_response | nonfinite_output)))
        out.flags(s) |= recovery_failed;
      if (iteration == 30) out.flags(s) |= iteration_limit;
      return;
    }
    // Convergence always breaks before accepting another step.
    out.residual_norm(s) = residual.norm();
    for (Eigen::Index j = 0; j < n; ++j) {
      out.r(s, j) = model_.r(j) * (1 + state(2 * j));
      out.fr(s, j) = model_.fr(j) * (1 + 2 * model_.r(j) * state(2 * j + 1));
    }
  }
  void response(const Eigen::VectorXd &state, Eigen::VectorXd &predicted, Matrix &jac) {
    evaluate<true>(state,predicted,&jac);
  }
  template<bool Derivatives>
  void evaluate(const Eigen::VectorXd &state, Eigen::VectorXd &prediction, Matrix *target) {
    std::fill(turns.begin(),turns.end(),Turns{});
    const auto m = model_.probes.size(), n = model_.fr.size();
    prediction.resize(2 * m);
    if constexpr (Derivatives) target->resize(2 * m, 2 * n);
    const std::complex<double> imaginary(0, 1);
    for (Eigen::Index k = 0; k < m; ++k) {
      std::complex<double> z = 1.;
      for (Eigen::Index j = 0; j < n; ++j) {
        const auto fr = model_.fr(j) * (1 + 2 * model_.r(j) * state(2 * j + 1));
        const double loss = model_.r(j) * (1 + state(2 * j));
        const double a = model_.b(j) / (2 * loss * loss * loss);
        const auto [y, slope] = detuning(
            (model_.probes(k) / fr - 1) / (2 * loss), a, model_.nonlinear_branch,turns[j],counts);
        const std::complex<double> w(loss, 2 * loss * y);
        z -= model_.coupling(k, j) / w;
        if constexpr (Derivatives) {
        auto &jac=*target;
        const auto d = model_.gain(k) * model_.coupling(k, j) / (w * w);
        const double dx_dr = -2 * model_.b(j) * loss / (std::norm(w)*std::norm(w)*slope);
        const auto dr = d * (1. + imaginary*dx_dr) * model_.r(j);
        const auto df = -imaginary * d * model_.probes(k) / (fr * fr) *
                        (2 * model_.r(j) * model_.fr(j)) / slope;
        jac(k, 2 * j) = dr.real();
        jac(k + m, 2 * j) = dr.imag();
        jac(k, 2 * j + 1) = df.real();
        jac(k + m, 2 * j + 1) = df.imag();
        }
      }
      z *= model_.gain(k);
      prediction(k) = z.real();
      prediction(k + m) = z.imag();
    }
  }
private:
  JointModel model_;
  double rank_rtol_, condition_, condition_max_;
  std::uint8_t flags_{valid};
  Matrix covariance_;
  Eigen::VectorXd noise_amplification_;
  Eigen::Index rank_;
  Matrix whitening_;
  Eigen::VectorXd singular_values_;
};
} // namespace kids::reduce::trial
