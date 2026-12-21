#pragma once
#include "fast.h"
namespace kids::reduce::trial {
// Focused branch test. Reuse the same turns for different probe detunings,
// including values on opposite sides of a fold. Compare to the original rule.
inline void check_turns() {
  for (const std::string_view branch:{"unique","increasing","decreasing"}) {
    for (double drive:{0.,.5,.75,.7698,.77,1.,3.}) {
      Turns cache;
      Counts c;
      for (double y0:{-4.,-1.5,-1.,-.87,-.6,-.25,0.,.75,2.}) {
        const auto a=stationary_detuning(y0,drive,branch);
        const auto b=detuning(y0,drive,branch,cache,c);
        const auto close=[](double x,double y) {
          return (std::isnan(x) && std::isnan(y)) ||
                 (std::isfinite(x) && std::isfinite(y) &&
                  std::abs(x-y)<=64*std::numeric_limits<double>::epsilon()*(1+std::abs(x)));
        };
        if (!close(a.first,b.first) || !close(a.second,b.second) || c.turns>1)
          throw std::runtime_error("cached branch comparison failed");
      }
      if (branch!="unique" && drive>=.77 && c.turns!=1)
        throw std::runtime_error("turning point cache not exercised");
    }
  }
}
// One plan per shard. Validation and detector selection are identical to
// 1f04c1a:src/kids/reduce/joint.cpp, but owned outside the chunk loop.
class Plan {
  struct Group {
    JointCalibration cal;
    std::vector<Index> columns;
    std::unique_ptr<FastSolver> instance;
    JointSolveCheckpoint checkpoint;
    double threshold=1e-6;
    std::vector<double> scores;
    std::uint64_t seen=0;
    bool eligible=false;
  };
  std::vector<Group> selected_groups;
  Index width;
  const std::uint64_t training;
  const double state_step_max=.25;
public:
  Plan(const TimeStreamSolver &prepared,std::span<const std::string> requested_groups,
       std::uint64_t prefix):width(prepared.channels()),training(prefix) {
  check_turns();
  check_guard();
  const auto &table=prepared.model_params();
  std::set<std::string> requested(requested_groups.begin(), requested_groups.end());
  if (requested.size()!=requested_groups.size())
    throw Error(ErrorCode::selection, "Duplicate requested joint group");
  for (const auto &id: requested)
    if (std::none_of(table.joint_models.begin(), table.joint_models.end(),
                    [&](const auto &g) { return g.group_id==id; }))
      throw Error(ErrorCode::selection, "Requested joint group absent from calibration");
  std::set<std::string> group_ids;
  std::set<Index> assigned;
  for (const auto &source : table.joint_models) {
    const auto m = source.channels.size(), n = source.resonator_ids.size();
    if (source.group_id.empty() || !group_ids.insert(source.group_id).second ||
        !m || !n || source.model.probes.size() != static_cast<Index>(m) ||
        source.model.fr.size() != static_cast<Index>(n) ||
        source.noise_source.empty() ||
        (source.gain_family != "affine" && source.gain_family != "delay") ||
        std::set<std::string>(source.resonator_ids.begin(),
                              source.resonator_ids.end())
                .size() != n ||
        std::any_of(source.resonator_ids.begin(), source.resonator_ids.end(),
                    [](const auto &s) { return s.empty(); }))
      throw Error(ErrorCode::model_params, "invalid joint identities");
    // Validate the complete payload even when only a subset is requested.
    JointTimeStreamSolver complete(source.model, source.rank_rtol,
                                   source.condition_max);
    std::vector<Index> positions, original;
    for (std::size_t k = 0; k < m; ++k) {
      if (source.channels[k] < 0 || !assigned.insert(source.channels[k]).second)
        throw Error(ErrorCode::model_params,
                    "joint groups reuse a channel identity");
      auto found = std::find(table.channels.begin(), table.channels.end(),
                             source.channels[k]);
      if (found == table.channels.end())
        continue;
      auto position = std::distance(table.channels.begin(), found);
      if (table.f_in_hz(position) != source.model.probes(k))
        throw Error(ErrorCode::frequency,
                    "joint probe differs from acquired calibration probe");
      positions.push_back(position);
      original.push_back(k);
    }
    if (!requested.empty() && !requested.contains(source.group_id)) continue;
    if (positions.empty())
      continue;
    Group g;
    g.cal = source;
    auto &cal = g.cal;
    auto &model = cal.model;
    const auto selected = positions.size();
    cal.channels.clear();
    model.probes.resize(selected);
    model.gain.resize(selected);
    model.coupling.resize(selected, n);
    model.iq_covariance.resize(2 * selected, 2 * selected);
    for (std::size_t k = 0; k < selected; ++k) {
      auto p = original[k];
      cal.channels.push_back(source.channels[p]);
      model.probes(k) = source.model.probes(p);
      model.gain(k) = source.model.gain(p);
      model.coupling.row(k) = source.model.coupling.row(p);
      for (std::size_t l = 0; l < selected; ++l)
        for (int a = 0; a < 2; ++a)
          for (int b = 0; b < 2; ++b)
            model.iq_covariance(k + a * selected, l + b * selected) =
                source.model.iq_covariance(p + a * m, original[l] + b * m);
    }
    g.columns=positions;
    g.instance=std::make_unique<FastSolver>(model,cal.rank_rtol,cal.condition_max,true,state_step_max);
    g.eligible = selected>n && cal.noise_source=="unit_iq_weights" &&
                 model.iq_covariance.isIdentity(0.) && !(cal.fit_flag & fit_unusable);
    selected_groups.emplace_back(std::move(g));
  }
  if (selected_groups.size()!=requested.size())
    throw Error(ErrorCode::selection,"missing trial group");
  }

  std::vector<JointTimeStreamResult> run(Samples i,Samples q,double normalization,
      const std::vector<bool>& reset,bool shortcut,std::ostream &metrics) {
    if (i.cols()!=width || q.rows()!=i.rows() || q.cols()!=width)
      throw Error(ErrorCode::shape,"trial acquisition axes changed");
    std::vector<JointTimeStreamResult> result;
    result.reserve(selected_groups.size());
    for (auto &g:selected_groups) {
      const auto begin=std::chrono::steady_clock::now();
      JointTimeStreamResult out;
      out.calibration=g.cal;
      out.state_step_max=state_step_max;
      auto &cal=out.calibration;
      auto &model=cal.model;
      const auto selected=g.columns.size(), n=cal.resonator_ids.size();
      Matrix real(i.rows(),selected),imag(q.rows(),selected);
      for (std::size_t k=0;k<selected;++k) {
        real.col(k)=i.col(g.columns[k]);
        imag.col(k)=q.col(g.columns[k]);
      }
      auto &solver=*g.instance;
      // No scores, thresholds or anchors are shared between observations.
      const bool learning=g.eligible && g.seen<training;
      const double limit=shortcut ? g.threshold : 1e-6;
      auto solved=solver.run(real,imag,normalization,g.checkpoint,reset,shortcut && !learning,limit);
      g.seen+=i.rows();
      if (learning && shortcut) {
        for (Index s=0;s<i.rows();++s) {
          const double v=std::pow(solved.residual_norm(s),2);
          if (!solved.flags(s) && std::isfinite(v)) g.scores.push_back(v);
        }
        if (g.seen==training && g.scores.size()>=512) {
          std::sort(g.scores.begin(),g.scores.end());
          const double x=.95*(g.scores.size()-1);
          const auto lo=static_cast<std::size_t>(x);
          g.threshold=std::max(1e-6,std::lerp(g.scores[lo],g.scores[lo+1],x-lo));
        }
      }
      const double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
      const auto &c=solver.counts;
      metrics << cal.group_id << ' ' << seconds << ' ' << limit << ' '
              << c.shortcuts << ' ' << c.local_bad << ' ' << c.large_step << ' '
              << c.large_residual << ' ' << c.mandatory << ' ' << c.exhaustive << ' '
              << c.first_svd_hits << ' ' << c.svds << ' ' << c.trials << ' '
              << c.turns << ' ' << c.iterations << ' ' << c.reused_local << ' ' << c.extended << ' '
              << solver.guard().first << ' ' << solver.guard().cause << ' ' << g.scores.size() << '\n';
      solver.counts={};
    out.r = std::move(solved.r);
    out.fr = std::move(solved.fr);
    out.flags = std::move(solved.flags);
    out.residual_norm = std::move(solved.residual_norm);
    out.sample_rank = std::move(solved.rank);
    out.sample_condition = std::move(solved.condition);
    out.rank = solver.rank();
    out.condition = solver.condition();
    out.singular_values = solver.singular_values();
    out.covariance = solver.covariance();
    out.noise_amplification = solver.noise_amplification();
    out.calibration_flags = solver.flags();
    if (cal.fit_flag & fit_unusable) {
      g.checkpoint=JointSolveCheckpoint{};
      out.calibration_flags |= invalid_model;
      for (Index s = 0; s < out.flags.size(); ++s)
        out.flags(s) |= invalid_model;
      out.r.setConstant(std::numeric_limits<double>::quiet_NaN());
      out.fr.setConstant(std::numeric_limits<double>::quiet_NaN());
      out.residual_norm.setConstant(std::numeric_limits<double>::quiet_NaN());
    }
    out.x.resize(i.rows(), selected * n);
    for (std::size_t k = 0; k < selected; ++k)
      for (std::size_t j = 0; j < n; ++j)
        out.x.col(k * n + j) =
            (model.probes(k) / out.fr.col(j).array() - 1).matrix();
    result.push_back(std::move(out));
  }
  return result;
}
};
} // namespace kids::reduce::trial
