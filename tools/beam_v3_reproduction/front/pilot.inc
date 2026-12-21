  // Private speed experiment only. Keep the full search intact as fallback.
  // The audit cadence is tied to native occurrence, independent of chunk boundaries.
  JointSolveResult solve(Samples i, Samples q, double normalization=1.,
                         JointSolveCheckpoint *checkpoint=nullptr,
                         const std::vector<bool> &reset={}) const {
    const auto n=model_.fr.size(), m=model_.probes.size(), nt=i.rows();
    if (!checkpoint || !checkpoint->pilot || !continuation_ || !nt || i.cols()!=m || q.cols()!=m ||
        q.rows()!=nt || (!reset.empty() && reset.size()!=static_cast<std::size_t>(nt)) ||
        (checkpoint->state.size() && (checkpoint->state.size()!=2*n ||
                                       !checkpoint->state.allFinite())))
      return solve_reference(i,q,normalization,checkpoint,reset);
    JointSolveResult out;
    out.fr.resize(nt,n); out.r.resize(nt,n);
    out.condition.resize(nt); out.rank.resize(nt); out.flags.resize(nt);
    out.residual_norm.resize(nt);
    Index shortcuts=0;
    for (Index s=0;s<nt;++s,++checkpoint->occurrence) {
      const bool gap=!reset.empty() && reset[s];
      const bool finite=i.row(s).allFinite() && q.row(s).allFinite();
      bool fast=false;
      JointSolveResult row;
      if (finite && !gap && checkpoint->previous_clean && checkpoint->state.size() &&
          checkpoint->occurrence%64!=0) {
        row=solve_local(i.middleRows(s,1),q.middleRows(s,1),normalization,checkpoint->state);
        // Conservative trial: a locally unflagged solution with squared whitened
        // residual <= 1e-6 cannot be beaten by the existing score tie-break.
        // Another solution can still make it ambiguous. Test that explicitly.
        if (row.flags(0)==0 && std::pow(row.residual_norm(0),2)<=1e-6) {
          Eigen::VectorXd state(2*n);
          for (Index j=0;j<n;++j) {
            state(2*j)=row.r(0,j)/model_.r(j)-1;
            state(2*j+1)=(row.fr(0,j)/model_.fr(j)-1)/(2*model_.r(j));
          }
          if (state.allFinite() &&
              (state-checkpoint->state).cwiseAbs().maxCoeff()<=state_step_max_) {
            checkpoint->state=state;
            fast=true;
            ++shortcuts;
          }
        }
      }
      if (!fast) {
        row=solve_reference(i.middleRows(s,1),q.middleRows(s,1),normalization,
                            checkpoint,std::vector<bool>{gap});
      }
      checkpoint->previous_clean=finite && row.flags(0)==0;
      out.r.row(s)=row.r.row(0); out.fr.row(s)=row.fr.row(0);
      out.flags(s)=row.flags(0); out.residual_norm(s)=row.residual_norm(0);
      out.rank(s)=row.rank(0); out.condition(s)=row.condition(0);
    }
    std::cerr << "pilot_rows " << nt << " " << shortcuts << '\n';
    return out;
  }
