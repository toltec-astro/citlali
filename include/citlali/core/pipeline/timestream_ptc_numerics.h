#pragma once
#include <Eigen/Core>
#include <cstdint>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace citlali::pipeline {
using PtcMatrix = Eigen::Matrix<double,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor>;
using PtcMask = Eigen::Array<std::uint8_t,Eigen::Dynamic,Eigen::Dynamic,Eigen::RowMajor>;
enum class PtcMethod { observed_als, pairwise_covariance, masked_covariance_count };
// Observed least squares fits coefficients on available rows of the basis.
// Orthogonal projection omits protected samples from both sides of V V^T.
// It retains the detector-map convention of zero off-diagonal covariance
// when two otherwise usable channels have no measured pair covariance.
enum class PtcProjection { observed_least_squares, masked_orthogonal };
enum class PtcEigensolve { full, leading, leading_plus_four };
struct PtcSolverRequest {
    PtcMethod method=PtcMethod::observed_als;
    int rank=0, iteration_limit=100;
    double relative_objective_tolerance=1e-5, relative_rank_tolerance=1e-10;
    PtcProjection projection=PtcProjection::observed_least_squares;
    // Permit a checked leading-mode solve for masked detector-map PCA.
    // Only rank three is eligible. Extra modes never enter projection.
    PtcEigensolve eigensolve=PtcEigensolve::full;
};
// Shared source-free column mean in the supplied signal units. Invalid
// storage is never read and an empty column has zero subtraction.
template<class Values, class Permitted>
double ptc_column_mean(const Values &values, Eigen::Index d, Permitted use) {
    long double sum=0;
    Eigen::Index count=0;
    for(Eigen::Index t=0;t<values.rows();++t) if(use(t)) {
        if(!std::isfinite(values(t,d)))
            throw std::invalid_argument("PTC admitted CAL value is nonfinite");
        sum+=values(t,d);
        ++count;
    }
    return count ? static_cast<double>(sum/count) : 0.;
}
struct PtcPattern { std::vector<Eigen::Index> entries, occurrences; };
// Prepared once per exact group/segment. Zero storage outside the mask is an
// arithmetic sentinel, never an observed value or a contribution to the fit.
struct PtcPrepared {
    PtcMatrix centered;
    PtcMask eligible;
    Eigen::VectorXd mean;
    std::vector<PtcPattern> time_patterns, detector_patterns;
    std::size_t eligible_count=0, complete_times=0;
    double preparation_seconds=0;
    enum class Centering { learn, already_centered };
    static PtcPrepared prepare(const PtcMatrix &values,const PtcMask &eligible,
        Centering centering=Centering::learn);
};
struct PtcFit {
    // Leading eigenvalues in basis order for covariance provenance.
    Eigen::VectorXd selected_eigenvalues;
    PtcSolverRequest request;
    Eigen::MatrixXd basis;
    bool converged=false;
    std::string stopping_reason, initialization="pairwise-covariance-eigenspace-v1";
    std::vector<double> objective;
    // Experimental count-normalized pair-overlap covariance; signed, unrepaired.
    std::vector<double> signed_spectrum;
    std::vector<std::size_t> overlap_counts, overlap_frequencies;
    double eigen_relative_residual=0, eigen_residual_tolerance=0,
        negative_to_positive_power=0, most_negative_to_largest_positive=0;
    int iterations=0;
    double fit_seconds=0, initialization_seconds=0, covariance_seconds=0,
        decomposition_seconds=0, coefficient_seconds=0, basis_seconds=0, check_seconds=0;
    std::size_t coefficient_factorizations=0, coefficient_factor_reuses=0;
};
struct PtcApplied {
    PtcMatrix values;
    // 0 retained; 1 excluded input; 2 failed fit; 4 deficient application;
    // 8 nonfinite application; 16 no eligible segment input (pipeline publication).
    // Causes are operation-local, not CAL facts.
    PtcMask causes;
    std::size_t retained=0, failed_times=0, factorizations=0, factor_reuses=0;
    double seconds=0;
};
// An initializer only. Current means, coefficients, objective and stopping are
// re-evaluated. Scope binds trajectory/branch/method/rank/network/physical segment
// and detector ordering; exact binary eligibility is checked independently.
struct PtcWarmStart {
    Eigen::MatrixXd basis;
    PtcMask eligible;
    PtcSolverRequest request;
    std::string scope;
    static PtcWarmStart from_converged(const PtcFit &,const PtcMask &,std::string);
};
PtcFit ptc_learn(const PtcPrepared &,PtcSolverRequest,
    const PtcWarmStart *initializer=nullptr,const std::string &expected_scope="");
PtcApplied ptc_apply(const PtcPrepared &,const PtcFit &);
// One preparation / learning / application sequence for all native modes.
// The response (if present) is projected with this same fit via ptc_response.
PtcApplied ptc_clean(const PtcMatrix &,const PtcMask &,PtcSolverRequest,
    const std::string &scope,PtcPrepared &,PtcFit &,
    PtcPrepared::Centering=PtcPrepared::Centering::learn);
// Detector-map adapter. Signal and optional kernel have already had the
// off-source mean removed before correlation grouping. A true exclusion
// protects a sample from projection without deciding map validity.
// One invocation after group formation. Active counts only columns in
// the actual covariance. Durations are overlapping scan-worker seconds.
struct PtcGroupStats {
    Eigen::Index supplied=0, active=0;
    std::size_t eligible=0;
    double solve_s=0., group_s=0.;
    const char *route="skipped";
};
struct PtcDetectorGroup {
    Eigen::MatrixXd signal,response,basis;
    Eigen::VectorXd eigenvalues;
    PtcGroupStats stats{};
};
PtcDetectorGroup ptc_detector_group(const Eigen::MatrixXd &signal,
    const Eigen::Matrix<bool,Eigen::Dynamic,Eigen::Dynamic> &excluded,
    const Eigen::VectorXd &detector_flags,Eigen::Index cut,Eigen::MatrixXd response,
    PtcEigensolve solver=PtcEigensolve::leading_plus_four);
// Apply the same frozen local linear operator to an explicit CAL-grid response.
// No subtraction of the signal mean, no response-derived admission or relearning.
PtcApplied ptc_response(const PtcPrepared &,const PtcFit &,const PtcMatrix &response);
} // namespace citlali::pipeline
