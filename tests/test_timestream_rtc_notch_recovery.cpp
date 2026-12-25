#include "timestream_rtc_reassessment_test_support.h"
#include <citlali/core/pipeline/timestream_rtc_line_population.h>
#include <citlali/core/pipeline/timestream_rtc_notch_recovery.h>
#include <citlali/core/pipeline/timestream_rtc_pipeline.h>
#include <citlali/core/pipeline/timestream_rtc_output_grid.h>
#include <citlali/core/pipeline/timestream_cal_rtc_source.h>
#include <citlali/core/pipeline/timestream_cal_pipeline.h>
#include <citlali/core/pipeline/timestream_ptc_cal_source.h>
#include <citlali/core/pipeline/timestream_ptc_pipeline.h>
#include "../tools/timestream_successor/rtc_multidetector_bindings.h"
#include "../src/citlali/cli/rtc_array_filter_input.h"
#include "../src/citlali/cli/rtc_quarantine_input.h"
#include <filesystem>
#include "../src/citlali/cli/rtc_binary_output.h"
#include <bit>
#include <citlali/core/pipeline/point_rtc_source_probe.h>
#include <gtest/gtest.h>
#include <citlali/core/pipeline/timestream_processing_scan_native.h>
#include <citlali/core/pipeline/timestream_rtc_common_mode.h>
#include <citlali/core/pipeline/timestream_rtc_disturbance_exclusion.h>
#include "../src/citlali/cli/rtc_window_support.h"

namespace {
using namespace citlali::pipeline;
using citlali::test::rtc_reassessment::Fixture;
using citlali::test::rtc_reassessment::Input;
struct Trial : Fixture {
  std::shared_ptr<const RtcTransientExclusionPlan> transient;
  std::shared_ptr<const RtcLinePowerEvidence> lines;
  std::shared_ptr<const RtcLinePowerConsideration> joint;
  RtcNotchRecoveryDomain domain;
  explicit Trial(const Input &in, double speed = 10,
                 RtcSpikeProtection protection = RtcSpikeProtection::unavailable,
                 std::vector<RtcExistingScanNativeSupport> science = {},
                 std::optional<RtcExistingProcessingDomain> processing = std::nullopt,
                 const std::vector<bool> &excluded = {})
      : Fixture(in, protection, excluded) {
    auto support = RtcJumpSupportEvidence::learn(transition, 9);
    auto refit = RtcJumpRefitEvidence::learn(
        RtcJumpRefitRequest::consider(support, val, 10), 11);
    auto measured = RtcJumpReassessmentEvidence::learn(
        RtcJumpRemeasureRequest::consider(refit, val, 12), 13);
    auto admission = RtcJumpAdmissionDecision::consider(
        RtcJumpReassessmentDecision::consider(measured, val, 14), val, 15);
    auto scans = science.empty() ? nullptr : RtcExistingScanBinding::admit(parent,"controlled-processing",
        "controlled-native-relation","controlled-clock",RtcExistingScanSupportState::conservative_native_support_bound,
        std::move(science),std::move(processing));
    auto jumps = RtcJumpExclusionPlan::consider(admission, scans, val, 16);
    transient = RtcTransientExclusionPlan::consider(
        review->original_screening_handle(), jumps, val, 17);
    auto native =
        ValNativeRealization::create(parent, {ValProducer::align, 1}, 1,
                                     ValNativeProductRole::original_input, 0);
    auto identity = RtcSpectralInputIdentity::bind(
        native, val, spikes->input_handle()->span(0),
        RtcSpectralInputStage::original_reference, "finite-control", 1);
    auto spectral = RtcNativeSpectralEvidence::learn_initial(
        spikes, {identity}, {{0, "control-cadence", .008192, 1e-7}}, 18);
    lines = RtcLinePowerEvidence::learn(spectral, val,
                                        RtcLinePowerProfile::initial_2_hz, 19);
    joint = RtcLinePowerConsideration::rank(
        lines,
        RtcSpectralTransientConsideration::consider(spectral, val, review, val,
                                                    20),
        21);
    auto times = Eigen::VectorXd::LinSpaced(5000, 999, 1098.98);
    Eigen::VectorXd ra = (times.array() - 999) * speed * std::numbers::pi /
                         (180 * 3600),
                    dec = Eigen::VectorXd::Zero(times.size());
    AstScanMotionSourceMetadata metadata{
        AstScanMotionProducerKind::real_toltec,
        "Science",
        "Lissajous",
        1,
        2000,
        0,
        50,
        AstScanMotionFieldRegistry::source_ra_act_source_dec_act_j2000_radians,
        "controlled-constant-motion"};
    auto source = AstScanMotionSource::admit(parent->scope(), parent->scope(),
                                             0, metadata, times, ra, dec);
    domain.motion = AstScanMotionNetworkView::admit(
        build_ast_scan_motion_product(source, {1, 2, 3, 4}),
        parent->network(0).occurrence_axis().native_timing_handle());
    domain.identity = "controlled-domain";
    domain.detector_array_association =
        parent->network(0).detector(0).detector_association_record_id;
    domain.speed_ceiling_arcsec_per_sec = 20;
    domain.nominal_interval_seconds = .008192;
  }
  auto plan(bool notch = false, bool reject = false,
            std::vector<double> finite = {}, std::uint32_t detector = 0,
            std::vector<std::shared_ptr<const RtcDonorFillPlan>> donors = {},
            const citlali::cli::detail::RtcArrayFilterInput *profile = nullptr) const {
    RtcLineTransferSpecification s;
    s.identity = "controlled-plan";
    s.lowpass_identity = "test-only-centered3";
    s.state_support_identity = "mature-kernel";
    s.input_interval_seconds =
        lines->spectral_handle()->network(0).interval_seconds;
    s.factor = 2;
    s.centered_lowpass = {.25, .5, .25};
    if (!finite.empty()) {
      s.finite_notch_identity = "finite-control";
      s.centered_notch = std::move(finite);
    }
    auto d = domain;
    if(profile) {
      profile->require_cadence(.008192,s.input_interval_seconds);
      s.centered_lowpass=profile->coefficients;s.lowpass_identity=profile->identity;s.factor=profile->factor;
      d.array=profile->array;d.speed_ceiling_arcsec_per_sec=profile->speed_ceiling;
    }
    if (detector != 0)
      d.detector_array_association =
          parent->network(0).detector(detector).detector_association_record_id;
    d.reject = reject;
    if (notch) {
      d.speed_support = RtcSpeedSupportTreatment::comparison_reject_both;
      timestream::Filter f;
      f.w0s = {11};
      f.qs = {22};
      f.make_notch_filter(1 / s.input_interval_seconds);
      RtcNotchResponseSection n;
      n.identity = "11Hz";
      for (int i = 0; i < 3; ++i) {
        n.a[i] = f.notch_a[0][i];
        n.b[i] = f.notch_b[0][i];
      }
      s.notches = {n};
      d.notch_guard_samples = 1100;
    }
    return RtcNotchRecoveryPlan::consider(
        RtcLineTransferAssessment::consider(
            RtcLineTransferCandidate::bind(lines, 0, detector, s), joint, val,
            22),
        transient, val, d, 23, std::move(donors));
  }
  auto apply(const std::shared_ptr<const RtcNotchRecoveryPlan> &p,
             const RtcRecoveryInjection *inj = nullptr) const {
    const std::array parts{spikes->input_handle()};
    return RtcNotchRecoveryResult::apply(p, spikes->input_handle(), val, parts,
                                         inj);
  }
};

YAML::Node fixed_array_lowpass(int array) {
  const std::array names{"a1100.json","a1400.json","a2000.json"};
  const auto path=std::filesystem::path(__FILE__).parent_path().parent_path()/
      "validation/rtc_development_lowpass_2026-09-19"/names.at(array);
  return YAML::LoadFile(path.string());
}

TEST(rtc_array_lowpass, explicit_binding_rejects_wrong_array_cadence_and_changed_coefficients) {
  using citlali::cli::detail::read_rtc_array_filter;
  for(int array=0;array<3;++array) {
    auto node=fixed_array_lowpass(array);auto p=read_rtc_array_filter(node,array);
    EXPECT_NO_THROW(p.require_cadence(.008192,.008192));
    EXPECT_THROW(p.require_cadence(.016384,.016384),std::invalid_argument);
    EXPECT_THROW(read_rtc_array_filter(node,(array+1)%3),std::invalid_argument);
    auto modified=YAML::Clone(node);modified["coefficients_sha256"]="changed";
    EXPECT_THROW(read_rtc_array_filter(modified,array),std::invalid_argument);
    modified=YAML::Clone(node);modified["factor"]=4;
    EXPECT_THROW(read_rtc_array_filter(modified,array),std::invalid_argument);
  }
}

TEST(rtc_array_lowpass, actual_short_array_filters_preserve_native_phase_and_physical_support) {
  Input in(6000);
  in.rs[1700*3]=NativeReadoutCoordinateState::measured(true,false,true,true);
  for(std::size_t i=3000;i<in.times.size();++i){in.times[i]+=1;in.counters[i]+=122;}
  Trial t(in);
  for(int array=0;array<2;++array) {
    auto profile=citlali::cli::detail::read_rtc_array_filter(fixed_array_lowpass(array),array);
    auto plan=t.plan(false,false,{},0,{},&profile);auto result=t.apply(plan);
    const auto half=profile.coefficients.size()/2;
    EXPECT_EQ(plan->assessment_handle()->candidate_handle()->specification().factor,1);
    EXPECT_EQ(result->causes()[1700],RtcNotchRecoveryCause::producer_invalid);
    for(std::size_t i=3000-half;i<3000+half;++i)
      EXPECT_EQ(result->causes()[i],RtcNotchRecoveryCause::boundary_guard);
    for(std::size_t row:{1200U,4500U}) {
      const auto native=in.first_native_row+row;
      ASSERT_TRUE(std::find(result->output_native_rows().begin(),result->output_native_rows().end(),native)!=result->output_native_rows().end());
      for(auto c:{NativeReadoutCoordinate::x,NativeReadoutCoordinate::r}) {
        double expected=0;
        for(std::size_t j=0;j<profile.coefficients.size();++j)
          expected=std::fma(profile.coefficients[j],t.parent->network(0).value(c,native+j-half,0),expected);
        EXPECT_DOUBLE_EQ(result->filtered_native_pair()(row,static_cast<int>(c)),expected);
        EXPECT_DOUBLE_EQ(t.parent->network(0).value(c,native,0),c==NativeReadoutCoordinate::x?in.x(row,0):in.r(row,0));
      }
    }
  }
}

auto population_members(const Trial &t) {
  std::vector<RtcLinePopulationMember> members;
  for (std::uint32_t d = 0; d < 3; ++d) {
    const auto &b = t.parent->network(0).detector(d);
    members.push_back(
        {0, d, b.detector_occurrence_id, b.detector_association_record_id,
         "controlled-science", RtcOpticalArray::a2000,
         d == 2 ? std::nullopt : std::optional<double>(d == 0 ? 1. : 4.),
         "controlled-prior-APT", "fixed-inverse-square-sensitivity"});
  }
  return members;
}

TEST(rtc_line_population,
     learn_preserves_overlapping_causes_and_exact_original_context) {
  Input in(6000);
  in.xs[3000 * 3] =
      NativeReadoutCoordinateState::measured(true, false, true, true);
  in.rs[3000 * 3] = in.xs[3000 * 3];
  for (std::size_t i = 4000; i < in.times.size(); ++i) {
    in.times[i] += .5;
    in.counters[i] += 30;
  }
  Trial t(in);
  auto p = RtcLinePopulationEvidence::learn(t.lines, t.transient,
                                            population_members(t), 99);
  ASSERT_EQ(p->detectors().size(), 3);
  EXPECT_EQ(p->line_handle().get(), t.lines.get());
  EXPECT_EQ(p->line_handle()->snapshot_handle().get(), t.val.get());
  EXPECT_FALSE(p->treatment_selected);
  const auto &d = p->detectors()[0];
  EXPECT_EQ(d.paired_original_cells, 5999);
  bool found = false;
  for (const auto &s : d.support) {
    if (s.rows.first <= 3100 && s.rows.past_last > 3100) {
      EXPECT_EQ(s.cause_bits & 3, 3);
      found = true;
    }
    EXPECT_FALSE(s.rows.first < 4100 && s.rows.past_last > 4100);
  }
  EXPECT_TRUE(found);
  EXPECT_FALSE(p->detectors()[2].member.reference_weight.has_value());
  EXPECT_DOUBLE_EQ(
      t.parent->network(0).value(NativeReadoutCoordinate::x, 3100, 0),
      in.x(3000, 0));
}

TEST(rtc_line_population,
     incomplete_duplicate_foreign_or_unbound_weight_inputs_fail) {
  Input in(6000);
  Trial t(in), other(in);
  auto m = population_members(t);
  auto incomplete = m;
  incomplete.pop_back();
  EXPECT_THROW(
      RtcLinePopulationEvidence::learn(t.lines, t.transient, incomplete, 1),
      std::invalid_argument);
  auto duplicate = m;
  duplicate[1] = duplicate[0];
  EXPECT_THROW(
      RtcLinePopulationEvidence::learn(t.lines, t.transient, duplicate, 1),
      std::invalid_argument);
  auto bad = m;
  bad[0].reference_weight = NAN;
  EXPECT_THROW(RtcLinePopulationEvidence::learn(t.lines, t.transient, bad, 1),
               std::invalid_argument);
  bad = m;
  bad[0].weight_authority.clear();
  EXPECT_THROW(RtcLinePopulationEvidence::learn(t.lines, t.transient, bad, 1),
               std::invalid_argument);
  EXPECT_THROW(RtcLinePopulationEvidence::learn(t.lines, other.transient, m, 1),
               std::invalid_argument);
}

TEST(rtc_line_population,
     consider_requires_complete_denominator_and_retains_missing_recovery) {
  Input in(6000);
  Trial t(in);
  auto p = RtcLinePopulationEvidence::learn(t.lines, t.transient,
                                            population_members(t), 1);
  std::vector<std::shared_ptr<const RtcNotchRecoveryPlan>> b;
  for (std::uint32_t d = 0; d < 3; ++d)
    b.push_back(t.plan(false, false, {}, d));
  auto recovery = t.plan(false, false, {.1, -.2, 1.2, -.2, .1});
  auto c = RtcLinePopulationComparison::consider(p, b, {recovery}, 2);
  ASSERT_EQ(c->contributions().size(), 3);
  const auto &v = c->contributions();
  EXPECT_EQ(v[0].baseline_cells, 5998);
  EXPECT_EQ(*v[0].recovery_cells, 5994);
  EXPECT_DOUBLE_EQ(*v[1].baseline_weight_seconds,
                   4 * *v[0].baseline_weight_seconds);
  EXPECT_FALSE(v[1].recovery_cells.has_value());
  EXPECT_FALSE(v[2].baseline_weight_seconds.has_value());
  EXPECT_FALSE(c->scientific_recovery_admitted);
  auto applied = t.apply(recovery);
  EXPECT_EQ(*v[0].recovery_cells,
            std::count(applied->causes().begin(), applied->causes().end(),
                       RtcNotchRecoveryCause::retained));
  b.pop_back();
  EXPECT_THROW(RtcLinePopulationComparison::consider(p, b, {recovery}, 3),
               std::invalid_argument);
}

TEST(rtc_line_population,
     rejection_zero_is_distinct_from_unavailable_and_iir_is_not_finite) {
  Input in(6000);
  Trial t(in);
  auto p = RtcLinePopulationEvidence::learn(t.lines, t.transient,
                                            population_members(t), 1);
  std::vector<std::shared_ptr<const RtcNotchRecoveryPlan>> b;
  for (std::uint32_t d = 0; d < 3; ++d)
    b.push_back(t.plan(false, false, {}, d));
  auto c =
      RtcLinePopulationComparison::consider(p, b, {t.plan(false, true)}, 2);
  ASSERT_TRUE(c->contributions()[0].recovery_cells.has_value());
  EXPECT_EQ(*c->contributions()[0].recovery_cells, 0);
  EXPECT_THROW(RtcLinePopulationComparison::consider(p, b, {t.plan(true)}, 3),
               std::invalid_argument);
  EXPECT_THROW(t.plan(true)->finite_retained_runs(), std::invalid_argument);
}

TEST(rtc_notch_recovery, centered_fir_exact_native_phase_and_original_replay) {
  Input in(6000);
  Trial t(in);
  auto p = t.plan();
  auto a = t.apply(p), b = t.apply(p);
  ASSERT_FALSE(a->output_native_rows().empty());
  for (auto row : a->output_native_rows()) {
    EXPECT_EQ((row - 100) % 2, 0);
    const auto i = row - 100;
    EXPECT_NEAR(a->filtered_native_pair()(i, 0),
                .25 * in.x(i - 1, 0) + .5 * in.x(i, 0) + .25 * in.x(i + 1, 0),
                1e-12);
    EXPECT_DOUBLE_EQ(a->filtered_native_pair()(i, 0),
                     b->filtered_native_pair()(i, 0));
    EXPECT_DOUBLE_EQ(
        t.parent->network(0).value(NativeReadoutCoordinate::x, row, 0),
        in.x(i, 0));
  }
}
TEST(rtc_notch_recovery,
     physical_gap_and_declared_invalid_pair_split_support_without_compression) {
  Input in(6000);
  in.xs[3000 * 3] =
      NativeReadoutCoordinateState::measured(true, false, true, true);
  for (std::size_t i = 4000; i < in.times.size(); ++i) {
    in.times[i] += .5;
    in.counters[i] += 30;
  }
  Trial t(in);
  auto a = t.apply(t.plan());
  EXPECT_EQ(a->causes()[3000], RtcNotchRecoveryCause::producer_invalid);
  EXPECT_EQ(a->causes()[2999], RtcNotchRecoveryCause::boundary_guard);
  EXPECT_EQ(a->causes()[4000], RtcNotchRecoveryCause::boundary_guard);
  EXPECT_EQ(a->causes()[3999], RtcNotchRecoveryCause::boundary_guard);
  EXPECT_GT(a->output_native_rows().back(), 5000);
}
TEST(rtc_notch_recovery, paired_injection_same_plan_linear_response_and_flags) {
  Input in(6000);
  Trial t(in);
  auto p = t.plan(true);
  auto a = t.apply(p);
  RtcRecoveryInjection inj{
      p, "paired-controlled-source",
      Eigen::Matrix<double, Eigen::Dynamic, 2>::Zero(6000, 2)};
  for (int i = 0; i < 6000; ++i) {
    double z = (i - 3000) / 7.;
    inj.delta(i, 0) = std::exp(-z * z / 2);
    inj.delta(i, 1) = 2 * inj.delta(i, 0);
  }
  auto b = t.apply(p, &inj);
  EXPECT_EQ(a->causes(), b->causes());
  EXPECT_EQ(a->output_native_rows(), b->output_native_rows());
  const auto once = inj.delta;
  inj.delta *= 3;
  auto c = t.apply(p, &inj);
  for (auto row : a->output_native_rows())
    for (int k = 0; k < 2; ++k) {
      auto i = row - 100;
      EXPECT_NEAR(c->filtered_native_pair()(i, k) -
                      a->filtered_native_pair()(i, k),
                  3 * (b->filtered_native_pair()(i, k) -
                       a->filtered_native_pair()(i, k)),
                  1e-9);
    }
  EXPECT_FALSE(b->map_input_authorized);
  EXPECT_FALSE(b->independent_measurements);
}
TEST(rtc_notch_recovery, rejection_retains_original_and_gives_no_outputs) {
  Input in(6000);
  Trial t(in);
  auto a = t.apply(t.plan(false, true));
  EXPECT_TRUE(a->output_native_rows().empty());
  EXPECT_EQ(a->causes()[3000], RtcNotchRecoveryCause::rejection);
  EXPECT_DOUBLE_EQ(
      t.parent->network(0).value(NativeReadoutCoordinate::x, 3100, 0),
      in.x(3000, 0));
}
TEST(rtc_notch_recovery, stale_parent_val_and_injection_fail_closed) {
  Input in(6000);
  Trial t(in);
  auto p = t.plan();
  const std::array parts{t.spikes->input_handle()};
  EXPECT_THROW(RtcNotchRecoveryResult::apply(
                   p, NativePairedReadoutView::full(t.parent), t.val, parts),
               std::invalid_argument);
  EXPECT_THROW(RtcNotchRecoveryResult::apply(p, t.spikes->input_handle(),
                                             ValSnapshot::initial(t.parent),
                                             parts),
               StaleRtcValGeneration);
  RtcRecoveryInjection inj{
      t.plan(), "wrong-plan",
      Eigen::Matrix<double, Eigen::Dynamic, 2>::Zero(6000, 2)};
  EXPECT_THROW(t.apply(p, &inj), std::invalid_argument);
}
TEST(
    rtc_notch_recovery,
    unexpected_nonfinite_rejected_at_ingress_and_declared_invalid_splits_support) {
  Input in(6000);
  in.x(3000, 0) = NAN;
  EXPECT_THROW({ Trial unexpected(in); }, std::invalid_argument);
  in.xs[3000 * 3] =
      NativeReadoutCoordinateState::measured(true, false, true, false);
  Trial declared(in);
  auto a = declared.apply(declared.plan());
  EXPECT_EQ(a->causes()[3000], RtcNotchRecoveryCause::producer_invalid);
}
TEST(
    rtc_notch_recovery,
    finite_sine_transfer_matches_explicit_notch_and_preserves_coordinate_pairing) {
  Input in(6000);
  Trial t(in);
  auto p = t.plan(true);
  auto a = t.apply(p);
  RtcRecoveryInjection inj{
      p, "known-two-frequency-response",
      Eigen::Matrix<double, Eigen::Dynamic, 2>::Zero(6000, 2)};
  const auto dt = p->assessment_handle()
                      ->candidate_handle()
                      ->specification()
                      .input_interval_seconds;
  for (int i = 0; i < 6000; ++i) {
    inj.delta(i, 0) = std::sin(2 * std::numbers::pi * 11 * dt * i);
    inj.delta(i, 1) = std::sin(2 * std::numbers::pi * 3 * dt * i);
  }
  auto b = t.apply(p, &inj);
  double line_max = 0, pass_max = 0;
  double gain = std::real(
      p->assessment_handle()->candidate_handle()->combined_response(3));
  for (auto row : a->output_native_rows()) {
    auto i = row - 100;
    line_max = std::max(line_max, std::abs(b->filtered_native_pair()(i, 0) -
                                           a->filtered_native_pair()(i, 0)));
    pass_max = std::max(pass_max, std::abs(b->filtered_native_pair()(i, 1) -
                                           a->filtered_native_pair()(i, 1) -
                                           gain * inj.delta(i, 1)));
  }
  EXPECT_LT(line_max, 1e-5);
  EXPECT_LT(pass_max, 1e-5);
}
TEST(rtc_notch_recovery, engineering_partition_does_not_reset_filter_state) {
  Input in(6000);
  Trial t(in);
  auto p = t.plan(true);
  auto a = t.apply(p);
  std::vector<std::shared_ptr<const NativePairedReadoutView>> parts{
      NativePairedReadoutView::admit(t.parent, {{0, 100, 3001}}),
      NativePairedReadoutView::admit(t.parent, {{0, 3001, 6100}})};
  auto b =
      RtcNotchRecoveryResult::apply(p, t.spikes->input_handle(), t.val, parts);
  EXPECT_EQ(a->causes(), b->causes());
  EXPECT_EQ(a->output_native_rows(), b->output_native_rows());
  for (auto row : a->output_native_rows())
    EXPECT_EQ(a->filtered_native_pair().row(row - 100),
              b->filtered_native_pair().row(row - 100));
  parts.pop_back();
  EXPECT_THROW(
      RtcNotchRecoveryResult::apply(p, t.spikes->input_handle(), t.val, parts),
      std::invalid_argument);
}
TEST(rtc_notch_recovery,
     mismatched_motion_and_unsupported_optical_domain_fail_closed) {
  Input in(6000);
  Trial t(in);
  t.domain.speed_ceiling_arcsec_per_sec = 1000;
  EXPECT_THROW(t.plan(), std::invalid_argument);
  t.domain.speed_ceiling_arcsec_per_sec = 20;
  t.domain.detector_array_association = "different-array-relation";
  EXPECT_THROW(t.plan(), std::invalid_argument);
}

TEST(rtc_notch_recovery,
     short_finite_record_retains_unavailable_boundary_disposition) {
  Input in(1000);
  Trial t(in);
  auto a = t.apply(t.plan(true));
  EXPECT_TRUE(a->output_native_rows().empty());
  EXPECT_EQ(a->causes()[500], RtcNotchRecoveryCause::boundary_guard);
}

TEST(rtc_notch_recovery,
     inclusive_minimum_and_sampling_ceiling_use_existing_authority) {
  EXPECT_FALSE(ast_scan_motion_speed_admitted(std::nextafter(1., 0.)));
  EXPECT_TRUE(ast_scan_motion_speed_admitted(1.));
  Input in(6000);
  Trial slow(in, .5);
  auto low = slow.apply(slow.plan());
  EXPECT_FALSE(low->output_native_rows().empty());
  EXPECT_FALSE(low->map_center_admitted(3100));
  EXPECT_EQ(low->plan_handle()->input_causes()[3000], RtcNotchRecoveryCause::below_minimum_speed);
  EXPECT_EQ(low->causes()[3000], RtcNotchRecoveryCause::retained);
  Trial fast(in, 150);
  fast.domain.speed_ceiling_arcsec_per_sec = 235;
  auto plan = fast.plan();
  auto high = fast.apply(plan);
  EXPECT_NEAR(plan->sampling_speed_limit_arcsec_per_sec(), 123.277762, 1e-5);
  EXPECT_FALSE(high->output_native_rows().empty());
  EXPECT_FALSE(high->map_center_admitted(3100));
  EXPECT_EQ(plan->input_causes()[3000],
            RtcNotchRecoveryCause::insufficient_output_sampling);
  fast.domain.speed_support=RtcSpeedSupportTreatment::comparison_reject_both;
  EXPECT_TRUE(fast.apply(fast.plan())->output_native_rows().empty());
  Trial ordinary(in);
  EXPECT_TRUE(ordinary.plan()->finite_five_second_footprint());
  EXPECT_FALSE(ordinary.plan(true)->finite_five_second_footprint());
}

TEST(rtc_notch_recovery, finite_two_stage_impulse_has_exact_support_and_phase) {
  Input in(6000);
  Trial t(in);
  auto p = t.plan(false, false, {.25, .5, .25});
  auto a = t.apply(p);
  RtcRecoveryInjection inj{
      p, "finite-impulse",
      Eigen::Matrix<double, Eigen::Dynamic, 2>::Zero(6000, 2)};
  inj.delta(3000, 0) = 1;
  inj.delta(3000, 1) = 2;
  auto b = t.apply(p, &inj);
  const std::array expected{.0625, .25, .375, .25, .0625};
  for (int i = 2990; i <= 3010; ++i)
    for (int c = 0; c < 2; ++c) {
      const auto wanted =
          i >= 2998 && i <= 3002 ? expected[i - 2998] * (c + 1) : 0;
      EXPECT_NEAR(b->filtered_native_pair()(i, c) -
                      a->filtered_native_pair()(i, c),
                  wanted, 1e-12);
    }
  EXPECT_TRUE(p->finite_five_second_footprint());
  EXPECT_EQ(a->causes(), b->causes());
  EXPECT_EQ(a->output_native_rows(), b->output_native_rows());
}
TEST(rtc_notch_recovery, finite_notch_dc_and_tone_follow_frozen_response) {
  Input in(6000);
  Trial t(in);
  const double dt = t.lines->spectral_handle()->network(0).interval_seconds;
  const double outer = 1 / (2 * (1 - std::cos(2 * std::numbers::pi * 11 * dt)));
  auto p = t.plan(false, false, {outer, 1 - 2 * outer, outer});
  auto a = t.apply(p);
  RtcRecoveryInjection inj{
      p, "finite-dc-and-line",
      Eigen::Matrix<double, Eigen::Dynamic, 2>::Zero(6000, 2)};
  for (int i = 0; i < 6000; ++i) {
    inj.delta(i, 0) = std::sin(2 * std::numbers::pi * 11 * dt * i);
    inj.delta(i, 1) = 2;
  }
  auto b = t.apply(p, &inj);
  EXPECT_NEAR(
      std::abs(
          p->assessment_handle()->candidate_handle()->combined_response(11)),
      0, 1e-12);
  for (auto row : a->output_native_rows()) {
    auto i = row - 100;
    EXPECT_NEAR(b->filtered_native_pair()(i, 0) -
                    a->filtered_native_pair()(i, 0),
                0, 1e-10);
    EXPECT_NEAR(b->filtered_native_pair()(i, 1) -
                    a->filtered_native_pair()(i, 1),
                2, 1e-12);
  }
}
TEST(rtc_notch_recovery,
     finite_chain_never_bridges_exclusions_or_uses_padding) {
  Input in(6000);
  in.xs[3000 * 3] =
      NativeReadoutCoordinateState::measured(true, false, true, true);
  Trial t(in);
  auto a = t.apply(t.plan(false, false, {.25, .5, .25}));
  EXPECT_EQ(a->causes()[3000], RtcNotchRecoveryCause::producer_invalid);
  for (int i : {2998, 2999, 3001, 3002})
    EXPECT_EQ(a->causes()[i], RtcNotchRecoveryCause::boundary_guard);
  EXPECT_TRUE(std::isnan(a->conditioned_native_pair()(2999, 0)));
  EXPECT_TRUE(std::isfinite(a->conditioned_native_pair()(2998, 0)));
  EXPECT_TRUE(std::isfinite(a->filtered_native_pair()(2997, 0)));
  EXPECT_TRUE(std::isfinite(a->filtered_native_pair()(3003, 0)));
}
TEST(rtc_notch_recovery,
     finite_trials_reject_mixed_invalid_or_overlong_operators) {
  Input in(6000);
  Trial t(in);
  EXPECT_THROW(t.plan(true, false, {.25, .5, .25}), std::invalid_argument);
  EXPECT_THROW(t.plan(false, false, {.5, .5}), std::invalid_argument);
  EXPECT_THROW(t.plan(false, false, {.25, .5, .2}), std::invalid_argument);
  EXPECT_THROW(t.plan(false, false, {.25, NAN, .25}), std::invalid_argument);
  EXPECT_THROW(t.plan(false, false, {.25, 1., .25}), std::invalid_argument);
  std::vector<double> long_filter(1301, 0);
  long_filter[650] = 1;
  EXPECT_THROW(t.plan(false, false, long_filter), std::invalid_argument);
}

std::vector<std::shared_ptr<const RtcNotchRecoveryPlan>> complete_plans(
    const Trial &t, std::vector<double> notch = {},
    std::vector<std::shared_ptr<const RtcDonorFillPlan>> donors = {}) {
  return {t.plan(false,false,notch,0,donors), t.plan(false,false,notch,1),
          t.plan(false,false,notch,2)};
}
auto complete_apply(const Trial &t, std::shared_ptr<const RtcPipelinePlan> p) {
  const std::array parts{t.spikes->input_handle()};
  return RtcPipelineResult::apply(p,t.spikes->input_handle(),t.val,parts);
}
auto output_align(const Trial &t, std::shared_ptr<const ValSnapshot> snapshot = {},
                  std::shared_ptr<const AstScanMotionProduct> motion = {}) {
  auto views = AstScanMotionNetworkViews::admit(t.parent->scope(),
      motion ? motion : t.domain.motion->raw_product_handle(),
      {t.parent->network(0).occurrence_axis().native_timing_handle()});
  return IdentityRouteAlignContext::admit(t.parent, views, snapshot ? snapshot : t.val);
}
auto conditioned_learn(const Trial &t, const std::shared_ptr<const RtcPipelineResult> &r,
                       bool after_lowpass = false) {
  return RtcNativeSpectralEvidence::learn_conditioned(r->native_product(after_lowpass,t.val),
      t.val,{{0,"control-cadence",.008192,1e-7}},40);
}
auto explicit_donor(const Trial &t, bool available = true) {
  std::vector<RtcDonorDetectorFacts> facts;
  const auto &axis=t.parent->network(0).occurrence_axis();
  const RtcEventRange full{axis.first_native_row(),axis.past_last_native_row()};
  for(std::uint32_t d=0;d<3;++d) facts.push_back({0,d,
      t.parent->network(0).detector(d).detector_occurrence_id,"fixture-prior-APT","fixture-flxscale",
      d==0&&!available?0.:1.,full,{full},{}});
  for(std::size_t i=0;i<t.assessment->events().size();++i)
    if(t.assessment->events()[i].detector==0) return RtcDonorFillPlan::consider(
        {t.assessment,"fixture-explicit-isolated-event",RtcDonorSelectionState::accepted_isolated_event,i,{600,601}},
        RtcDonorFillFacts::bind(t.assessment,"fixture-prior-APT","fixture-flxscale",
            "fixture-explicit-stable-segments","fixture-explicit-contamination",facts),t.transient,t.val,30);
  throw std::runtime_error("fixture has no isolated event");
}
TEST(rtc_pipeline, complete_plan_rejects_missing_duplicate_foreign_or_unbound_inputs) {
  Input in; Trial t(in), other(in); auto plans=complete_plans(t);
  EXPECT_THROW(RtcPipelinePlan::consider({},t.joint->joint_handle(),31),std::invalid_argument);
  plans.pop_back(); EXPECT_THROW(RtcPipelinePlan::consider(plans,t.joint->joint_handle(),31),std::invalid_argument);
  plans=complete_plans(t);plans[1]=plans[0];
  EXPECT_THROW(RtcPipelinePlan::consider(plans,t.joint->joint_handle(),31),std::invalid_argument);
  plans=complete_plans(t);plans[1]=other.plan(false,false,{},1);
  EXPECT_THROW(RtcPipelinePlan::consider(plans,t.joint->joint_handle(),31),std::invalid_argument);
  auto p=RtcPipelinePlan::consider(complete_plans(t),t.joint->joint_handle(),31);
  const std::array parts{t.spikes->input_handle()};
  EXPECT_THROW(RtcPipelineResult::apply(p,other.spikes->input_handle(),t.val,parts),std::invalid_argument);
  EXPECT_THROW(RtcPipelineResult::apply(p,t.spikes->input_handle(),ValSnapshot::initial(t.parent),parts),std::invalid_argument);
  EXPECT_THROW(RtcPipelineResult::apply(p,t.spikes->input_handle(),t.val,{}),std::invalid_argument);
}
TEST(rtc_pipeline, conditioned_learning_measures_actual_stage_and_preserves_source_and_original) {
  Input in(6000); const double f=44./(488*.008192);
  for(Eigen::Index i=0;i<in.x.rows();++i)for(int d=0;d<3;++d){
    in.x(i,d)=std::sin(2*std::numbers::pi*f*i*.008192);
    in.r(i,d)=.2*std::cos(2*std::numbers::pi*f*i*.008192);
  }
  Trial t(in,10,RtcSpikeProtection::protected_source);
  auto p=RtcPipelinePlan::consider(complete_plans(t,{.25,.5,.25}),t.joint->joint_handle(),31);
  auto r=complete_apply(t,p);auto post_notch=conditioned_learn(t,r);auto post_lpf=conditioned_learn(t,r,true);
  ASSERT_TRUE(post_notch->spectrum(0,0,NativeReadoutCoordinate::x).available());
  const double h=.5+.5*std::cos(2*std::numbers::pi*f*.008192);
  const auto &original=t.lines->spectral_handle()->spectrum(0,0,NativeReadoutCoordinate::x);
  EXPECT_NEAR(post_notch->spectrum(0,0,NativeReadoutCoordinate::x).psd[44]/original.psd[44],h*h,2e-4);
  EXPECT_NEAR(post_lpf->spectrum(0,0,NativeReadoutCoordinate::x).psd[44]/original.psd[44],h*h*h*h,2e-4);
  EXPECT_EQ(post_notch->conditioned_handle()->columns()[0].values.get(),&r->detector_results()[0]->conditioned_native_pair());
  EXPECT_EQ(post_lpf->conditioned_handle()->columns()[0].values.get(),&r->detector_results()[0]->filtered_native_pair());
  EXPECT_NE(post_notch->use_policy(),t.lines->spectral_handle()->use_policy());
  for(const auto &window:post_notch->spectrum(0,0,NativeReadoutCoordinate::x).windows)
    EXPECT_EQ(window.source_counts[1],static_cast<std::size_t>(window.rows.past_last-window.rows.first));
  for(Eigen::Index i=0;i<in.x.rows();++i)for(int d=0;d<3;++d){
    EXPECT_DOUBLE_EQ(t.parent->network(0).value(NativeReadoutCoordinate::x,100+i,d),in.x(i,d));
    EXPECT_DOUBLE_EQ(t.parent->network(0).value(NativeReadoutCoordinate::r,100+i,d),in.r(i,d));
  }
}
TEST(rtc_pipeline, donor_exception_propagates_exact_nonzero_support_without_erasing_x_or_grid) {
  Input in;in.spike();Trial t(in,10,RtcSpikeProtection::outside_source);
  auto donor=explicit_donor(t);ASSERT_EQ(donor->cause(),RtcDonorFillCause::ready);
  auto p=RtcPipelinePlan::consider(complete_plans(t,{0,1,0},{donor}),t.joint->joint_handle(),31);
  auto r=complete_apply(t,p);const auto &target=r->detector_results()[0];
  EXPECT_TRUE(target->representative_replaced(600));EXPECT_FALSE(target->representative_replaced(602));
  for(auto row:{598,599,600,601,602}){
    EXPECT_TRUE(target->coordinate_stage_available(NativeReadoutCoordinate::x,row,true));
    EXPECT_EQ(target->coordinate_stage_available(NativeReadoutCoordinate::r,row,true),row==598||row==602);
    EXPECT_EQ(target->replacement_influence(row,true),row>=599&&row<=601);
  }
  EXPECT_TRUE(std::binary_search(target->output_native_rows().begin(),target->output_native_rows().end(),600));
  EXPECT_TRUE(std::isfinite(target->filtered_native_pair()(500,0)));
  EXPECT_TRUE(std::isnan(target->filtered_native_pair()(500,1)));
  auto spectral=conditioned_learn(t,r,true);std::size_t touched=0,replaced=0;
  for(const auto &window:spectral->spectrum(0,0,NativeReadoutCoordinate::x).windows){
    touched+=window.replacement_influenced_samples;replaced+=window.representative_replacements;
  }
  EXPECT_GT(touched,0);EXPECT_GT(replaced,0);
  EXPECT_EQ(spectral->conditioned_handle()->columns()[0].source->donor_results()[0]->plan_handle().get(),donor.get());
  EXPECT_DOUBLE_EQ(t.parent->network(0).value(NativeReadoutCoordinate::x,600,0),in.x(500,0));
  EXPECT_FALSE(RtcConditionedNativeProduct::independent_measurements);
}
TEST(rtc_pipeline, failed_donor_remains_unavailable_through_both_finite_stages) {
  Input in;in.spike();Trial t(in,10,RtcSpikeProtection::outside_source);auto donor=explicit_donor(t,false);
  ASSERT_NE(donor->cause(),RtcDonorFillCause::ready);
  auto r=complete_apply(t,RtcPipelinePlan::consider(complete_plans(t,{.25,.5,.25},{donor}),t.joint->joint_handle(),31));
  const auto &out=r->detector_results()[0];
  for(auto row:{598,599,600,601,602})for(auto c:{NativeReadoutCoordinate::x,NativeReadoutCoordinate::r})
    EXPECT_FALSE(out->coordinate_stage_available(c,row,true));
  EXPECT_TRUE(out->coordinate_stage_available(NativeReadoutCoordinate::x,597,true));
  EXPECT_FALSE(out->representative_replaced(600));
  EXPECT_TRUE(out->requires_representative_exclusion(600));
  EXPECT_TRUE(out->unrepaired_influence(598,true));
  EXPECT_FALSE(out->replacement_influence(598,true));
  EXPECT_TRUE(std::binary_search(out->output_native_rows().begin(),out->output_native_rows().end(),600));
}
TEST(rtc_pipeline, relearning_then_reconsidering_replays_original_instead_of_accumulating_filters) {
  Input in(6000);Trial t(in);
  auto first=complete_apply(t,RtcPipelinePlan::consider(complete_plans(t,{.25,.5,.25}),t.joint->joint_handle(),31));
  auto spectral=conditioned_learn(t,first,true);
  auto joint=RtcSpectralTransientConsideration::consider(spectral,t.val,t.review,t.val,41);
  auto evidence=RtcPipelineReassessment::consider(first,joint,42);
  auto next=RtcPipelinePlan::reconsider(evidence,complete_plans(t),43);
  auto second=complete_apply(t,next);auto direct=complete_apply(t,RtcPipelinePlan::consider(complete_plans(t),t.joint->joint_handle(),44));
  for(std::size_t d=0;d<3;++d){
    const auto &a=second->detector_results()[d];const auto &b=direct->detector_results()[d];
    EXPECT_EQ(a->output_native_rows(),b->output_native_rows());EXPECT_EQ(a->causes(),b->causes());
    for(auto row:a->output_native_rows())for(int c=0;c<2;++c)
      EXPECT_DOUBLE_EQ(a->filtered_native_pair()(row-100,c),b->filtered_native_pair()(row-100,c));
  }
  EXPECT_EQ(next->reassessment_handle()->previous_handle().get(),first.get());
  auto other_realization=complete_apply(t,first->plan_handle());
  EXPECT_THROW(RtcPipelineReassessment::consider(other_realization,joint,50),std::invalid_argument);
  EXPECT_THROW(RtcPipelinePlan::reconsider(evidence,complete_plans(t),31),std::invalid_argument);
  EXPECT_THROW(RtcPipelineReassessment::consider(first,t.joint->joint_handle(),50),std::invalid_argument);
  EXPECT_FALSE(RtcPipelineReassessment::classification_authorized);
  EXPECT_FALSE(RtcPipelineReassessment::stopping_rule_selected);
}
TEST(rtc_pipeline, later_snapshot_is_a_new_exact_evidence_binding_and_cannot_rebind_old_evidence) {
  Input in;Trial t(in);auto out=complete_apply(t,RtcPipelinePlan::consider(complete_plans(t),t.joint->joint_handle(),31));
  auto product=out->native_product(false,t.val);
  ValDeltaBuilder builder{t.val,{ValProducer::rtc,44}};
  builder.propose(t.val->address(0,100,0),ValFactCode{1},ValFactState{1},ValFactCause{1});
  auto later=ValSnapshot::commit(builder.freeze());auto later_product=out->native_product(false,later);
  EXPECT_NE(product->identities()[0].get(),later_product->identities()[0].get());
  EXPECT_EQ(product->snapshot_handle()->generation().value,0);
  EXPECT_EQ(later_product->snapshot_handle()->generation().value,1);
  EXPECT_THROW(RtcNativeSpectralEvidence::learn_conditioned(product,later,{{0,"fixture",.008192,1e-7}},50),std::invalid_argument);
  EXPECT_THROW(out->native_product(false,ValSnapshot::initial(t.parent)),std::invalid_argument);
  auto learned=RtcNativeSpectralEvidence::learn_conditioned(later_product,later,{{0,"fixture",.008192,1e-7}},51);
  auto considered=RtcSpectralTransientConsideration::consider(learned,later,t.review,t.val,52);
  auto later_review=RtcPipelineReassessment::consider(out,considered,53);
  EXPECT_THROW(RtcPipelinePlan::reconsider(later_review,complete_plans(t),54),StaleRtcValGeneration);
}
TEST(rtc_pipeline, declared_gaps_do_not_join_native_time_or_manufacture_spectral_support) {
  Input in(1600);
  for(std::size_t i=700;i<900;++i){in.xs[i*3]=NativeReadoutCoordinateState::measured(true,false,true,true);in.rs[i*3]=in.xs[i*3];}
  Trial t(in);auto out=complete_apply(t,RtcPipelinePlan::consider(complete_plans(t,{.25,.5,.25}),t.joint->joint_handle(),31));
  auto learned=conditioned_learn(t,out,true);
  for(const auto &w:learned->spectrum(0,0,NativeReadoutCoordinate::x).windows)
    EXPECT_TRUE(w.rows.past_last<=800||w.rows.first>=1000);
  EXPECT_EQ(out->native_product(true,t.val)->columns()[0].values->rows(),1600);
  Input short_in(300);Trial short_t(short_in);
  auto short_out=complete_apply(short_t,RtcPipelinePlan::consider(complete_plans(short_t),short_t.joint->joint_handle(),31));
  EXPECT_FALSE(conditioned_learn(short_t,short_out)->spectrum(0,0,NativeReadoutCoordinate::x).available());
}

TEST(rtc_pipeline, unexpected_nonfinite_conditioned_payload_is_a_run_failure_not_silent_sample_removal) {
  for(double fault:{NAN,INFINITY}) {
    Input in(1600);Trial t(in);
    auto result=complete_apply(t,RtcPipelinePlan::consider(complete_plans(t),t.joint->joint_handle(),31));
    auto product=result->native_product(false,t.val);
    // Test-only storage corruption after the producer established availability.
    // Production exposes no mutation API; always restore the actual allocation.
    struct Fault {
      double &cell;double saved;
      Fault(const RtcConditionedNativeProduct::Column &c,double v)
          :cell(const_cast<Eigen::Matrix<double,Eigen::Dynamic,2>&>(*c.values)(500,0)),saved(cell){cell=v;}
      ~Fault(){cell=saved;}
    } injected{product->columns()[0],fault};
    auto learned=RtcNativeSpectralEvidence::learn_conditioned(product,t.val,{{0,"fixture",.008192,1e-7}},40);
    const auto &x=learned->spectrum(0,0,NativeReadoutCoordinate::x);
    EXPECT_FALSE(x.available());EXPECT_EQ(x.cause,RtcSpectralCause::input_consistency_failure);
    EXPECT_EQ(x.runs[0].unexpected_nonfinite_samples,1);EXPECT_TRUE(x.psd.empty());
    EXPECT_TRUE(learned->spectrum(0,0,NativeReadoutCoordinate::r).available());
    EXPECT_TRUE(learned->spectrum(0,1,NativeReadoutCoordinate::x).available());
  }
}
TEST(rtc_pipeline, frozen_complete_plan_source_pair_has_identical_support_and_diagonal_response) {
  Input in(1600);Trial t(in);
  auto p=RtcPipelinePlan::consider(complete_plans(t,{.25,.5,.25}),t.joint->joint_handle(),31);
  auto plain=complete_apply(t,p);std::vector<RtcRecoveryInjection> injections;
  for(const auto &detector:p->detector_plans()) {
    RtcRecoveryInjection inj;inj.plan=detector;inj.identity="fixture-paired-gaussian";
    inj.delta.resize(1600,2);
    for(int i=0;i<1600;++i){const double u=(i-700)/15.;inj.delta(i,0)=2*std::exp(-u*u/2);inj.delta(i,1)=0;}
    injections.push_back(std::move(inj));
  }
  const std::array parts{t.spikes->input_handle()};
  auto injected=RtcPipelineResult::apply(p,t.spikes->input_handle(),t.val,parts,injections);
  const std::array<double,5> kernel{1./16,4./16,6./16,4./16,1./16};
  for(int d=0;d<3;++d){
    const auto &a=plain->detector_results()[d];const auto &b=injected->detector_results()[d];
    EXPECT_EQ(a->causes(),b->causes());EXPECT_EQ(a->output_native_rows(),b->output_native_rows());
    for(auto row:a->output_native_rows()){
      const auto local=row-100;double expected=0;
      for(int j=0;j<5;++j)expected+=kernel[j]*injections[d].delta(local+j-2,0);
      EXPECT_NEAR(b->filtered_native_pair()(local,0)-a->filtered_native_pair()(local,0),expected,5e-14);
      EXPECT_DOUBLE_EQ(b->filtered_native_pair()(local,1),a->filtered_native_pair()(local,1));
    }
  }
  injections[0].plan=p->detector_plans()[1];
  EXPECT_THROW(RtcPipelineResult::apply(p,t.spikes->input_handle(),t.val,parts,injections),std::invalid_argument);
}

TEST(rtc_pipeline, donor_replay_is_partition_invariant_and_retains_exact_stage_owners) {
  Input in;in.spike();Trial t(in,10,RtcSpikeProtection::outside_source);
  auto p=RtcPipelinePlan::consider(complete_plans(t,{.25,.5,.25},{explicit_donor(t)}),t.joint->joint_handle(),31);
  auto a=complete_apply(t,p);
  std::vector<std::shared_ptr<const NativePairedReadoutView>> parts{
      NativePairedReadoutView::admit(t.parent,{{0,100,600}}),
      NativePairedReadoutView::admit(t.parent,{{0,600,601}}),
      NativePairedReadoutView::admit(t.parent,{{0,601,1200}})};
  auto b=RtcPipelineResult::apply(p,t.spikes->input_handle(),t.val,parts);
  const auto x=a->native_product(true,t.val),y=b->native_product(true,t.val);
  for(std::size_t d=0;d<3;++d){
    EXPECT_EQ(x->columns()[d].state,y->columns()[d].state);
    EXPECT_EQ(a->detector_results()[d]->output_native_rows(),b->detector_results()[d]->output_native_rows());
    for(std::size_t i=0;i<x->columns()[d].state.size();++i)for(int c=0;c<2;++c)
      if(x->columns()[d].state[i]&(1U<<c))EXPECT_DOUBLE_EQ((*x->columns()[d].values)(i,c),(*y->columns()[d].values)(i,c));
  }
  auto sx=conditioned_learn(t,a,true),sy=conditioned_learn(t,b,true);
  for(std::size_t i=0;i<sx->spectra().size();++i)EXPECT_EQ(sx->spectra()[i].psd,sy->spectra()[i].psd);
  std::reverse(parts.begin(),parts.end());
  EXPECT_THROW(RtcPipelineResult::apply(p,t.spikes->input_handle(),t.val,parts),std::invalid_argument);
}

TEST(rtc_pipeline, finite_support_limit_includes_donor_background_not_only_filter_taps) {
  Input in(6000);in.spike();Trial t(in,10,RtcSpikeProtection::outside_source);
  auto donor=explicit_donor(t);ASSERT_EQ(donor->cause(),RtcDonorFillCause::ready);
  std::vector<double> wide(1001,1./1001);
  auto plain=t.plan(false,false,wide);EXPECT_TRUE(plain->finite_five_second_footprint());
  auto with_donor=t.plan(false,false,wide,0,{donor});EXPECT_FALSE(with_donor->finite_five_second_footprint());
  EXPECT_THROW(RtcPipelinePlan::consider({with_donor,t.plan(false,false,{},1),t.plan(false,false,{},2)},
      t.joint->joint_handle(),31),std::invalid_argument);
}
TEST(rtc_pipeline, donor_background_cannot_bypass_a_resolved_pair_invalid_boundary) {
  Input in;in.spike();
  // The original x background remains fit-eligible, while paired processing
  // must exclude this occurrence because r is invalid. The old composition
  // let changes in x349 alter the retained reconstructed x600 through the fit.
  in.rs[249*3]=NativeReadoutCoordinateState::measured(true,false,true,true);
  Trial t(in,10,RtcSpikeProtection::outside_source);
  auto donor=explicit_donor(t);ASSERT_EQ(donor->cause(),RtcDonorFillCause::ready);
  auto plain=t.plan();EXPECT_EQ(plain->input_causes()[249],RtcNotchRecoveryCause::producer_invalid);
  EXPECT_THROW(t.plan(false,false,{},0,{donor}),std::invalid_argument);
}
TEST(rtc_pipeline, complete_plan_cannot_reuse_a_rejected_donors_original_median) {
  Input in;in.spike();Trial t(in,10,RtcSpikeProtection::outside_source);
  auto donor=explicit_donor(t);ASSERT_EQ(donor->cause(),RtcDonorFillCause::ready);
  auto plans=complete_plans(t,{}, {donor});plans[1]=t.plan(false,true,{},1);
  EXPECT_THROW(RtcPipelinePlan::consider(plans,t.joint->joint_handle(),31),std::invalid_argument);
  plans=complete_plans(t,{}, {donor});
  auto restricted=plans[1]->domain();restricted.speed_ceiling_arcsec_per_sec=5;
  plans[1]=RtcNotchRecoveryPlan::consider(plans[1]->assessment_handle(),t.transient,t.val,restricted,32);
  EXPECT_EQ(plans[1]->input_causes()[500],RtcNotchRecoveryCause::motion_outside_domain);
  EXPECT_THROW(RtcPipelinePlan::consider(plans,t.joint->joint_handle(),33),std::invalid_argument);
}
TEST(rtc_pipeline, donor_background_cannot_bridge_a_new_ast_speed_boundary) {
  Input in;in.spike();Trial t(in,10,RtcSpikeProtection::outside_source);
  auto donor=explicit_donor(t);ASSERT_EQ(donor->cause(),RtcDonorFillCause::ready);
  auto times=Eigen::VectorXd::LinSpaced(5000,999,1098.98);
  Eigen::VectorXd ra(times.size()),dec=Eigen::VectorXd::Zero(times.size());
  for(Eigen::Index i=0;i<times.size();++i){
    const double elapsed=times[i]-999;
    ra[i]=(.5*std::min(elapsed,3.5)+10*std::max(0.,elapsed-3.5))*std::numbers::pi/(180*3600);
  }
  AstScanMotionSourceMetadata metadata{AstScanMotionProducerKind::real_toltec,
      "Science","Lissajous",1,2000,0,50,
      AstScanMotionFieldRegistry::source_ra_act_source_dec_act_j2000_radians,"fixture-speed-boundary"};
  auto source=AstScanMotionSource::admit(t.parent->scope(),t.parent->scope(),0,metadata,times,ra,dec);
  t.domain.motion=AstScanMotionNetworkView::admit(build_ast_scan_motion_product(source,{1,2,3,4}),
      t.parent->network(0).occurrence_axis().native_timing_handle());
  auto plain=t.plan();
  EXPECT_EQ(plain->input_causes()[249],RtcNotchRecoveryCause::below_minimum_speed);
  EXPECT_EQ(plain->input_causes()[500],RtcNotchRecoveryCause::retained);
  EXPECT_THROW(t.plan(false,false,{},0,{donor}),std::invalid_argument);
}
TEST(rtc_pipeline, unadmitted_selected_support_is_not_a_realized_replacement) {
  Input in;in.spike();Trial t(in,.5,RtcSpikeProtection::outside_source);
  t.domain.speed_support=RtcSpeedSupportTreatment::comparison_reject_both;
  auto donor=explicit_donor(t);ASSERT_EQ(donor->cause(),RtcDonorFillCause::ready);
  // Standalone donor selection remains evidence; the numerical recovery did
  // not use it because the entire target run fails the AST speed admission.
  auto result=t.apply(t.plan(false,false,{},0,{donor}));
  EXPECT_TRUE(result->donor_results()[0]->filled());
  EXPECT_FALSE(result->representative_replaced(600));
  EXPECT_TRUE(result->requires_representative_exclusion(600));
  EXPECT_FALSE(result->replacement_influence(600,false));
  EXPECT_TRUE(std::isnan(result->conditioned_native_pair()(500,0)));
}

namespace caller = citlali::rtc_multidetector_tool;
YAML::Node explicit_review(const Trial &t) {
  YAML::Node n;
  n["schema"]="rtc-reviewed-selection-v1";n["learning_binding"]="exact-controlled-Learn";
  n["VAL_generation"]=0;n["approved"]=true;n["authority"]="controlled-injected-isolated-spike";
  n["stable_support_authority"]="controlled-injection-truth";
  n["contamination_authority"]="controlled-complete-contamination";
  const auto &axis=t.parent->network(0).occurrence_axis();
  for(int d=0;d<3;++d){
    YAML::Node r;r["channel"]=d;r["occurrence"]=t.parent->network(0).detector(d).detector_occurrence_id;
    r["stable_segments"]=YAML::Load("[["+std::to_string(axis.first_native_row())+","+std::to_string(axis.past_last_native_row())+"]]");
    r["contaminated"]=YAML::Node(YAML::NodeType::Sequence);n["detectors"].push_back(r);
  }
  const auto event=t.event_at(500);YAML::Node e;e["event"]=event;e["channel"]=0;
  e["seed_earlier_row"]=t.spikes->candidates()[t.assessment->events()[event].seed].earlier_row;
  e["disposition"]="accepted_isolated_event";e["affected"]=YAML::Load("[600,601]");
  n["events"].push_back(e);
  return n;
}
auto bind_review(const Trial &t,const YAML::Node &n,std::array<double,3> factors={1.,1.,1.}) {
  return caller::read_review(n,"exact-controlled-Learn",t.assessment,
      std::array{0,1,2},factors,0,"sha256:controlled-prior-APT");
}
TEST(rtc_multidetector_caller, no_mask_authority_is_scoped_not_a_missing_metadata_fallback) {
  EXPECT_NO_THROW(caller::require_no_mask_scope(NativeObservationScope{152390,0,2},std::string(caller::no_mask_authority)));
  EXPECT_THROW(caller::require_no_mask_scope(NativeObservationScope{152391,0,2},std::string(caller::no_mask_authority)),std::invalid_argument);
  EXPECT_THROW(caller::require_no_mask_scope(NativeObservationScope{152390,1,2},std::string(caller::no_mask_authority)),std::invalid_argument);
  EXPECT_THROW(caller::require_no_mask_scope(NativeObservationScope{152390,0,3},std::string(caller::no_mask_authority)),std::invalid_argument);
  EXPECT_THROW(caller::require_no_mask_scope(NativeObservationScope{152390,0,2},"unknown"),std::invalid_argument);
}
TEST(rtc_multidetector_caller, point_no_mask_requires_its_own_owner_selection) {
  const std::string point(caller::point_no_mask_authority),science(caller::no_mask_authority);
  EXPECT_NO_THROW(caller::require_no_mask_scope(NativeObservationScope{152389,0,2},point));
  EXPECT_THROW(caller::require_no_mask_scope(NativeObservationScope{152389,0,2},science),std::invalid_argument);
  EXPECT_THROW(caller::require_no_mask_scope(NativeObservationScope{152390,0,2},point),std::invalid_argument);
  EXPECT_THROW(caller::require_no_mask_scope(NativeObservationScope{152389,1,2},point),std::invalid_argument);
  EXPECT_THROW(caller::require_no_mask_scope(NativeObservationScope{152389,0,1},point),std::invalid_argument);
  EXPECT_THROW(caller::require_no_mask_scope(NativeObservationScope{152391,0,2},point),std::invalid_argument);
  EXPECT_THROW(caller::require_no_mask_scope(NativeObservationScope{152389,0,2},""),std::invalid_argument);
}
TEST(rtc_multidetector_caller, explicit_review_connects_factors_donors_and_complete_apply) {
  Input in;in.spike();Trial t(in,10,RtcSpikeProtection::outside_source);
  const auto selected=bind_review(t,explicit_review(t));
  ASSERT_EQ(selected.events.size(),1);
  auto d=RtcDonorFillPlan::consider(selected.events[0],selected.facts,t.transient,t.val,50);
  ASSERT_EQ(d->cause(),RtcDonorFillCause::ready);
  auto plans=complete_plans(t,{}, {d});
  auto p=RtcPipelinePlan::consider(plans,t.joint->joint_handle(),60);
  auto r=complete_apply(t,p);
  EXPECT_TRUE(r->detector_results()[0]->representative_replaced(600));
  EXPECT_TRUE(r->detector_results()[0]->requires_representative_exclusion(600));
  EXPECT_FALSE(r->detector_results()[0]->coordinate_stage_available(NativeReadoutCoordinate::r,600,true));
  EXPECT_DOUBLE_EQ(t.parent->network(0).value(NativeReadoutCoordinate::x,600,0),in.x(500,0));
  for(int donor=1;donor<3;++donor){
    EXPECT_FALSE(r->detector_results()[donor]->representative_replaced(600));
    EXPECT_TRUE(r->detector_results()[donor]->coordinate_stage_available(NativeReadoutCoordinate::r,600,true));
  }
  EXPECT_EQ(selected.facts->find(0,1)->prior_flxscale,1.);
  EXPECT_EQ(selected.facts->evidence_handle().get(),t.assessment.get());
}
TEST(rtc_multidetector_caller, unapproved_stale_or_foreign_review_cannot_authorize_apply) {
  Input in;in.spike();Trial t(in,10,RtcSpikeProtection::outside_source);
  auto n=explicit_review(t);n["approved"]=false;EXPECT_THROW(bind_review(t,n),std::invalid_argument);
  n=explicit_review(t);n["learning_binding"]="another-Learn";EXPECT_THROW(bind_review(t,n),std::invalid_argument);
  n=explicit_review(t);n["VAL_generation"]=1;EXPECT_THROW(bind_review(t,n),std::invalid_argument);
  n=explicit_review(t);n["authority"]="";EXPECT_THROW(bind_review(t,n),std::invalid_argument);
  n=explicit_review(t);n["detectors"][1]["occurrence"]="another-occurrence";EXPECT_THROW(bind_review(t,n),std::invalid_argument);
  n=explicit_review(t);n["detectors"][1]["channel"]=2;EXPECT_THROW(bind_review(t,n),std::invalid_argument);
}
TEST(rtc_multidetector_caller, candidates_and_event_ordinals_are_not_acceptance) {
  Input in;in.spike();Trial t(in,10,RtcSpikeProtection::outside_source);
  auto n=explicit_review(t);n["events"][0]["disposition"]="recovered_candidate";
  EXPECT_THROW(bind_review(t,n),std::invalid_argument);
  n=explicit_review(t);n["events"][0]["seed_earlier_row"]=123;EXPECT_THROW(bind_review(t,n),std::invalid_argument);
  n=explicit_review(t);n["events"].push_back(YAML::Clone(n["events"][0]));EXPECT_THROW(bind_review(t,n),std::invalid_argument);
  n=explicit_review(t);n["events"][0]["channel"]=1;EXPECT_THROW(bind_review(t,n),std::invalid_argument);
  n=explicit_review(t);n["events"]=YAML::Node(YAML::NodeType::Sequence);
  EXPECT_TRUE(bind_review(t,n).events.empty());
}
TEST(rtc_multidetector_caller, missing_stable_support_and_factor_stay_unavailable) {
  Input in;in.spike();Trial t(in,10,RtcSpikeProtection::outside_source);
  auto n=explicit_review(t);n["detectors"][0].remove("stable_segments");
  EXPECT_THROW(bind_review(t,n),std::invalid_argument);
  n=explicit_review(t);n["detectors"][0]["stable_segments"]=YAML::Node(YAML::NodeType::Sequence);
  auto selection=bind_review(t,n);
  EXPECT_EQ(RtcDonorFillPlan::consider(selection.events[0],selection.facts,t.transient,t.val,50)->cause(),RtcDonorFillCause::boundary_unavailable);
  n=explicit_review(t);selection=bind_review(t,n,{NAN,1.,1.});
  EXPECT_FALSE(selection.facts->find(0,0)->prior_flxscale.has_value());
  EXPECT_EQ(RtcDonorFillPlan::consider(selection.events[0],selection.facts,t.transient,t.val,50)->cause(),RtcDonorFillCause::target_transfer_unavailable);
}
TEST(rtc_multidetector_caller, actual_static_factor_ratio_and_contamination_reach_donor_owner) {
  Input in;in.spike();Trial t(in,10,RtcSpikeProtection::outside_source);
  auto n=explicit_review(t);auto selection=bind_review(t,n,{2.,4.,4.});
  auto d=RtcDonorFillPlan::consider(selection.events[0],selection.facts,t.transient,t.val,50);
  ASSERT_EQ(d->cause(),RtcDonorFillCause::ready);
  ASSERT_FALSE(d->medians().empty());const auto &m=d->medians().front();
  EXPECT_DOUBLE_EQ(m.value,(t.parent->network(0).value(NativeReadoutCoordinate::x,m.row,1)+
                           t.parent->network(0).value(NativeReadoutCoordinate::x,m.row,2)));
  n["detectors"][1]["contaminated"]=YAML::Load("[[599,602]]");
  n["detectors"][2]["contaminated"]=YAML::Load("[[599,602]]");selection=bind_review(t,n);
  EXPECT_EQ(RtcDonorFillPlan::consider(selection.events[0],selection.facts,t.transient,t.val,50)->cause(),RtcDonorFillCause::no_usable_donor);
}
TEST(rtc_multidetector_caller, scan_binding_is_explicit_native_support_not_acquisition_scan_number) {
  Input in;in.spike();Trial t(in,10,RtcSpikeProtection::outside_source);
  auto n=explicit_review(t);EXPECT_FALSE(bind_review(t,n).scans);
  n["existing_scans"]=YAML::Load("{state: unavailable, processing_generation: fake}");
  EXPECT_THROW(bind_review(t,n),std::invalid_argument);
  n["existing_scans"]=YAML::Load("{state: conservative_native_support_bound, processing_generation: fixture-scans, native_relation_authority: fixture-exact-native, timing_uncertainty_authority: fixture-exact-timing, support: [{scan: 77, rows: [100,1200]}]}");
  auto selection=bind_review(t,n);ASSERT_TRUE(selection.scans);ASSERT_EQ(selection.scans->supports().size(),1);
  EXPECT_EQ(selection.scans->supports()[0].scan,77);
  EXPECT_EQ(selection.scans->parent_handle().get(),t.parent.get());
}

TEST(rtc_treatment_outcome, identity_stage_is_exact_on_same_windows_and_keeps_source) {
  Input in(6000); Trial t(in,10,RtcSpikeProtection::protected_source);
  auto p=RtcPipelinePlan::consider(complete_plans(t),t.joint->joint_handle(),31);
  auto result=complete_apply(t,p);auto conditioned=conditioned_learn(t,result);
  auto e=RtcTreatmentOutcomeEvidence::learn(t.lines->spectral_handle(),conditioned,41);
  for(const auto &r:e->records()) {
    ASSERT_TRUE(r.available());EXPECT_EQ(r.original_matched.psd,r.conditioned_matched.psd);
    EXPECT_EQ(r.window_union_samples,r.common_eligible_samples);
    EXPECT_LE(r.window_union_seconds,6000*.008192+1e-8);
    for(const auto &w:r.conditioned_matched.windows)EXPECT_EQ(w.source_counts[1],w.rows.past_last-w.rows.first);
  }
  EXPECT_FALSE(e->classification_authorized);EXPECT_FALSE(e->stopping_rule_selected);
  EXPECT_FALSE(e->independent_noise_estimate);
  EXPECT_EQ(e->original_handle(),t.lines->spectral_handle());
}
TEST(rtc_treatment_outcome, approved_short_conditioned_windows_keep_fixed_grid_and_original_policy) {
  Input in(1500);
  for(int row:{489,979,1469}) {
    in.xs[row*3]=NativeReadoutCoordinateState::measured(true,false,true,true);
    in.rs[row*3]=NativeReadoutCoordinateState::measured(true,false,true,true);
  }
  Trial t(in);auto original=t.lines->spectral_handle();
  ASSERT_TRUE(original->spectrum(0,0,NativeReadoutCoordinate::x).available());
  const auto saved=original->spectrum(0,0,NativeReadoutCoordinate::x).psd;
  auto p=RtcPipelinePlan::consider(complete_plans(t),t.joint->joint_handle(),31);
  auto result=complete_apply(t,p);auto product=result->native_product(true,t.val);
  auto old=conditioned_learn(t,result,true);
  ASSERT_EQ(old->spectrum(0,0,NativeReadoutCoordinate::x).cause,RtcSpectralCause::fixed_grid_unavailable);
  auto padded=RtcNativeSpectralEvidence::learn_conditioned(product,t.val,{{0,"control-cadence",.008192,1e-7}},42,
      RtcConditionedSpectralGrid::padded_short_stretches);
  ASSERT_EQ(padded->network(0).frequency_hz,old->network(0).frequency_hz);
  auto comparison=RtcTreatmentOutcomeEvidence::learn(original,padded,43);
  for(auto coordinate:{NativeReadoutCoordinate::x,NativeReadoutCoordinate::r}) {
    const auto &a=padded->spectrum(0,0,coordinate);ASSERT_TRUE(a.available());
    ASSERT_EQ(a.windows.size(),3);EXPECT_EQ(a.psd.size(),245);
    const auto &b=comparison->record(0,0,coordinate);ASSERT_TRUE(b.available());
    ASSERT_EQ(b.original_matched.windows.size(),b.conditioned_matched.windows.size());
    for(std::size_t i=0;i<a.windows.size();++i) {
      const auto &win=a.windows[i];EXPECT_GT(win.padded_samples,0);EXPECT_GE(win.rows.past_last-win.rows.first,244);
      for(int excluded:{589,1079,1569})EXPECT_TRUE(win.rows.past_last<=excluded || win.rows.first>excluded);
      EXPECT_EQ(b.original_matched.windows[i].rows,b.conditioned_matched.windows[i].rows);
    }
  }
  EXPECT_EQ(saved,original->spectrum(0,0,NativeReadoutCoordinate::x).psd);
  EXPECT_EQ(original->grid_policy(),RtcConditionedSpectralGrid::require_full_stretch);
  EXPECT_EQ(old->spectrum(0,1,NativeReadoutCoordinate::x).psd,padded->spectrum(0,1,NativeReadoutCoordinate::x).psd);
  // The profile cannot synthesize a diagnostic for an empty output detector.
  auto plans=complete_plans(t);plans[0]=t.plan(false,true,{},0);
  auto rejected=complete_apply(t,RtcPipelinePlan::consider(plans,t.joint->joint_handle(),44));
  auto empty=RtcNativeSpectralEvidence::learn_conditioned(rejected->native_product(true,t.val),t.val,{{0,"control-cadence",.008192,1e-7}},45,
      RtcConditionedSpectralGrid::padded_short_stretches);
  EXPECT_FALSE(empty->spectrum(0,0,NativeReadoutCoordinate::x).available());
  EXPECT_TRUE(empty->spectrum(0,0,NativeReadoutCoordinate::x).psd.empty());
}
TEST(rtc_treatment_outcome, padded_profile_preserves_minimum_duration_and_window_count) {
  for(bool too_short:{false,true}) {
    Input in(too_short?1500:489);
    if(too_short)for(int row=239;row<1500;row+=240) {
      in.xs[row*3]=NativeReadoutCoordinateState::measured(true,false,true,true);
      in.rs[row*3]=NativeReadoutCoordinateState::measured(true,false,true,true);
    }
    Trial t(in);auto result=complete_apply(t,RtcPipelinePlan::consider(complete_plans(t),t.joint->joint_handle(),31));
    auto padded=RtcNativeSpectralEvidence::learn_conditioned(result->native_product(true,t.val),t.val,
        {{0,"control-cadence",.008192,1e-7}},42,RtcConditionedSpectralGrid::padded_short_stretches);
    const auto &s=padded->spectrum(0,0,NativeReadoutCoordinate::x);
    EXPECT_EQ(s.cause,RtcSpectralCause::insufficient_windows);EXPECT_TRUE(s.psd.empty());
    EXPECT_EQ(s.windows.size(),too_short?0:1);
  }
}
TEST(rtc_treatment_outcome, analytic_line_power_uses_matched_footprints_and_preserves_inputs) {
  Input in(6000);const double f=44./(488*.008192);
  for(Eigen::Index i=0;i<in.x.rows();++i)for(int d=0;d<3;++d) {
    in.x(i,d)=std::sin(2*std::numbers::pi*f*i*.008192);
    in.r(i,d)=.2*std::cos(2*std::numbers::pi*f*i*.008192);
  }
  Trial t(in);auto p=RtcPipelinePlan::consider(complete_plans(t,{.25,.5,.25}),t.joint->joint_handle(),31);
  auto result=complete_apply(t,p);auto original=t.lines->spectral_handle();const auto before=original->spectra()[0].psd;
  auto e=RtcTreatmentOutcomeEvidence::learn(original,conditioned_learn(t,result,true),41);
  const double h=.5+.5*std::cos(2*std::numbers::pi*f*.008192);
  auto band=e->band(0,0,NativeReadoutCoordinate::x,43,46);
  ASSERT_TRUE(band.conditioned_over_original);EXPECT_NEAR(*band.conditioned_over_original,std::pow(h,4),1e-10);
  EXPECT_LT(e->records()[0].common_eligible_samples,e->records()[0].original_eligible_samples);
  EXPECT_EQ(before,original->spectra()[0].psd);
  for(Eigen::Index i=0;i<in.x.rows();++i)for(int d=0;d<3;++d) {
    EXPECT_EQ(t.parent->network(0).value(NativeReadoutCoordinate::x,100+i,d),in.x(i,d));
    EXPECT_EQ(t.parent->network(0).value(NativeReadoutCoordinate::r,100+i,d),in.r(i,d));
  }
}
TEST(rtc_treatment_outcome, unequal_masks_gaps_and_window_overlap_keep_exact_native_support) {
  Input in(6000);
  in.x(1000,0)=NAN;in.xs[3000]=NativeReadoutCoordinateState::measured(true,false,true,false);
  for(std::size_t i=3000;i<in.times.size();++i){in.times[i]+=.5;in.counters[i]+=30;}
  Trial t(in);auto p=RtcPipelinePlan::consider(complete_plans(t),t.joint->joint_handle(),31);
  auto result=complete_apply(t,p);auto e=RtcTreatmentOutcomeEvidence::learn(t.lines->spectral_handle(),conditioned_learn(t,result,true),41);
  const auto &r=e->record(0,0,NativeReadoutCoordinate::x);ASSERT_TRUE(r.available());
  EXPECT_LT(r.common_eligible_samples,r.original_eligible_samples);
  std::size_t overlapped=0;
  for(std::size_t i=0;i<r.original_matched.windows.size();++i) {
    const auto &a=r.original_matched.windows[i],&b=r.conditioned_matched.windows[i];
    EXPECT_EQ(a.rows.first,b.rows.first);EXPECT_EQ(a.rows.past_last,b.rows.past_last);
    EXPECT_TRUE(a.rows.past_last<=1100||a.rows.first>1100);
    EXPECT_TRUE(a.rows.past_last<=3100||a.rows.first>=3100);
    overlapped+=a.rows.past_last-a.rows.first;
  }
  EXPECT_GT(overlapped,r.window_union_samples);
  for(auto span:r.window_union)EXPECT_TRUE(span.past_last<=3100||span.first>=3100);
  EXPECT_EQ(r.original_matched.runs[0].unexpected_nonfinite_samples,0);
}
TEST(rtc_treatment_outcome, unexpected_nonfinite_outside_shared_support_is_not_hidden) {
  for(auto grid:{RtcConditionedSpectralGrid::require_full_stretch,RtcConditionedSpectralGrid::padded_short_stretches}) {
  Input in(6000);Trial t(in);auto p=RtcPipelinePlan::consider(complete_plans(t),t.joint->joint_handle(),31);
  auto result=complete_apply(t,p);auto conditioned=RtcNativeSpectralEvidence::learn_conditioned(result->native_product(true,t.val),t.val,{{0,"control-cadence",.008192,1e-7}},40,grid);
  // First row is outside the finite filtered footprint, but was admitted raw.
  auto *cell=const_cast<double*>(t.parent->network(0).values(NativeReadoutCoordinate::x).data());
  const double saved=*cell;*cell=NAN;
  auto e=RtcTreatmentOutcomeEvidence::learn(t.lines->spectral_handle(),conditioned,41);*cell=saved;
  const auto &r=e->record(0,0,NativeReadoutCoordinate::x);
  EXPECT_FALSE(r.available());EXPECT_EQ(r.original_matched.cause,RtcSpectralCause::input_consistency_failure);
  EXPECT_EQ(r.original_matched.runs[0].first_unexpected_nonfinite,100);
  EXPECT_TRUE(e->record(0,0,NativeReadoutCoordinate::r).available());
  }
}
TEST(rtc_treatment_outcome, unavailable_support_is_not_zero_residual_power) {
  Input in(6000);Trial t(in);
  auto plans=complete_plans(t);plans[0]=t.plan(false,true,{},0);
  auto p=RtcPipelinePlan::consider(plans,t.joint->joint_handle(),31);auto result=complete_apply(t,p);
  auto e=RtcTreatmentOutcomeEvidence::learn(t.lines->spectral_handle(),conditioned_learn(t,result,true),41);
  EXPECT_FALSE(e->record(0,0,NativeReadoutCoordinate::x).available());
  EXPECT_FALSE(e->band(0,0,NativeReadoutCoordinate::x,1,10).conditioned_over_original);
  const auto &r=e->record(0,1,NativeReadoutCoordinate::x);ASSERT_TRUE(r.available());
  EXPECT_GT(r.power.original,0);EXPECT_GT(r.power.conditioned,0);
  EXPECT_THROW(e->band(0,1,NativeReadoutCoordinate::x,10,1),std::invalid_argument);
}
TEST(rtc_treatment_outcome, donor_history_and_local_r_unavailability_survive_comparison) {
  Input in(6000);in.spike();Trial t(in,10,RtcSpikeProtection::outside_source);auto donor=explicit_donor(t);
  auto p=RtcPipelinePlan::consider(complete_plans(t,{}, {donor}),t.joint->joint_handle(),31);
  auto result=complete_apply(t,p);auto e=RtcTreatmentOutcomeEvidence::learn(t.lines->spectral_handle(),conditioned_learn(t,result,true),41);
  const auto &x=e->record(0,0,NativeReadoutCoordinate::x),&r=e->record(0,0,NativeReadoutCoordinate::r);
  ASSERT_TRUE(x.available());ASSERT_TRUE(r.available());
  EXPECT_GT(x.common_eligible_samples,r.common_eligible_samples);
  std::size_t replaced=0,influenced=0;
  for(const auto &w:x.conditioned_matched.windows){replaced+=w.representative_replacements;influenced+=w.replacement_influenced_samples;}
  EXPECT_GT(replaced,0);EXPECT_GT(influenced,0);
  for(const auto &w:r.conditioned_matched.windows)EXPECT_TRUE(w.rows.past_last<=599||w.rows.first>=602);
  EXPECT_TRUE(result->detector_results()[0]->requires_representative_exclusion(600));
}
TEST(rtc_treatment_outcome, reassessment_rejects_foreign_apply_stage_and_cadence_binding) {
  Input in(6000);Trial t(in),other(in);auto p=RtcPipelinePlan::consider(complete_plans(t),t.joint->joint_handle(),31);
  auto result=complete_apply(t,p);auto conditioned=conditioned_learn(t,result),later=conditioned_learn(t,result,true);
  auto e=RtcTreatmentOutcomeEvidence::learn(t.lines->spectral_handle(),conditioned,41);
  auto considered=RtcSpectralTransientConsideration::consider(conditioned,t.val,t.review,t.val,42);
  auto c=RtcPipelineReassessment::consider(result,considered,43,e);EXPECT_EQ(c->outcome_handle(),e);
  auto other_stage=RtcTreatmentOutcomeEvidence::learn(t.lines->spectral_handle(),later,44);
  EXPECT_THROW(RtcPipelineReassessment::consider(result,considered,45,other_stage),std::invalid_argument);
  EXPECT_THROW(RtcTreatmentOutcomeEvidence::learn(other.lines->spectral_handle(),conditioned,46),std::invalid_argument);
  EXPECT_THROW(RtcTreatmentOutcomeEvidence::learn(t.lines->spectral_handle(),conditioned,0),std::invalid_argument);
  auto wrong=RtcNativeSpectralEvidence::learn_conditioned(result->native_product(false,t.val),t.val,{{0,"other-cadence",.008192,1e-7}},40);
  EXPECT_THROW(RtcTreatmentOutcomeEvidence::learn(t.lines->spectral_handle(),wrong,47),std::invalid_argument);
  auto other_apply=complete_apply(t,p);EXPECT_THROW(RtcPipelineReassessment::consider(other_apply,considered,48,e),std::invalid_argument);
}


TEST(rtc_treatment_outcome, too_few_shared_windows_is_unavailable_not_suppression) {
  Input in(490);Trial t(in);
  auto p=RtcPipelinePlan::consider(complete_plans(t),t.joint->joint_handle(),31);
  auto result=complete_apply(t,p);auto conditioned=conditioned_learn(t,result,true);
  auto e=RtcTreatmentOutcomeEvidence::learn(t.lines->spectral_handle(),conditioned,41);
  const auto &r=e->record(0,0,NativeReadoutCoordinate::x);
  EXPECT_FALSE(r.available());EXPECT_FALSE(r.power.conditioned_over_original);
  EXPECT_LT(r.conditioned_matched.windows.size(),2);
}
TEST(rtc_treatment_outcome, later_VAL_is_explicit_and_cannot_rebind_original_or_select_old_plan) {
  Input in(6000);Trial t(in);auto p=RtcPipelinePlan::consider(complete_plans(t),t.joint->joint_handle(),31);
  auto result=complete_apply(t,p);
  ValDeltaBuilder b{t.val,{ValProducer::rtc,44}};
  b.propose(t.val->address(0,100,0),ValFactCode{1},ValFactState{1},ValFactCause{1});
  auto later=ValSnapshot::commit(b.freeze());auto product=result->native_product(true,later);
  auto spectral=RtcNativeSpectralEvidence::learn_conditioned(product,later,{{0,"control-cadence",.008192,1e-7}},45);
  auto e=RtcTreatmentOutcomeEvidence::learn(t.lines->spectral_handle(),spectral,46);
  EXPECT_EQ(e->original_handle()->network(0).input->snapshot_handle(),t.val);
  EXPECT_EQ(e->conditioned_handle()->network(0).input->snapshot_handle(),later);
  EXPECT_THROW(RtcNativeSpectralEvidence::learn_conditioned(product,t.val,{{0,"control-cadence",.008192,1e-7}},45),std::invalid_argument);
  auto considered=RtcSpectralTransientConsideration::consider(spectral,later,t.review,t.val,47);
  auto reassess=RtcPipelineReassessment::consider(result,considered,48,e);
  EXPECT_THROW(RtcPipelinePlan::reconsider(reassess,complete_plans(t),49),StaleRtcValGeneration);
}

auto decision_evidence(const Trial &t,const std::shared_ptr<const RtcPipelineResult> &r,
                       std::uint64_t base=40,bool lowpass=true,bool matched=true,
                       std::shared_ptr<const ValSnapshot> snapshot={}) {
  if(!snapshot)snapshot=t.val;
  auto spectral=RtcNativeSpectralEvidence::learn_conditioned(r->native_product(lowpass,snapshot),snapshot,
      {{0,"control-cadence",.008192,1e-7}},base);
  auto joint=RtcSpectralTransientConsideration::consider(spectral,snapshot,t.review,t.val,base+1);
  auto outcome=matched ? RtcTreatmentOutcomeEvidence::learn(t.lines->spectral_handle(),spectral,base+2) : nullptr;
  return RtcPipelineReassessment::consider(r,joint,base+3,outcome);
}
RtcPipelineSelection retain_selection(std::shared_ptr<const RtcPipelineReassessment> e) {
  return {std::move(e),RtcPipelineSelectionIntent::retain_development_candidate,
    "explicit-test-authority", "bounded-development-replay", "retain the explicitly frozen fixture for inspection",{},0};
}
auto advance_trial(const Trial &t,std::shared_ptr<const RtcPipelineResult> current,
                   std::shared_ptr<const RtcPipelineDecision> d) {
  const std::array parts{t.spikes->input_handle()};
  return RtcPipelineResult::advance(current,d,t.spikes->input_handle(),t.val,parts);
}
TEST(rtc_reassessment_decision, authorized_retain_keeps_exact_candidate_without_qualification) {
  Input in(6000);Trial t(in);
  auto current=complete_apply(t,RtcPipelinePlan::consider(complete_plans(t),t.joint->joint_handle(),31));
  auto e=decision_evidence(t,current);auto selection=retain_selection(e);
  auto d=RtcPipelineDecision::consider(e,t.val,selection,44);
  auto step=advance_trial(t,current,d);
  EXPECT_EQ(d->disposition(),RtcPipelineDisposition::retain);EXPECT_EQ(d->selected_plan(),current->plan_handle());
  EXPECT_EQ(step.candidate,current);EXPECT_FALSE(step.revision_executed);
  EXPECT_EQ(d->qualification,RtcPipelineQualification::unresolved);EXPECT_FALSE(d->scientifically_qualified);
  EXPECT_FALSE(d->downstream_admission_authorized);EXPECT_FALSE(d->production_authorized);EXPECT_FALSE(d->stopping_rule_selected);
  EXPECT_EQ(d->selection()->positive_rationale,selection.positive_rationale);
  selection.authority="mutated caller request";EXPECT_EQ(d->selection()->authority,"explicit-test-authority");
  std::cout<<"decision_trace retain plan=31 next_apply=false qualification=unresolved authority=explicit-test-authority\n";
}
TEST(rtc_reassessment_decision, prescribed_revision_executes_complete_plan_afresh_and_differs_from_cumulative) {
  Input in(6000);const double f=44./(488*.008192);
  for(Eigen::Index i=0;i<in.x.rows();++i)for(int c=0;c<3;++c){
    in.x(i,c)=std::sin(2*std::numbers::pi*f*i*.008192);
    in.r(i,c)=.2*std::cos(2*std::numbers::pi*f*i*.008192);
  }
  Trial t(in);auto first=complete_apply(t,RtcPipelinePlan::consider(complete_plans(t,{.25,.5,.25}),t.joint->joint_handle(),31));
  auto e=decision_evidence(t,first);auto selection=retain_selection(e);
  selection.intent=RtcPipelineSelectionIntent::prescribed_finite_revision;
  selection.positive_rationale="test-only prescribed lowpass-only complete alternative; no optimization";
  selection.complete_revision=complete_plans(t);selection.next_attempt=45;
  auto d=RtcPipelineDecision::consider(e,t.val,selection,44);auto step=advance_trial(t,first,d);
  ASSERT_TRUE(step.revision_executed);EXPECT_EQ(d->disposition(),RtcPipelineDisposition::revise);
  auto direct=complete_apply(t,RtcPipelinePlan::consider(complete_plans(t),t.joint->joint_handle(),46));
  double cumulative_difference=0;
  for(std::size_t detector=0;detector<3;++detector){
    const auto &actual=*step.candidate->detector_results()[detector],&expected=*direct->detector_results()[detector];
    EXPECT_EQ(actual.output_native_rows(),expected.output_native_rows());EXPECT_EQ(actual.causes(),expected.causes());
    for(Eigen::Index row=0;row<in.x.rows();++row)for(int c=0;c<2;++c)
      EXPECT_EQ(std::bit_cast<std::uint64_t>(actual.filtered_native_pair()(row,c)),std::bit_cast<std::uint64_t>(expected.filtered_native_pair()(row,c)));
    const auto &prior=first->detector_results()[detector]->filtered_native_pair();
    for(auto row:actual.output_native_rows()){
      const auto i=row-100;
      if(i>10&&i+10<in.x.rows())for(int c=0;c<2;++c){
        const double wrong=.25*prior(i-1,c)+.5*prior(i,c)+.25*prior(i+1,c);
        if(std::isfinite(wrong))cumulative_difference=std::max(cumulative_difference,std::abs(actual.filtered_native_pair()(i,c)-wrong));
      }
    }
  }
  EXPECT_GT(cumulative_difference,.05);EXPECT_EQ(step.candidate->plan_handle()->input_handle(),first->plan_handle()->input_handle());
  EXPECT_EQ(step.candidate->plan_handle()->reassessment_handle(),e);EXPECT_FALSE(d->scientifically_qualified);
  std::cout<<"decision_trace revise plan=31->45 direct_original=bitwise_equal cumulative_max_difference="<<cumulative_difference<<" qualification=unresolved\n";
}
TEST(rtc_reassessment_decision, missing_authority_rationale_and_required_qualification_never_pass) {
  Input in(6000);Trial t(in);auto current=complete_apply(t,RtcPipelinePlan::consider(complete_plans(t),t.joint->joint_handle(),31));
  auto e=decision_evidence(t,current);
  for(int which=0;which<4;++which){
    std::optional<RtcPipelineSelection> selection=retain_selection(e);
    if(which==0)selection.reset();else if(which==1)selection->authority.clear();
    else if(which==2)selection->positive_rationale.clear();else selection->intent=RtcPipelineSelectionIntent::require_scientific_qualification;
    auto d=RtcPipelineDecision::consider(e,t.val,selection,44);auto step=advance_trial(t,current,d);
    EXPECT_EQ(d->disposition(),RtcPipelineDisposition::unavailable);EXPECT_FALSE(d->selected_plan());
    EXPECT_EQ(d->cause(),which==3?RtcPipelineDecisionCause::qualification_unavailable:RtcPipelineDecisionCause::missing_authority);
    EXPECT_EQ(step.candidate,current);EXPECT_FALSE(step.revision_executed);EXPECT_FALSE(d->scientifically_qualified);
  }
  std::cout<<"decision_trace unavailable reason=residual-line-acceptance-policy-unselected candidate_preserved=true next_apply=false\n";
}
TEST(rtc_reassessment_decision, missing_or_insufficient_outcome_names_affected_scope_and_preserves_product) {
  for(bool missing:{false,true}){
    Input in(missing?6000:490);Trial t(in);auto current=complete_apply(t,RtcPipelinePlan::consider(complete_plans(t),t.joint->joint_handle(),31));
    auto e=decision_evidence(t,current,40,true,!missing);
    auto d=RtcPipelineDecision::consider(e,t.val,retain_selection(e),44);auto step=advance_trial(t,current,d);
    EXPECT_EQ(d->disposition(),RtcPipelineDisposition::unavailable);ASSERT_FALSE(d->issues().empty());
    EXPECT_EQ(d->cause(),missing?RtcPipelineDecisionCause::missing_outcome:RtcPipelineDecisionCause::unavailable_outcome);
    EXPECT_EQ(d->issues()[0].scope.has_value(),!missing);EXPECT_EQ(step.candidate,current);EXPECT_FALSE(step.revision_executed);
  }
}
TEST(rtc_reassessment_decision, foreign_stage_apply_parent_and_stale_attempt_are_rejected) {
  Input in(6000);Trial t(in),foreign(in);auto plan=RtcPipelinePlan::consider(complete_plans(t),t.joint->joint_handle(),31);
  auto current=complete_apply(t,plan);auto e=decision_evidence(t,current),other_stage=decision_evidence(t,current,50,false);
  auto choice=retain_selection(e);
  EXPECT_THROW(RtcPipelineDecision::consider(other_stage,t.val,choice,54),std::invalid_argument);
  EXPECT_THROW(RtcPipelineDecision::consider(e,t.val,choice,43),std::invalid_argument);
  auto d=RtcPipelineDecision::consider(e,t.val,choice,44);const std::array parts{t.spikes->input_handle()};
  EXPECT_THROW(RtcPipelineResult::advance(complete_apply(t,plan),d,t.spikes->input_handle(),t.val,parts),std::invalid_argument);
  EXPECT_THROW(RtcPipelineResult::advance(current,d,foreign.spikes->input_handle(),t.val,parts),std::invalid_argument);
  auto wrong=RtcNativeSpectralEvidence::learn_conditioned(current->native_product(true,t.val),t.val,{{0,"foreign-cadence",.008192,1e-7}},50);
  EXPECT_THROW(RtcTreatmentOutcomeEvidence::learn(t.lines->spectral_handle(),wrong,51),std::invalid_argument);
}
TEST(rtc_reassessment_decision, changed_VAL_invalidates_old_decision_and_later_bound_evidence_cannot_select_old_plan) {
  Input in(6000);Trial t(in);auto current=complete_apply(t,RtcPipelinePlan::consider(complete_plans(t),t.joint->joint_handle(),31));
  auto e=decision_evidence(t,current);ValDeltaBuilder builder{t.val,{ValProducer::rtc,60}};
  builder.propose(t.val->address(0,100,0),ValFactCode{1},ValFactState{1},ValFactCause{1});auto later=ValSnapshot::commit(builder.freeze());
  EXPECT_THROW(RtcPipelineDecision::consider(e,later,retain_selection(e),44),StaleRtcValGeneration);
  auto d=RtcPipelineDecision::consider(e,t.val,retain_selection(e),44);const std::array parts{t.spikes->input_handle()};
  EXPECT_THROW(RtcPipelineResult::advance(current,d,t.spikes->input_handle(),later,parts),std::invalid_argument);
  auto later_e=decision_evidence(t,current,60,true,true,later);
  EXPECT_THROW(RtcPipelineDecision::consider(later_e,later,retain_selection(later_e),64),StaleRtcValGeneration);
}
TEST(rtc_reassessment_decision, no_op_repeated_plan_and_second_revision_terminate_without_false_success) {
  Input in(6000);Trial t(in);auto first=complete_apply(t,RtcPipelinePlan::consider(complete_plans(t,{.25,.5,.25}),t.joint->joint_handle(),31));
  auto e=decision_evidence(t,first);auto selection=retain_selection(e);
  selection.intent=RtcPipelineSelectionIntent::prescribed_finite_revision;selection.next_attempt=45;
  selection.complete_revision=complete_plans(t,{.25,.5,.25}); // new objects/ids, same execution
  auto noop=RtcPipelineDecision::consider(e,t.val,selection,44);
  EXPECT_EQ(noop->cause(),RtcPipelineDecisionCause::no_op_revision);EXPECT_FALSE(advance_trial(t,first,noop).revision_executed);
  selection.complete_revision=complete_plans(t);
  auto revised=advance_trial(t,first,RtcPipelineDecision::consider(e,t.val,selection,44));ASSERT_TRUE(revised.revision_executed);
  auto after=decision_evidence(t,revised.candidate,60);selection=retain_selection(after);
  selection.intent=RtcPipelineSelectionIntent::prescribed_finite_revision;selection.next_attempt=65;
  for(bool repeat:{true,false}){
    selection.complete_revision=complete_plans(t,repeat?std::vector<double>{.25,.5,.25}:std::vector<double>{.2,.6,.2});
    auto d=RtcPipelineDecision::consider(after,t.val,selection,64);auto step=advance_trial(t,revised.candidate,d);
    EXPECT_EQ(d->cause(),repeat?RtcPipelineDecisionCause::repeated_plan:RtcPipelineDecisionCause::revision_budget_exhausted);
    EXPECT_EQ(d->disposition(),RtcPipelineDisposition::unavailable);EXPECT_EQ(step.candidate,revised.candidate);
    EXPECT_FALSE(step.revision_executed);EXPECT_FALSE(d->scientifically_qualified);
  }
  selection.complete_revision=complete_plans(t,{1});
  auto identity=RtcPipelineDecision::consider(after,t.val,selection,64);
  EXPECT_EQ(identity->cause(),RtcPipelineDecisionCause::no_op_revision);
  // Exhausted revision budget does not prevent an explicitly authorized retain.
  auto retained=RtcPipelineDecision::consider(after,t.val,retain_selection(after),64);
  EXPECT_EQ(retained->disposition(),RtcPipelineDisposition::retain);
}
TEST(rtc_reassessment_decision, partial_plan_or_unapproved_control_change_cannot_be_revised) {
  Input in(6000);Trial t(in);auto current=complete_apply(t,RtcPipelinePlan::consider(complete_plans(t),t.joint->joint_handle(),31));
  auto e=decision_evidence(t,current);auto s=retain_selection(e);s.intent=RtcPipelineSelectionIntent::prescribed_finite_revision;s.next_attempt=45;
  s.complete_revision=complete_plans(t,{.25,.5,.25});s.complete_revision.pop_back();
  EXPECT_THROW(RtcPipelineDecision::consider(e,t.val,s,44),std::invalid_argument);
  s.complete_revision=complete_plans(t,{.25,.5,.25});s.complete_revision[0]=t.plan(false,true,{},0);
  EXPECT_THROW(RtcPipelineDecision::consider(e,t.val,s,44),std::invalid_argument);
  s.complete_revision=complete_plans(t,{.25,.5,.25});
  auto spec=s.complete_revision[0]->assessment_handle()->candidate_handle()->specification();
  spec.science_domain=RtcTransferScienceDomain{"unapproved-response-context",RtcOpticalArray::a2000,10};
  s.complete_revision[0]=RtcNotchRecoveryPlan::consider(RtcLineTransferAssessment::consider(
      RtcLineTransferCandidate::bind(t.lines,0,0,spec),t.joint,t.val,50),t.transient,t.val,t.domain,51);
  EXPECT_THROW(RtcPipelineDecision::consider(e,t.val,s,44),std::invalid_argument);
}
TEST(rtc_reassessment_decision, retained_donor_support_keeps_original_r_absence_and_history) {
  Input in(6000);in.spike();Trial t(in,10,RtcSpikeProtection::outside_source);auto donor=explicit_donor(t);
  auto first=complete_apply(t,RtcPipelinePlan::consider(complete_plans(t,{}, {donor}),t.joint->joint_handle(),31));
  auto e=decision_evidence(t,first);auto d=RtcPipelineDecision::consider(e,t.val,retain_selection(e),44);
  auto step=advance_trial(t,first,d);ASSERT_EQ(d->disposition(),RtcPipelineDisposition::retain);
  EXPECT_EQ(step.candidate,first);
  EXPECT_TRUE(step.candidate->detector_results()[0]->coordinate_stage_available(NativeReadoutCoordinate::x,599,true));
  EXPECT_FALSE(step.candidate->detector_results()[0]->coordinate_stage_available(NativeReadoutCoordinate::r,599,true));
  EXPECT_TRUE(step.candidate->detector_results()[0]->replacement_influence(599,true));
  EXPECT_TRUE(step.candidate->detector_results()[0]->requires_representative_exclusion(600));
}


TEST(rtc_reassessment_decision, diagnostic_overlay_is_preserved_but_not_silently_replayed_as_original) {
  Input in(6000);Trial t(in);auto plan=RtcPipelinePlan::consider(complete_plans(t),t.joint->joint_handle(),31);
  std::vector<RtcRecoveryInjection> overlays;
  for(const auto &p:plan->detector_plans()) {
    RtcRecoveryInjection overlay{p,"diagnostic-overlay",Eigen::Matrix<double,Eigen::Dynamic,2>::Zero(6000,2)};
    overlay.delta(700,0)=.01;overlays.push_back(std::move(overlay));
  }
  const std::array parts{t.spikes->input_handle()};
  auto current=RtcPipelineResult::apply(plan,t.spikes->input_handle(),t.val,parts,overlays);
  auto e=decision_evidence(t,current);auto d=RtcPipelineDecision::consider(e,t.val,retain_selection(e),44);
  EXPECT_EQ(d->cause(),RtcPipelineDecisionCause::diagnostic_overlay_unbound);
  auto step=advance_trial(t,current,d);EXPECT_EQ(step.candidate,current);EXPECT_FALSE(step.revision_executed);
}
} // namespace

namespace {
auto resolved_factors(const Trial &t) {
  std::vector<RtcDonorDetectorFacts> out;
  for(std::uint32_t d=0;d<3;++d){
    RtcDonorDetectorFacts f;f.network=0;f.detector=d;
    f.detector_occurrence_id=t.parent->network(0).detector(d).detector_occurrence_id;
    f.factor_identity="known-prior";f.factor_convention="same-units";f.prior_flxscale=1.;
    f.factor_support={100,1200};out.push_back(f);
  }
  return out;
}
auto resolve_events(const Trial &t, bool truth=false) {
  std::optional<RtcDeclaredContaminant> model;
  if(truth)model=RtcDeclaredContaminant{t.parent,0,0,{600,601},"retained-unmodified-fixture","paired-additive-contaminant"};
  return RtcEventTreatmentDecision::consider(t.review,t.transient,resolved_factors(t),
    "known-prior","same-units",{},t.val,2000,model);
}
auto decision_plan(const Trial &t,std::shared_ptr<const RtcEventTreatmentDecision> d,bool continuity) {
  std::vector<std::shared_ptr<const RtcDonorFillPlan>> donors;
  if(continuity)for(const auto &r:d->records())if(r.donor && r.donor->cause()==RtcDonorFillCause::ready)donors.push_back(r.donor);
  auto base=t.plan();
  return RtcNotchRecoveryPlan::consider(base->assessment_handle(),t.transient,t.val,t.domain,3000,
    std::move(donors),std::move(d),continuity);
}
TEST(rtc_event_treatment, recovered_natural_candidate_is_unavailable_not_accepted) {
  Input in;in.spike();Trial t(in,10,RtcSpikeProtection::outside_source);
  auto d=resolve_events(t);ASSERT_EQ(d->records().size(),t.assessment->events().size());
  const auto &r=d->records()[t.event_at(500)];
  EXPECT_EQ(r.disposition,RtcEventTreatmentClass::isolated_admission_unavailable);
  EXPECT_TRUE(r.proposed_isolation_prerequisites);EXPECT_FALSE(r.donor);
  auto result=t.apply(decision_plan(t,d,true));
  EXPECT_EQ(result->causes().at(500),RtcNotchRecoveryCause::event_policy_unavailable);
  EXPECT_FALSE(result->representative_replaced(600));
  EXPECT_FALSE(result->coordinate_stage_available(NativeReadoutCoordinate::x,599,true));
  EXPECT_TRUE(result->coordinate_stage_available(NativeReadoutCoordinate::x,500,true));
}
TEST(rtc_event_treatment, indexed_intervals_equal_record_scan_for_every_detector_and_boundary) {
  Input in;in.spike();in.paired_identity="declared-contaminant:known-test-copy";
  in.x(700,1)+=40;in.r(700,1)+=25;
  Trial t(in,10,RtcSpikeProtection::outside_source);
  for(bool truth:{false,true}) {
    auto decision=resolve_events(t,truth);
    for(std::uint32_t d=0;d<3;++d)for(auto row=99;row<=1200;++row) {
      bool pending=false,accepted=false,ready=false;
      for(const auto &record:decision->records())if(record.network==0 && record.detector==d) {
        auto inside=[&](auto r){return r.present() && row>=r.first && row<r.past_last;};
        pending|=inside(record.operation_unavailable);
        accepted|=record.disposition==RtcEventTreatmentClass::accepted_declared_contaminant && inside(record.affected);
        ready|=record.donor && record.donor->cause()==RtcDonorFillCause::ready && inside(record.affected);
      }
      EXPECT_EQ(decision->pending(0,d,row),pending);
      EXPECT_EQ(decision->accepted_support(0,d,row),accepted);
      EXPECT_EQ(decision->donor_ready(0,d,row),ready);
      EXPECT_FALSE(decision->pending(1,d,row));
    }
  }
}
TEST(rtc_event_treatment, declared_pair_disturbance_exercises_genuine_exclusion_and_donor_paths) {
  Input in;in.spike();in.paired_identity="declared-contaminant:known-test-copy";
  Trial t(in,10,RtcSpikeProtection::outside_source);auto d=resolve_events(t,true);
  const auto &r=d->records()[t.event_at(500)];
  ASSERT_EQ(r.disposition,RtcEventTreatmentClass::accepted_declared_contaminant);
  ASSERT_TRUE(r.donor);ASSERT_EQ(r.donor->cause(),RtcDonorFillCause::ready);
  auto control=t.apply(decision_plan(t,d,false)),donor=t.apply(decision_plan(t,d,true));
  EXPECT_EQ(control->causes().at(500),RtcNotchRecoveryCause::accepted_event_excluded);
  EXPECT_FALSE(control->representative_replaced(600));
  EXPECT_TRUE(control->requires_representative_exclusion(600));
  EXPECT_TRUE(donor->representative_replaced(600));EXPECT_TRUE(donor->requires_representative_exclusion(600));
  EXPECT_TRUE(donor->coordinate_stage_available(NativeReadoutCoordinate::x,600,true));
  EXPECT_FALSE(donor->coordinate_stage_available(NativeReadoutCoordinate::r,600,true));
  EXPECT_TRUE(donor->replacement_influence(599,true));
  EXPECT_FALSE(donor->requires_representative_exclusion(599));
  EXPECT_FALSE(control->coordinate_stage_available(NativeReadoutCoordinate::x,599,true));
  EXPECT_DOUBLE_EQ(t.parent->network(0).value(NativeReadoutCoordinate::x,600,0),in.x(500,0));
}
TEST(rtc_event_treatment, shared_or_protected_disturbance_is_not_admitted_by_test_truth) {
  Input in;in.spike();in.paired_identity="declared-contaminant:shared";
  in.x(500,1)+=40;in.r(500,1)+=25;
  Trial shared(in,10,RtcSpikeProtection::outside_source);auto d=resolve_events(shared,true);
  for(const auto &r:d->records())EXPECT_FALSE(r.donor);
  Trial protected_t(in,10,RtcSpikeProtection::protected_source);d=resolve_events(protected_t,true);
  for(const auto &r:d->records())EXPECT_FALSE(r.donor);
}
TEST(rtc_event_treatment, undeclared_parent_and_manual_support_are_refused) {
  Input in;in.spike();Trial t(in,10,RtcSpikeProtection::outside_source);
  EXPECT_THROW(resolve_events(t,true),std::invalid_argument);
  auto f=resolved_factors(t);f[0].stable_segments={{100,1200}};
  EXPECT_THROW(RtcEventTreatmentDecision::consider(t.review,t.transient,f,"known-prior","same-units",{},t.val,2000),std::invalid_argument);
}
TEST(rtc_event_treatment, later_excluded_fit_support_cannot_supply_continuity) {
  Input in;in.spike();in.paired_identity="declared-contaminant:known-test-copy";
  Trial t(in,10,RtcSpikeProtection::outside_source);
  RtcDeclaredContaminant truth{t.parent,0,0,{600,601},"reference","model"};
  auto d=RtcEventTreatmentDecision::consider(t.review,t.transient,resolved_factors(t),"prior","same-units",{{0,{{400,401}}}},t.val,2000,truth);
  ASSERT_TRUE(d->records()[t.event_at(500)].donor);
  EXPECT_NE(d->records()[t.event_at(500)].donor->cause(),RtcDonorFillCause::ready);
  auto out=t.apply(decision_plan(t,d,true));EXPECT_FALSE(out->representative_replaced(600));
  EXPECT_EQ(out->causes()[500],RtcNotchRecoveryCause::accepted_event_excluded);
}
TEST(processing_scan_native, exact_offset_support_and_missing_slots_do_not_compact_native_time) {
  Input in;auto parent=in.freeze();Eigen::VectorXd common(5);
  std::vector<NativeSlotAssociation> associations;
  for(int i=0;i<5;++i){common[i]=in.times[i+10];associations.push_back({110+i});}
  Eigen::Matrix<Eigen::Index,Eigen::Dynamic,Eigen::Dynamic> scans(4,1);scans<<1,3,0,4;
  auto out=project_processing_scans_to_native(parent,0,common,associations,scans,.004096,"existing-generation","existing-relation");
  ASSERT_EQ(out.scans[0].science_native.size(),1);EXPECT_EQ(out.scans[0].science_native[0].first,111);
  EXPECT_EQ(out.scans[0].science_native[0].past_last,114);
  associations[2]=NativeSlotAssociation{};
  out=project_processing_scans_to_native(parent,0,common,associations,scans,.004096,"existing-generation","existing-relation");
  EXPECT_EQ(out.scans[0].unmapped_science_slots,1);EXPECT_EQ(out.scans[0].science_native.size(),2);
  associations[2]={110};
  EXPECT_THROW(project_processing_scans_to_native(parent,0,common,associations,scans,.004096,"g","r"),std::invalid_argument);
  associations[2]={112};common[2]+=.01;
  EXPECT_THROW(project_processing_scans_to_native(parent,0,common,associations,scans,.004096,"g","r"),std::invalid_argument);
}
}

namespace {
TEST(rtc_event_treatment, unavailable_paired_donor_support_remains_an_exclusion) {
  Input in;in.spike();in.paired_identity="declared-contaminant:missing-paired-donors";
  for(int d=1;d<3;++d)in.rs[500*3+d]=NativeReadoutCoordinateState::measured(true,false,true,true);
  Trial t(in,10,RtcSpikeProtection::outside_source);auto decision=resolve_events(t,true);
  const auto &r=decision->records()[t.event_at(500)];
  ASSERT_TRUE(r.donor);EXPECT_EQ(r.donor->cause(),RtcDonorFillCause::no_usable_donor);
  auto result=t.apply(decision_plan(t,decision,true));
  EXPECT_FALSE(result->representative_replaced(600));
  EXPECT_EQ(result->causes()[500],RtcNotchRecoveryCause::accepted_event_excluded);
}
TEST(rtc_event_treatment, decided_ready_donor_cannot_be_omitted_from_continuity_arm) {
  Input in;in.spike();in.paired_identity="declared-contaminant:exact-decision";
  Trial t(in,10,RtcSpikeProtection::outside_source);auto decision=resolve_events(t,true);
  EXPECT_THROW(RtcNotchRecoveryPlan::consider(t.plan()->assessment_handle(),t.transient,t.val,t.domain,3000,{},decision,true),std::invalid_argument);
}
TEST(rtc_window_support, fragmented_coordinate_excludes_one_pair_and_keeps_its_native_identity) {
  Input in(2400);
  const auto invalid=NativeReadoutCoordinateState::measured(true,false,true,true);
  for(std::size_t row=0;row<in.times.size();++row) {
    if(row%400==399) in.rs[3*row]=invalid;
    in.xs[3*row+2]=in.rs[3*row+2]=invalid;
  }
  Trial trial(in);
  auto plan=RtcPipelinePlan::consider(complete_plans(trial),trial.joint->joint_handle(),31);
  auto result=complete_apply(trial,plan);
  auto outcome=RtcTreatmentOutcomeEvidence::learn(trial.lines->spectral_handle(),conditioned_learn(trial,result,true),41);
  // Final native terminal preserves scheduled rows and both coordinates' causes.
  auto final_plans=complete_plans(trial);
  final_plans[0]=trial.plan(false,true,{},0);
  auto final=complete_apply(trial,RtcPipelinePlan::consider(final_plans,trial.joint->joint_handle(),32));
  auto reassessed=decision_evidence(trial,final);
  auto selection=retain_selection(reassessed);
  selection.outcome_requirement=RtcOutcomeRequirement::available_detector_outputs;
  EXPECT_EQ(RtcPipelineDecision::consider(reassessed,trial.val,selection,44)->disposition(),RtcPipelineDisposition::unavailable);
  selection.outcome_requirement=RtcOutcomeRequirement::frozen_window_support;
  EXPECT_EQ(RtcPipelineDecision::consider(reassessed,trial.val,selection,44)->disposition(),RtcPipelineDisposition::unavailable);
  selection.support_exclusions.emplace(std::pair{0,0u},RtcScreenedWindowExclusion::consider(*outcome,0,0,false));
  selection.support_exclusions.emplace(std::pair{0,2u},RtcScreenedWindowExclusion::consider(*outcome,0,2,true));
  auto accepted=RtcPipelineDecision::consider(reassessed,trial.val,selection,44);
  ASSERT_EQ(accepted->disposition(),RtcPipelineDisposition::retain);
  RtcPipelineTerminalSlot slot;
  auto terminal=finalize_rtc_only({45},RtcOutputGrid::prepare(final,output_align(trial)),slot,accepted);
  ASSERT_TRUE(terminal.complete());
  ASSERT_EQ(terminal.product->grid_handle()->detectors().size(),3u);
  for(auto c:{NativeReadoutCoordinate::x,NativeReadoutCoordinate::r})
    EXPECT_FALSE(final->detector_results()[0]->coordinate_stage_available(c,1000,true));
  citlali::cli::detail::RtcWindowSupportPass pass;
  pass.excluded.assign(3,false);
  YAML::Node changes(YAML::NodeType::Sequence);
  for(std::uint32_t d=0;d<3;++d) {
    const auto &identity=trial.parent->network(0).detector(d).detector_occurrence_id;
    const auto row=citlali::cli::detail::rtc_window_support_row(*outcome,0,d,100+d,identity,d!=2,
        trial.parent->network(0).occurrence_axis().contiguous_runs());
    EXPECT_EQ(row["channel"].as<int>(),100+d);
    EXPECT_EQ(row["detector_occurrence"].as<std::string>(),identity);
    constexpr std::array states{"support_excluded","retained","prior_ineligible"};
    EXPECT_EQ(row["state"].as<std::string>(),states[d]);
    pass.record(d,row,changes);
    if(d==0) {
      EXPECT_EQ(row["support"]["r"]["original"]["longest_contiguous_samples"].as<int>(),399);
      EXPECT_EQ(row["support"]["r"]["original"]["eligible_samples"].as<int>(),2394);
      EXPECT_TRUE(trial.parent->network(0).state(NativeReadoutCoordinate::x,499,d).valid());
      EXPECT_FALSE(trial.parent->network(0).state(NativeReadoutCoordinate::r,499,d).valid());
    }
  }
  pass.finish_screen(changes);
  EXPECT_FALSE(pass.continue_stable(0,{false,false,false}));
  EXPECT_FALSE(pass.final_run);
  auto entering=pass.excluded;
  YAML::Node stable(YAML::NodeType::Sequence);
  for(std::uint32_t d=0;d<3;++d)
    pass.record(d,pass.receipt["roster"][d],stable);
  pass.finish_screen(stable);
  EXPECT_THROW(pass.continue_stable(0,entering),std::logic_error);
  pass.proofs=selection.support_exclusions;
  EXPECT_THROW(pass.continue_stable(1,entering),std::logic_error);
  EXPECT_THROW(pass.continue_stable(0,{false,false,false}),std::logic_error);
  EXPECT_TRUE(pass.continue_stable(0,entering));
  EXPECT_TRUE(pass.final_run);
}
TEST(rtc_window_support, point_continues_first_stable_screen_exactly_once) {
  citlali::cli::detail::RtcWindowSupportPass pass;
  pass.excluded={false};
  YAML::Node added(YAML::NodeType::Sequence);
  YAML::Node row;row["state"]="retained";row["channel"]=18;
  pass.record(0,row,added);
  EXPECT_THROW(pass.continue_stable(0,{false}),std::logic_error);
  pass.finish_screen(added);
  EXPECT_TRUE(pass.continue_stable(0,{false}));
  EXPECT_THROW(pass.continue_stable(0,{false}),std::logic_error);
}
TEST(rtc_window_support, dependent_losses_keep_the_first_positive_proof_and_stop_when_stable) {
  citlali::cli::detail::RtcWindowSupportPass pass;
  pass.excluded.assign(3,false);
  for(std::size_t trial=0;trial<3;++trial) {
    YAML::Node added(YAML::NodeType::Sequence);
    for(std::size_t d=0;d<3;++d) {
      YAML::Node row;row["channel"]=static_cast<int>(20+d);
      row["state"]=d<=trial && d<2 ? "support_excluded" : "retained";
      row["proof_round"]=trial+1;
      pass.record(d,row,added);
    }
    pass.finish_screen(added);
    EXPECT_EQ(pass.stable,trial==2);
  }
  EXPECT_EQ(pass.receipt["roster"].size(),3);
  EXPECT_EQ(pass.receipt["roster"][0]["proof_round"].as<int>(),1);
  EXPECT_EQ(pass.receipt["roster"][1]["proof_round"].as<int>(),2);
  EXPECT_EQ(pass.receipt["screening_rounds"][2]["newly_excluded_channels"].size(),0);
}
TEST(rtc_window_support, a_forced_healthy_exclusion_cannot_mint_evidence_or_complete_the_terminal) {
  Input in(1600);Trial trial(in);
  const auto produce=[&](bool reject) {
    auto plans=complete_plans(trial);
    plans[1]=trial.plan(false,reject,{},1);
    return complete_apply(trial,RtcPipelinePlan::consider(plans,trial.joint->joint_handle(),31));
  };
  const auto original=produce(false);
  const auto healthy=decision_evidence(trial,original);
  EXPECT_THROW(RtcScreenedWindowExclusion::consider(*healthy->outcome_handle(),0,1,false),std::invalid_argument);
  EXPECT_THROW(RtcScreenedWindowExclusion::consider(*healthy->outcome_handle(),0,1,true),std::invalid_argument);
  const auto forced=produce(true);
  const auto reassessed=decision_evidence(trial,forced);
  EXPECT_THROW(RtcScreenedWindowExclusion::consider(*reassessed->outcome_handle(),0,1,false),std::invalid_argument);
  auto selection=retain_selection(reassessed);
  selection.outcome_requirement=RtcOutcomeRequirement::frozen_window_support;
  const auto decision=RtcPipelineDecision::consider(reassessed,trial.val,selection,44);
  ASSERT_EQ(decision->disposition(),RtcPipelineDisposition::unavailable);
  RtcPipelineTerminalSlot slot;
  EXPECT_FALSE(finalize_rtc_only({45},RtcOutputGrid::prepare(forced,output_align(trial)),slot,decision).complete());
}
TEST(rtc_window_support, one_real_window_is_insufficient_and_integrity_errors_stop) {
  RtcSpectralNetwork grid;grid.cadence_available=true;grid.interval_seconds=.25;
  grid.fft_samples=16;grid.hop_samples=8;grid.minimum_chunk_samples=16;grid.window_norm=1;
  for(std::size_t i=0;i<=8;++i)grid.frequency_hz.push_back(i/4.);
  RtcNativeSpectrum spectrum;spectrum.runs.push_back({{0,20},RtcSpectralRunCause::contributing,16,4});
  spectrum.centering_support.push_back({0,16});spectrum.windows.resize(1);
  EXPECT_TRUE(rtc_spectrum_support(grid,spectrum,false,20).insufficient);
  auto invalid=spectrum;invalid.runs[0].cause=RtcSpectralRunCause::arithmetic_nonfinite;
  EXPECT_THROW(rtc_spectrum_support(grid,invalid,false,20),std::runtime_error);
  invalid=spectrum;invalid.runs[0].unexpected_nonfinite_samples=1;
  EXPECT_THROW(rtc_spectrum_support(grid,invalid,false,20),std::runtime_error);
  invalid=spectrum;invalid.runs[0].declared_invalid_samples=3;
  EXPECT_THROW(rtc_spectrum_support(grid,invalid,false,20),std::runtime_error);
  grid.frequency_hz.clear();
  EXPECT_THROW(rtc_spectrum_support(grid,spectrum,false,20),std::runtime_error);
}
TEST(rtc_window_support, frozen_membership_removes_seeds_peers_and_donors_with_original_flags_preserved) {
  Input in;in.spike();Fixture trial(in);
  auto selected=trial.spikes->without_event_seeds(0,{true,false,false});
  EXPECT_EQ(selected->input_handle(),trial.spikes->input_handle());
  ASSERT_LT(selected->candidates().size(),trial.spikes->candidates().size());
  std::vector<RtcEventPeerEligibility> peers;
  for(std::uint32_t d=0;d<3;++d)
    peers.push_back({0,d,trial.parent->network(0).detector(d).detector_occurrence_id,d!=0});
  const auto roster=RtcEventPeerPopulation::admit(selected,"frozen-support-test",std::move(peers));
  const auto assessment=learn_rtc_event_assessment(selected,roster,2);
  EXPECT_FALSE(assessment->population_handle()->eligible(0,0));
  for(const auto &event:assessment->events())EXPECT_NE(event.detector,0u);
  EXPECT_DOUBLE_EQ(trial.parent->network(0).value(NativeReadoutCoordinate::x,600,0),in.x(500,0));
  EXPECT_TRUE(trial.parent->network(0).state(NativeReadoutCoordinate::x,600,0).valid());
  EXPECT_THROW(trial.spikes->without_event_seeds(0,{true}),std::invalid_argument);
  // Leave the target active and retire one of its otherwise eligible donors.
  Trial survivor(in,10,RtcSpikeProtection::outside_source,{},std::nullopt,{false,true,false});
  const auto donor=explicit_donor(survivor);
  ASSERT_EQ(donor->cause(),RtcDonorFillCause::ready);
  ASSERT_FALSE(donor->medians().empty());
  for(const auto &sample:donor->medians())
    EXPECT_EQ(sample.eligible,(std::vector<std::uint32_t>{2}));

}
TEST(rtc_disturbance_exclusion, distinct_events_and_segments_and_specific_failure_are_required) {
  RtcDisturbanceFacts f;f.numerical_output=f.original_available=f.fragmented_pair=true;
  f.event_scans={{1,0},{1,1}};EXPECT_FALSE(rtc_repeated_disturbance_rejection(f));
  f.event_scans={{1,0},{2,0}};EXPECT_FALSE(rtc_repeated_disturbance_rejection(f));
  f.event_scans={{1,0},{2,1}};EXPECT_TRUE(rtc_repeated_disturbance_rejection(f));
  f.input_failure=true;EXPECT_FALSE(rtc_repeated_disturbance_rejection(f));f.input_failure=false;
  f.original_available=false;EXPECT_FALSE(rtc_repeated_disturbance_rejection(f));f.original_available=true;
  f.numerical_output=false;EXPECT_FALSE(rtc_repeated_disturbance_rejection(f));f.numerical_output=true;
  f.fragmented_pair=false;EXPECT_FALSE(rtc_repeated_disturbance_rejection(f));
}
TEST(rtc_disturbance_exclusion, frozen_exclusion_removes_pair_preserves_other_detectors_and_completes) {
  Input in(5000);in.step(1000);in.step(3000,-4,3);
  in.xs[4500*3]=in.rs[4500*3]=NativeReadoutCoordinateState::measured(true,false,true,true);
  Trial t(in,10,RtcSpikeProtection::outside_source,
      {{0,{0,100,1600}},{1,{0,1600,2200}},{2,{0,2200,4000}},{3,{0,4000,5100}}});
  std::vector<double> finite(307,0);finite[153]=1;
  auto p=RtcPipelinePlan::consider(complete_plans(t,finite),t.joint->joint_handle(),31);
  auto initial=complete_apply(t,p);auto spectrum=conditioned_learn(t,initial,true);
  auto outcome=RtcTreatmentOutcomeEvidence::learn(t.lines->spectral_handle(),spectrum,41);
  auto policy=RtcDisturbanceExclusionPlan::consider(initial,outcome,t.transient->jump_plan_handle());
  ASSERT_TRUE(policy->has_drops());ASSERT_TRUE(policy->records()[0].dropped);
  EXPECT_FALSE(policy->records()[1].dropped);EXPECT_FALSE(policy->records()[2].dropped);
  auto final=complete_apply(t,policy->replacement_plan(20000));
  for(int i=100;i<5100;++i)for(auto c:{NativeReadoutCoordinate::x,NativeReadoutCoordinate::r}) {
    EXPECT_FALSE(final->detector_results()[0]->coordinate_stage_available(c,i,true));
    for(int d:{1,2}) {
      const auto &a=*initial->detector_results()[d],&b=*final->detector_results()[d];
      ASSERT_EQ(a.coordinate_stage_available(c,i,true),b.coordinate_stage_available(c,i,true));
      if(a.coordinate_stage_available(c,i,true))EXPECT_DOUBLE_EQ(a.filtered_native_pair()(i-100,static_cast<int>(c)),b.filtered_native_pair()(i-100,static_cast<int>(c)));
    }
  }
  auto evidence=decision_evidence(t,final,20001);auto selection=retain_selection(evidence);
  selection.outcome_requirement=RtcOutcomeRequirement::available_detector_outputs;
  auto decision=RtcPipelineDecision::consider(evidence,t.val,selection,20010);
  ASSERT_EQ(decision->disposition(),RtcPipelineDisposition::retain);
  RtcPipelineTerminalSlot slot;auto grid=RtcOutputGrid::prepare(final,output_align(t));
  ASSERT_TRUE(finalize_rtc_only({20011},grid,slot,decision).complete());
  auto other=complete_apply(t,p);
  EXPECT_THROW(RtcDisturbanceExclusionPlan::consider(other,outcome,t.transient->jump_plan_handle()),std::invalid_argument);
  const auto &jumps=t.transient->jump_plan_handle();
  auto foreign_jumps=RtcJumpExclusionPlan::consider(jumps->admission_handle(),jumps->scan_binding_handle(),t.val,9001);
  EXPECT_THROW(RtcDisturbanceExclusionPlan::consider(initial,outcome,foreign_jumps),std::invalid_argument);
  EXPECT_THROW(policy->replacement_plan(31),std::invalid_argument);
  EXPECT_DOUBLE_EQ(t.parent->network(0).value(NativeReadoutCoordinate::x,1100,0),in.x(1000,0));
}
TEST(rtc_disturbance_exclusion, donor_bearing_plan_cannot_be_reused_after_exclusion) {
  Input in;in.spike();Trial t(in,10,RtcSpikeProtection::outside_source);
  auto donor=explicit_donor(t);ASSERT_EQ(donor->cause(),RtcDonorFillCause::ready);
  auto result=complete_apply(t,RtcPipelinePlan::consider(complete_plans(t,{0,1,0},{donor}),t.joint->joint_handle(),31));
  auto outcome=RtcTreatmentOutcomeEvidence::learn(t.lines->spectral_handle(),conditioned_learn(t,result,true),41);
  auto policy=RtcDisturbanceExclusionPlan::consider(result,outcome,t.transient->jump_plan_handle());
  EXPECT_THROW(policy->replacement_plan(1002),std::invalid_argument);
}
TEST(rtc_event_treatment, admitted_shift_excludes_its_existing_scan_and_never_fills) {
  Input in;in.step();Fixture t(in);
  auto support=RtcJumpSupportEvidence::learn(t.transition,9);
  auto refit=RtcJumpRefitEvidence::learn(RtcJumpRefitRequest::consider(support,t.val,10),11);
  auto measured=RtcJumpReassessmentEvidence::learn(RtcJumpRemeasureRequest::consider(refit,t.val,12),13);
  auto admitted=RtcJumpAdmissionDecision::consider(RtcJumpReassessmentDecision::consider(measured,t.val,14),t.val,15);
  auto scans=RtcExistingScanBinding::admit(t.parent,"fixture-processing","exact-native-membership","exact-test-clock",
    RtcExistingScanSupportState::conservative_native_support_bound,{{0,{0,100,500}},{1,{0,500,900}},{2,{0,900,1200}}});
  auto jumps=RtcJumpExclusionPlan::consider(admitted,scans,t.val,16);
  auto transient=RtcTransientExclusionPlan::consider(t.review->original_screening_handle(),jumps,t.val,17);
  std::vector<RtcDonorDetectorFacts> factors;
  for(std::uint32_t d=0;d<3;++d){RtcDonorDetectorFacts f;f.network=0;f.detector=d;
    f.detector_occurrence_id=t.parent->network(0).detector(d).detector_occurrence_id;factors.push_back(f);}
  auto decision=RtcEventTreatmentDecision::consider(t.review,transient,factors,"unavailable-factors","same-units",{},t.val,100);
  const auto &r=decision->records()[t.event_at(500)];
  ASSERT_EQ(r.disposition,RtcEventTreatmentClass::admitted_level_shift);EXPECT_FALSE(r.donor);
  EXPECT_TRUE(transient->excludes(0,550,0));EXPECT_TRUE(transient->excludes(0,850,0));
  for(auto s:decision->facts_handle()->find(0,0)->stable_segments)EXPECT_FALSE(s.first<600 && s.past_last>600);
}
TEST(processing_scan_native, consecutive_native_rows_across_physical_gap_remain_separate) {
  Input in;for(std::size_t i=100;i<in.times.size();++i){in.times[i]+=.25;in.counters[i]+=30;}
  auto parent=in.freeze();Eigen::VectorXd common(4);std::vector<NativeSlotAssociation> associations;
  for(int i=0;i<4;++i){common[i]=in.times[i+98];associations.push_back({198+i});}
  Eigen::Matrix<Eigen::Index,Eigen::Dynamic,Eigen::Dynamic> scans(4,1);scans<<0,3,0,3;
  const auto out=project_processing_scans_to_native(parent,0,common,associations,scans,.004096,"existing-generation","existing-relation");
  ASSERT_EQ(out.scans[0].science_native.size(),2);
  EXPECT_EQ(out.scans[0].science_native[0].past_last,200);EXPECT_EQ(out.scans[0].science_native[1].first,200);
}
TEST(processing_scan_native, overlapping_contexts_preserve_gaps_missing_slots_and_science_membership) {
  Input in(16);
  for(std::size_t i=5;i<in.times.size();++i){in.times[i]+=.25;in.counters[i]+=30;}
  const auto parent=in.freeze();Eigen::VectorXd common(12);
  std::vector<NativeSlotAssociation> associations;
  for(int i=0;i<12;++i){common[i]=in.times[i];associations.push_back({100+i});}
  associations[6]=NativeSlotAssociation{};
  Eigen::Matrix<Eigen::Index,Eigen::Dynamic,Eigen::Dynamic> scans(4,2);
  scans<<2,6, 5,9, 0,4, 7,11;
  const auto out=project_processing_scans_to_native(parent,0,common,associations,scans,.004096,"g","r");
  auto ranges=[](const auto &items){std::vector<std::pair<TimestreamNativeRow,TimestreamNativeRow>> result;
    for(auto r:items)result.emplace_back(r.first,r.past_last);return result;};
  using Ranges=std::vector<std::pair<TimestreamNativeRow,TimestreamNativeRow>>;
  ASSERT_EQ(out.scans.size(),2);
  EXPECT_EQ(ranges(out.scans[0].science_native),(Ranges{{102,105},{105,106}}));
  EXPECT_EQ(ranges(out.scans[1].science_native),(Ranges{{107,110}}));
  EXPECT_EQ(ranges(out.scans[0].context_native),(Ranges{{100,105},{105,106},{107,108}}));
  EXPECT_EQ(ranges(out.scans[1].context_native),(Ranges{{104,105},{105,106},{107,112}}));
  EXPECT_EQ(out.scans[0].unmapped_science_slots,0);
  EXPECT_EQ(out.scans[1].unmapped_science_slots,1);
  EXPECT_EQ(ranges(out.native_outside_processing),(Ranges{{100,102},{106,107},{110,116}}));
  EXPECT_EQ(out.maximum_association_residual_seconds,0);
}
}

namespace {
TEST(rtc_event_treatment, same_spikes_do_not_authorize_mixing_event_generations) {
  Input in;in.spike();Trial t(in,10,RtcSpikeProtection::outside_source);
  auto other=learn_rtc_event_assessment(t.spikes,t.assessment->population_handle(),5000);
  auto other_review=RtcEventAssessmentDecision::consider(other,t.val,5001);
  ASSERT_EQ(other->spike_handle().get(),t.assessment->spike_handle().get());
  ASSERT_NE(other.get(),t.assessment.get());
  EXPECT_THROW(RtcEventTreatmentDecision::consider(other_review,t.transient,resolved_factors(t),
    "known-prior","same-units",{},t.val,5002),std::invalid_argument);
}
}

namespace {
void isolated_speed_excursions(Trial &t) {
  auto times=Eigen::VectorXd::LinSpaced(5000,999,1098.98);
  Eigen::VectorXd ra(times.size()),dec=Eigen::VectorXd::Zero(times.size());
  double position=0;
  for(Eigen::Index i=0;i<times.size();++i){
    const double v=times[i]>=1010 && times[i]<1010.5 ? .5 :
        times[i]>=1018 && times[i]<1018.5 ? 150. : 10.;
    if(i)position+=v*(times[i]-times[i-1]);
    ra[i]=position*std::numbers::pi/(180*3600);
  }
  AstScanMotionSourceMetadata m{AstScanMotionProducerKind::real_toltec,"Science","Lissajous",1,2000,0,50,
      AstScanMotionFieldRegistry::source_ra_act_source_dec_act_j2000_radians,"isolated-low-and-high-speed-test"};
  auto source=AstScanMotionSource::admit(t.parent->scope(),t.parent->scope(),0,m,times,ra,dec);
  t.domain.motion=AstScanMotionNetworkView::admit(build_ast_scan_motion_product(source,{1,2,3,4}),
      t.parent->network(0).occurrence_axis().native_timing_handle());
  t.domain.speed_ceiling_arcsec_per_sec=235;
}
}
TEST(rtc_notch_recovery, speed_support_is_separate_from_centers_and_all_nonspeed_blockers) {
  Input in(4000);
  in.rs[1240*3]=NativeReadoutCoordinateState::measured(true,false,true,true);
  Trial t(in);isolated_speed_excursions(t);
  const auto first=t.parent->network(0).occurrence_axis().first_native_row();
  std::size_t low=0,high=0,overlap=0;
  for(auto treatment:{RtcSpeedSupportTreatment::comparison_reject_both,
      RtcSpeedSupportTreatment::comparison_low_only,RtcSpeedSupportTreatment::comparison_high_only,
      RtcSpeedSupportTreatment::original_paired_measurements}) {
    t.domain.speed_support=treatment;
    auto plan=t.plan(false,false,{.25,.5,.25});auto out=t.apply(plan);
    for(std::size_t i=0;i<in.times.size();++i){
      const auto speed=plan->speed_restrictions()[i];const auto cause=plan->input_causes()[i];
      low+=speed==RtcSpeedRestriction::below_minimum;high+=speed==RtcSpeedRestriction::above_output_sampling_limit;
      if(cause==RtcNotchRecoveryCause::producer_invalid){
        EXPECT_EQ(plan->support_causes()[i],cause);overlap+=speed!=RtcSpeedRestriction::none;
      }
      bool support=cause==RtcNotchRecoveryCause::retained;
      support |= cause==RtcNotchRecoveryCause::below_minimum_speed && (treatment==RtcSpeedSupportTreatment::comparison_low_only || treatment==RtcSpeedSupportTreatment::original_paired_measurements);
      support |= cause==RtcNotchRecoveryCause::insufficient_output_sampling && (treatment==RtcSpeedSupportTreatment::comparison_high_only || treatment==RtcSpeedSupportTreatment::original_paired_measurements);
      EXPECT_EQ(plan->support_causes()[i]==RtcNotchRecoveryCause::retained,support);
      if(speed!=RtcSpeedRestriction::none)EXPECT_FALSE(out->map_center_admitted(first+i));
      if(i<2 || i+2>=in.times.size())continue;
      bool complete=true;
      for(std::size_t k=i-2;k<=i+2;++k)complete &= plan->support_causes()[k]==RtcNotchRecoveryCause::retained;
      EXPECT_EQ(out->coordinate_stage_available(NativeReadoutCoordinate::x,first+i,true),complete);
      EXPECT_EQ(out->coordinate_stage_available(NativeReadoutCoordinate::r,first+i,true),complete);
      EXPECT_EQ(out->map_center_admitted(first+i),complete && i%2==0 && cause==RtcNotchRecoveryCause::retained);
      if(complete){
        // Exact two-stage operator, including speed-excluded intermediate centers.
        double expected=0;
        for(int j=-1;j<=1;++j){
          double intermediate=0;
          for(int k=-1;k<=1;++k)intermediate=std::fma(k==0?.5:.25,in.x(i+j+k,0),intermediate);
          expected=std::fma(j==0?.5:.25,intermediate,expected);
        }
        EXPECT_DOUBLE_EQ(out->filtered_native_pair()(i,0),expected);
      }
    }
  }
  EXPECT_GT(low,0);EXPECT_GT(high,0);EXPECT_GT(overlap,0);
  EXPECT_DOUBLE_EQ(t.parent->network(0).value(NativeReadoutCoordinate::x,first+1240,0),in.x(1240,0));
}
TEST(rtc_pipeline, numerical_speed_support_does_not_expand_existing_spectral_use) {
  Input in(4000);Trial t(in);isolated_speed_excursions(t);
  std::vector<std::shared_ptr<const RtcPipelineResult>> results;
  for(auto treatment:{RtcSpeedSupportTreatment::comparison_reject_both,RtcSpeedSupportTreatment::original_paired_measurements}){
    t.domain.speed_support=treatment;std::vector<std::shared_ptr<const RtcNotchRecoveryPlan>> plans;
    for(int d=0;d<3;++d)plans.push_back(t.plan(false,false,{.25,.5,.25},d));
    auto complete=RtcPipelinePlan::consider(plans,t.joint->joint_handle(),500+results.size());
    const std::array parts{t.spikes->input_handle()};
    results.push_back(RtcPipelineResult::apply(complete,t.spikes->input_handle(),t.val,parts));
  }
  for(bool lowpass:{false,true}){
    auto old=results[0]->native_product(lowpass,t.val),now=results[1]->native_product(lowpass,t.val);
    std::size_t new_numeric=0;
    for(std::size_t d=0;d<3;++d){
      EXPECT_EQ(old->columns()[d].review_use_admitted,now->columns()[d].review_use_admitted);
      EXPECT_EQ(old->columns()[d].speed_restrictions,now->columns()[d].speed_restrictions);
      for(std::size_t i=0;i<in.times.size();++i)new_numeric+=(now->columns()[d].state[i]&3)==3 && (old->columns()[d].state[i]&3)!=3;
    }
    EXPECT_GT(new_numeric,0);
    const std::vector<RtcSpectralCadenceDomain> cadence{{0,"unchanged-cadence",.008192,1e-7}};
    auto a=RtcNativeSpectralEvidence::learn_conditioned(old,t.val,cadence,600),b=RtcNativeSpectralEvidence::learn_conditioned(now,t.val,cadence,601);
    ASSERT_EQ(a->spectra().size(),b->spectra().size());
    for(std::size_t i=0;i<a->spectra().size();++i)EXPECT_EQ(a->spectra()[i].psd,b->spectra()[i].psd);
  }
}

TEST(rtc_notch_recovery, speed_permission_preserves_coincident_optical_domain_restriction) {
  Input in; Trial t(in,250);
  t.domain.speed_ceiling_arcsec_per_sec=235;
  const auto plan=t.plan();
  for(std::size_t i=0;i<plan->input_causes().size();++i) {
    EXPECT_EQ(plan->input_causes()[i],RtcNotchRecoveryCause::insufficient_output_sampling);
    EXPECT_EQ(plan->speed_restrictions()[i],RtcSpeedRestriction::above_output_sampling_limit);
    EXPECT_EQ(plan->support_causes()[i],RtcNotchRecoveryCause::motion_outside_domain);
  }
  const std::array parts{t.spikes->input_handle()};
  const auto result=RtcNotchRecoveryResult::apply(plan,t.spikes->input_handle(),t.val,parts);
  EXPECT_TRUE(result->output_native_rows().empty());
}

TEST(rtc_common_mode, diagnostic_does_not_change_frozen_plan_flags_or_science_output) {
  Input in; Trial t(in);const auto plan=t.plan();const auto before=t.apply(plan);
  RtcCommonModeDomain domain;domain.network=0;domain.motion=t.domain.motion;
  domain.nominal_interval_seconds=.008192;domain.output_factor=2;domain.speed_ceiling_arcsec_per_sec=20;
  domain.population_authority="controlled-three-original-peers";
  domain.scans=RtcExistingScanBinding::admit(t.parent,"existing-controlled-scan","exact-native","known",
      RtcExistingScanSupportState::conservative_native_support_bound,{{0,{0,100,1200}}});
  for(std::uint32_t d=0;d<3;++d)domain.members.push_back({t.parent->network(0).detector(d).detector_occurrence_id,true,1.});
  auto diagnostic=RtcCommonModeEvidence::learn(t.spikes,domain,100);
  auto review=RtcCommonModeConsideration::compare(diagnostic,t.lines);
  auto after=t.apply(plan);
  EXPECT_EQ(before->causes(),after->causes());
  EXPECT_EQ(before->output_native_rows(),after->output_native_rows());
  for(auto row=100;row<1200;++row)for(auto coordinate:{NativeReadoutCoordinate::x,NativeReadoutCoordinate::r})for(bool stage:{false,true})
    EXPECT_EQ(before->coordinate_stage_available(coordinate,row,stage),after->coordinate_stage_available(coordinate,row,stage));
  const auto &a=before->filtered_native_pair(),&b=after->filtered_native_pair();
  ASSERT_EQ(a.size(),b.size());
  for(Eigen::Index i=0;i<a.size();++i)EXPECT_TRUE(a.data()[i]==b.data()[i] || (std::isnan(a.data()[i]) && std::isnan(b.data()[i])));
  EXPECT_EQ(t.val->generation().value,0);
  EXPECT_FALSE(review.rejection_authorized);
  for(std::size_t i=0;i<in.times.size();++i)for(std::size_t d=0;d<3;++d){
    EXPECT_EQ(t.parent->network(0).value(NativeReadoutCoordinate::x,100+i,d),in.x(i,d));
    EXPECT_EQ(t.parent->network(0).value(NativeReadoutCoordinate::r,100+i,d),in.r(i,d));
    EXPECT_EQ(t.parent->network(0).state(NativeReadoutCoordinate::x,100+i,d).valid(),in.xs[i*3+d].valid());
    EXPECT_EQ(t.parent->network(0).state(NativeReadoutCoordinate::r,100+i,d).valid(),in.rs[i*3+d].valid());
  }
}

Input consequence_input(TimestreamNativeRow first) {Input in(6000);in.first_native_row=first;return in;}
struct ConsequenceFixture {
  Input input;
  Trial trial{input};
  std::shared_ptr<const RtcPipelineResult> base=complete_apply(trial,RtcPipelinePlan::consider(complete_plans(trial),trial.joint->joint_handle(),31));
  std::vector<RtcRecoveryInjection> source;
  std::vector<RtcConsequenceEvidence::Positions> positions;
  RtcConsequenceDomain domain;
  explicit ConsequenceFixture(TimestreamNativeRow first=100):input(consequence_input(first)) {
    domain.identity="controlled-source";domain.source_model="constant algebra control";
    domain.regime="native fixture units";domain.geometry_identity="declared-linear-fixture-arcsec";
    domain.units="native x;arcsec";domain.purposes={citlali::config::ReductionType::science,citlali::config::ReductionType::pointing};
    domain.injected_identity="source-probe";domain.required_unavailable={"purpose-specific acceptance limit","two-dimensional pointing fit"};
    for(const auto &plan:base->plan_handle()->detector_plans()) {
      source.push_back({plan,"source-probe",Eigen::Matrix<double,Eigen::Dynamic,2>::Ones(6000,2)});
      RtcConsequenceEvidence::Positions xy(6000,2);
      for(int i=0;i<6000;++i){xy(i,0)=.1*i;xy(i,1)=0;}positions.push_back(xy);
      domain.windows.push_back({1000,1200});domain.ringing_windows.push_back({950,1250});
    }
  }
  auto apply(const std::vector<RtcRecoveryInjection> &s) {
    const std::array parts{trial.spikes->input_handle()};
    return RtcPipelineResult::apply(base->plan_handle(),trial.spikes->input_handle(),trial.val,parts,s);
  }
  auto learn(const std::shared_ptr<const RtcPipelineResult> &value,std::shared_ptr<const RtcPipelineResult> no_line={}) {
    return RtcConsequenceEvidence::learn(base,base,value,no_line,source,positions,domain,trial.val,70);
  }
};
TEST(rtc_purpose_consequence, final_scheduled_unit_response_keeps_purpose_and_missing_requirements) {
  ConsequenceFixture f;auto injected=f.apply(f.source);auto e=f.learn(injected);
  ASSERT_EQ(e->records().size(),3);EXPECT_FALSE(e->acceptance_requirement_selected);
  EXPECT_EQ(e->domain().purposes.size(),2);EXPECT_EQ(e->domain().required_unavailable.size(),2);
  for(const auto &r:e->records()) {
    ASSERT_TRUE(r.available);EXPECT_EQ(r.rows.size(),100);EXPECT_EQ(r.expected,100);
    for(auto row:r.rows)EXPECT_EQ(row%2,0);
    EXPECT_NEAR(r.measured.projection,1,1e-12);EXPECT_NEAR(r.measured.peak_ratio,1,1e-12);
    EXPECT_NEAR(r.measured.centroid_x_arcsec,0,1e-10);EXPECT_NEAR(r.measured.waveform_error,0,1e-12);
  }
  auto spectral=conditioned_learn(f.trial,f.base,true);
  auto conditioned=RtcSpectralTransientConsideration::consider(spectral,f.trial.val,f.trial.review,f.trial.val,72);
  auto outcome=RtcTreatmentOutcomeEvidence::learn(f.trial.lines->spectral_handle(),spectral,73);
  auto reassess=RtcPipelineReassessment::consider(f.base,conditioned,74,outcome,{e});
  auto selection=retain_selection(reassess);auto decision=RtcPipelineDecision::consider(reassess,f.trial.val,selection,75);
  EXPECT_EQ(decision->disposition(),RtcPipelineDisposition::retain);
  EXPECT_EQ(decision->reassessment_handle()->consequence_handles()[0],e);EXPECT_FALSE(decision->scientifically_qualified);
  selection.intent=RtcPipelineSelectionIntent::require_scientific_qualification;
  EXPECT_EQ(RtcPipelineDecision::consider(reassess,f.trial.val,selection,76)->disposition(),RtcPipelineDisposition::unavailable);
}
TEST(rtc_purpose_consequence, line_parameter_error_does_not_cancel_like_paired_source_transfer) {
  ConsequenceFixture f;auto absent=f.source,present=f.source;
  f.domain.line_free_identity="same-sky-noise-no-line";f.domain.injected_identity="same-sky-noise-plus-line";
  for(std::size_t d=0;d<3;++d){
    absent[d].identity=f.domain.line_free_identity;present[d].identity=f.domain.injected_identity;
    for(int i=0;i<6000;++i){
      const double sky=std::exp(-.5*std::pow((i-1000.)/30,2));
      f.source[d].delta(i,0)=sky;f.source[d].delta(i,1)=.2*sky;
      const double noise=.01*std::sin(.63*i),line=.2*std::sin(.09*i+.2*d);
      absent[d].delta(i,0)=sky+noise;absent[d].delta(i,1)=.2*sky;
      present[d].delta.row(i)=absent[d].delta.row(i);present[d].delta(i,0)+=line;
    }
  }
  auto a=f.apply(absent),p=f.apply(present);auto e=f.learn(p,a);
  double largest=0;
  for(const auto &r:e->records()) {
    ASSERT_TRUE(r.available);ASSERT_TRUE(r.line_free);double dot=0,energy=0;
    for(auto row:r.rows){auto i=row-100;double s=f.source[r.detector].delta(i,0);
      dot+=s*(p->detector_results()[r.detector]->filtered_native_pair()(i,0)-a->detector_results()[r.detector]->filtered_native_pair()(i,0));energy+=s*s;}
    EXPECT_NEAR(r.measured.projection-r.line_free->projection,dot/energy,1e-12);
    largest=std::max(largest,std::abs(dot/energy));
  }
  EXPECT_GT(largest,.001);
}
TEST(rtc_purpose_consequence, incomplete_crossing_and_absent_model_remain_unavailable) {
  ConsequenceFixture f;auto y=f.apply(f.source);
  f.domain.windows[0]={100,300};f.domain.ringing_windows[0]={100,350};
  f.domain.window_unavailable={"","no principal crossing","OOF defocused fixture missing"};
  auto e=f.learn(y);for(const auto &r:e->records()){EXPECT_FALSE(r.available);EXPECT_FALSE(r.unavailable.empty());}
}
TEST(rtc_purpose_consequence, foreign_plan_VAL_geometry_and_overlay_cannot_bind) {
  ConsequenceFixture f;auto y=f.apply(f.source);
  auto original=f.source[0].plan;f.source[0].plan=f.trial.plan(false,false,{},0);
  EXPECT_THROW(f.learn(y),std::invalid_argument);f.source[0].plan=original;
  f.domain.injected_identity="other-overlay";EXPECT_THROW(f.learn(y),std::invalid_argument);f.domain.injected_identity="source-probe";
  f.positions[0](1,0)=NAN;EXPECT_THROW(f.learn(y),std::invalid_argument);f.positions[0](1,0)=.1;
  ValDeltaBuilder b{f.trial.val,{ValProducer::rtc,80}};b.propose(f.trial.val->address(0,100,0),ValFactCode{1},ValFactState{1},ValFactCause{1});auto later=ValSnapshot::commit(b.freeze());
  EXPECT_THROW(RtcConsequenceEvidence::learn(f.base,f.base,y,nullptr,f.source,f.positions,f.domain,later,81),std::invalid_argument);
  f.domain.purposes.clear();EXPECT_THROW(f.learn(y),std::invalid_argument);
}
TEST(rtc_purpose_consequence, foreign_Apply_cannot_reuse_consequences_in_reassessment) {
  ConsequenceFixture f;auto e=f.learn(f.apply(f.source));auto other=complete_apply(f.trial,f.base->plan_handle());
  auto spectral=conditioned_learn(f.trial,other,true);
  auto c=RtcSpectralTransientConsideration::consider(spectral,f.trial.val,f.trial.review,f.trial.val,72);
  EXPECT_THROW(RtcPipelineReassessment::consider(other,c,74,nullptr,{e}),std::invalid_argument);
}

TEST(rtc_purpose_consequence, declared_window_counts_schedule_relative_to_odd_native_origin) {
  ConsequenceFixture f(101);
  for(std::size_t d=0;d<3;++d){f.domain.windows[d]={1001,1202};f.domain.ringing_windows[d]={951,1252};}
  auto e=f.learn(f.apply(f.source));
  for(const auto &r:e->records()) {
    ASSERT_TRUE(r.available);EXPECT_EQ(r.expected,101);EXPECT_EQ(r.rows.size(),101);
    EXPECT_EQ(r.rows.front(),1001);EXPECT_EQ(r.rows.back(),1201);
    for(auto row:r.rows)EXPECT_EQ((row-101)%2,0);
    EXPECT_NEAR(r.measured.projection,1,1e-12);
  }
}

TEST(rtc_output_grid, exact_output_slots_keep_unavailable_positions_and_original_parent) {
  for (auto origin : {100, 101}) {
    Input in(1600); in.first_native_row=origin; Trial t(in);
    auto result=complete_apply(t,RtcPipelinePlan::consider(complete_plans(t,{.25,.5,.25}),t.joint->joint_handle(),31));
    const auto before=t.parent->network(0).value(NativeReadoutCoordinate::x,origin+700,0);
    auto g=RtcOutputGrid::prepare(result,output_align(t));
    EXPECT_EQ(g->applied_handle(),result);EXPECT_EQ(g->input_val_snapshot_handle(),t.val);
    ASSERT_EQ(g->detectors().size(),3);EXPECT_EQ(g->detectors()[0].scheduled_count,800);
    auto edge=g->occurrence(0,0);EXPECT_FALSE(edge.x_available);EXPECT_FALSE(edge.filter_footprint);
    EXPECT_EQ(edge.representative.network_occurrence.native_row(),origin);
    for(std::size_t slot=0;slot<800;++slot) {
      const auto fact=g->occurrence(0,slot);const auto row=origin+2*slot;
      EXPECT_EQ(fact.slot,slot);EXPECT_EQ(fact.representative.network_occurrence.native_row(),row);
      EXPECT_DOUBLE_EQ(fact.representative.assigned_time_unix_sec,t.parent->network(0).occurrence_axis().native_identity(row).reconstructed_time_unix_sec());
      if(fact.x_available) {
        EXPECT_DOUBLE_EQ(*g->value(0,slot,NativeReadoutCoordinate::x),result->detector_results()[0]->filtered_native_pair()(2*slot,0));
        ASSERT_TRUE(fact.filter_footprint);EXPECT_EQ(fact.filter_footprint->first,row-2);
        EXPECT_EQ(fact.filter_footprint->past_last,row+3);
      }
    }
    EXPECT_DOUBLE_EQ(before,t.parent->network(0).value(NativeReadoutCoordinate::x,origin+700,0));
    EXPECT_LT(g->owned_descriptor_bytes(),1024);
    EXPECT_THROW(g->occurrence(0,800),std::out_of_range);
    EXPECT_THROW(g->occurrence(3,0),std::out_of_range);
  }
}
TEST(rtc_output_grid, foreign_parent_snapshot_and_motion_cannot_be_relabelled) {
  Input in(1600);Trial t(in),foreign(in);
  auto result=complete_apply(t,RtcPipelinePlan::consider(complete_plans(t),t.joint->joint_handle(),31));
  EXPECT_THROW(RtcOutputGrid::prepare(result,output_align(foreign)),std::invalid_argument);
  EXPECT_THROW(RtcOutputGrid::prepare(result,output_align(t,ValSnapshot::initial(t.parent))),std::invalid_argument);
  auto other=build_ast_scan_motion_product(t.domain.motion->raw_product_handle()->source_handle(),{9,8,7,6});
  EXPECT_THROW(RtcOutputGrid::prepare(result,output_align(t,t.val,other)),std::invalid_argument);
  EXPECT_THROW(RtcOutputGrid::prepare(result,nullptr),std::invalid_argument);
}
TEST(rtc_output_grid, bound_array_facts_match_full_occurrences_with_gaps_and_odd_origin) {
  Input in(1600);in.first_native_row=101;
  for(std::size_t i=800;i<in.times.size();++i){in.times[i]+=.5;in.counters[i]+=4;}
  Trial t(in);auto plans=complete_plans(t,{.25,.5,.25});
  std::reverse(plans.begin(),plans.end()); // Plan admission establishes order once.
  auto result=complete_apply(t,RtcPipelinePlan::consider(plans,t.joint->joint_handle(),31));
  auto grid=RtcOutputGrid::prepare(result,output_align(t));
  auto other=RtcOutputGrid::prepare(result,output_align(t));
  auto facts=ValRtcOutputFacts::preserve(grid);
  ASSERT_EQ(grid->time_axes().size(),1);
  EXPECT_EQ(&grid->times(0),&grid->times(2));
  EXPECT_THROW(facts->bind_detector(other,0),std::invalid_argument);
  EXPECT_THROW(facts->bind_detector(grid,3),std::out_of_range);
  for(std::size_t d=0;d<3;++d) {
    auto column=facts->bind_detector(grid,d);
    EXPECT_THROW(column.at(800),std::out_of_range);
    for(std::size_t s=0;s<800;++s) {
      const auto a=column.at(s),b=grid->state(d,s);const auto full=grid->occurrence(d,s);
      EXPECT_EQ(a.x_available,full.x_available);EXPECT_EQ(a.r_available,full.r_available);
      EXPECT_EQ(a.representative_replaced,full.representative_replaced);
      EXPECT_EQ(a.representative_excluded,full.representative_excluded);
      EXPECT_EQ(a.replacement_influence,full.replacement_influence);
      EXPECT_EQ(a.unrepaired_influence,full.unrepaired_influence);
      EXPECT_EQ(b.x_available,a.x_available);
      EXPECT_EQ(column.times()[s],full.representative.assigned_time_unix_sec);
      auto target=RtcOutputGrid::val_target(grid,d,s,NativeReadoutCoordinate::x);
      EXPECT_EQ(target.detector_grid_index(),d);
      EXPECT_EQ(facts->at(target).occurrence.representative,full.representative);
      EXPECT_EQ(grid->value(d,s,NativeReadoutCoordinate::x).has_value(),full.x_available);
    }
  }
}
TEST(rtc_output_grid, different_factors_keep_distinct_shared_time_axes) {
  Input in(1600);in.first_native_row=101;Trial t(in);
  auto plans=complete_plans(t);
  auto spec=plans[1]->assessment_handle()->candidate_handle()->specification();spec.factor=3;
  auto candidate=RtcLineTransferCandidate::bind(t.lines,0,1,spec);
  plans[1]=RtcNotchRecoveryPlan::consider(
      RtcLineTransferAssessment::consider(candidate,t.joint,t.val,400),t.transient,t.val,plans[1]->domain(),401);
  auto result=complete_apply(t,RtcPipelinePlan::consider(plans,t.joint->joint_handle(),31));
  auto grid=RtcOutputGrid::prepare(result,output_align(t));
  ASSERT_EQ(grid->time_axes().size(),2);
  EXPECT_EQ(&grid->times(0),&grid->times(2));EXPECT_NE(&grid->times(0),&grid->times(1));
  EXPECT_EQ(grid->times(0).size(),800);EXPECT_EQ(grid->times(1).size(),534);
  for(std::size_t d=0;d<3;++d)for(std::size_t s=0;s<grid->times(d).size();++s) {
    const auto fact=grid->occurrence(d,s);
    EXPECT_EQ(grid->times(d)[s],fact.representative.assigned_time_unix_sec);
    EXPECT_EQ(grid->state(d,s).x_available,fact.x_available);
  }
}
TEST(rtc_output_grid, chunking_does_not_change_grid_and_physical_gap_has_no_footprint) {
  Input in(1600);for(std::size_t i=800;i<in.times.size();++i){in.times[i]+=.5;in.counters[i]+=4;}Trial t(in);
  auto plan=RtcPipelinePlan::consider(complete_plans(t,{.25,.5,.25}),t.joint->joint_handle(),31);
  auto one=complete_apply(t,plan);
  const std::array parts{NativePairedReadoutView::admit(t.parent,{{0,100,513}}),
      NativePairedReadoutView::admit(t.parent,{{0,513,1001}}),
      NativePairedReadoutView::admit(t.parent,{{0,1001,1700}})};
  auto many=RtcPipelineResult::apply(plan,t.spikes->input_handle(),t.val,parts);
  auto align=output_align(t);auto a=RtcOutputGrid::prepare(one,align),b=RtcOutputGrid::prepare(many,align);
  EXPECT_EQ(a->detectors()[0].scheduled_count,b->detectors()[0].scheduled_count);
  for(std::size_t slot=0;slot<800;++slot) {
    auto x=a->occurrence(0,slot),y=b->occurrence(0,slot);
    EXPECT_EQ(x.representative,y.representative);EXPECT_EQ(x.x_available,y.x_available);
    EXPECT_EQ(x.realized_cause,y.realized_cause);
    EXPECT_EQ(a->value(0,slot,NativeReadoutCoordinate::x),b->value(0,slot,NativeReadoutCoordinate::x));
    if(x.filter_footprint)EXPECT_FALSE(x.filter_footprint->first<900 && x.filter_footprint->past_last>900);
  }
  EXPECT_FALSE(a->occurrence(0,400).filter_footprint);
  RtcPipelineTerminalSlot slot_a,slot_b;
  auto terminal_a=finalize_rtc_only({11},a,slot_a),terminal_b=finalize_rtc_only({12},b,slot_b);
  ASSERT_TRUE(terminal_a.complete());ASSERT_TRUE(terminal_b.complete());
  EXPECT_EQ(terminal_a.product->finalization().scheduled_slots,terminal_b.product->finalization().scheduled_slots);
  EXPECT_EQ(terminal_a.product->finalization().x_available,terminal_b.product->finalization().x_available);
  EXPECT_EQ(terminal_a.product->finalization().r_available,terminal_b.product->finalization().r_available);
}
TEST(rtc_output_grid, donor_numerical_support_is_distinct_from_replacement_and_r_availability) {
  Input in;in.spike();Trial t(in,10,RtcSpikeProtection::outside_source);
  auto plan=RtcPipelinePlan::consider(complete_plans(t,{.25,.5,.25},{explicit_donor(t)}),t.joint->joint_handle(),31);
  auto g=RtcOutputGrid::prepare(complete_apply(t,plan),output_align(t));
  auto replaced=g->occurrence(0,250),neighbor=g->occurrence(0,249);
  EXPECT_TRUE(replaced.representative_replaced);EXPECT_TRUE(replaced.representative_excluded);
  EXPECT_TRUE(neighbor.x_available);EXPECT_FALSE(neighbor.r_available);
  EXPECT_TRUE(neighbor.replacement_influence);EXPECT_FALSE(neighbor.representative_excluded);
  EXPECT_TRUE(g->value(0,249,NativeReadoutCoordinate::x));EXPECT_FALSE(g->value(0,249,NativeReadoutCoordinate::r));
  EXPECT_EQ(g->applied_handle()->detector_results()[0]->donor_results().size(),1);
}
TEST(rtc_output_grid, injected_diagnostic_cannot_become_original_conditioned_output) {
  Input in(1600);Trial t(in);auto plan=RtcPipelinePlan::consider(complete_plans(t),t.joint->joint_handle(),31);
  std::vector<RtcRecoveryInjection> overlays;
  for(const auto &p:plan->detector_plans())overlays.push_back({p,"diagnostic-overlay",Eigen::Matrix<double,Eigen::Dynamic,2>::Zero(1600,2)});
  const std::array parts{t.spikes->input_handle()};
  auto diagnostic=RtcPipelineResult::apply(plan,t.spikes->input_handle(),t.val,parts,overlays);
  EXPECT_THROW(RtcOutputGrid::prepare(diagnostic,output_align(t)),std::invalid_argument);
}

TEST(rtc_output_grid, val_outputs_are_disjoint_from_native_coordinates_and_other_realizations) {
  Input in(1600);Trial t(in);auto plan=RtcPipelinePlan::consider(complete_plans(t),t.joint->joint_handle(),31);
  auto result=complete_apply(t,plan);auto align=output_align(t);
  auto a=RtcOutputGrid::prepare(result,align),b=RtcOutputGrid::prepare(result,align);
  auto x=RtcOutputGrid::val_target(a,0,100,NativeReadoutCoordinate::x);
  auto r=RtcOutputGrid::val_target(a,0,100,NativeReadoutCoordinate::r);
  auto other=RtcOutputGrid::val_target(b,0,100,NativeReadoutCoordinate::x);
  const ValProducerProductIdentity producer{ValProducer::rtc,31};
  const ValFactCode code{1};const ValFactState state{1};const ValFactCause cause{1};
  ValDeltaBuilder delta(t.val,producer);delta.propose(x,code,state,cause);
  auto next=ValSnapshot::commit(delta.freeze());
  ASSERT_TRUE(next->find({producer,x,code}));EXPECT_FALSE(next->find({producer,r,code}));
  EXPECT_FALSE(next->find({producer,other,code}));EXPECT_FALSE(next->find({producer,x.address(),code}));
  EXPECT_FALSE(t.val->find({producer,x,code}));EXPECT_TRUE(next->contains(x));
  auto native=ValNativeRealization::create(t.parent,producer,1,ValNativeProductRole::derived_residual,0);
  auto native_target=t.val->native_target(native,x.address(),NativeReadoutCoordinate::x);
  EXPECT_FALSE(next->find({producer,native_target,code}));
  auto foreign=ValSnapshot::initial(t.parent);ValDeltaBuilder bad(foreign,producer);
  EXPECT_THROW(bad.propose(x,code,state,cause),std::invalid_argument);
  auto moved=std::move(other);(void)moved;ValDeltaBuilder moved_from(t.val,producer);
  EXPECT_THROW(moved_from.propose(other,code,state,cause),std::invalid_argument);
  EXPECT_EQ(next->generation().value,1);EXPECT_EQ(a->input_val_snapshot_handle()->generation().value,0);
  EXPECT_EQ(next->memory_evidence().referenced_rtc_output_target_count,1);
  EXPECT_EQ(next->memory_evidence().referenced_native_target_count,0);
  RecordProperty("rtc_output_target_bytes",sizeof(ValRtcOutputTarget));
  RecordProperty("finding_key_bytes",sizeof(ValFindingKey));
}

TEST(rtc_terminal, complete_without_unrequested_detector_pointing_or_calibration) {
  Input in(1600); Trial t(in);
  auto result=complete_apply(t,RtcPipelinePlan::consider(complete_plans(t),t.joint->joint_handle(),31));
  auto grid=RtcOutputGrid::prepare(result,output_align(t));
  RtcPipelineTerminalSlot slot;
  auto outcome=finalize_rtc_only({10},grid,slot);
  ASSERT_TRUE(outcome.complete())<<outcome.reason;
  EXPECT_EQ(slot.snapshot(),outcome.product);
  EXPECT_EQ(outcome.product->finalization().scheduled_slots,2400);
  EXPECT_EQ(outcome.product->detector_coordinate_role,RtcTerminalCoordinateRole::not_requested);
  EXPECT_EQ(outcome.product->x_response,RtcTerminalResponseStatus::unavailable_complete_conditioned_response_not_realized);
  EXPECT_EQ(outcome.product->uncertainty,RtcTerminalUncertaintyStatus::unavailable_no_admitted_covariance);
  auto val=outcome.product->val_snapshot_handle();
  EXPECT_EQ(val->generation().value,1);EXPECT_EQ(val->parent_snapshot_handle(),t.val);
  EXPECT_FALSE(t.val->committed_rtc_output_facts_handle());
  EXPECT_EQ(val->committed_rtc_output_facts_handle()->grid_handle(),grid);
  EXPECT_EQ(val->memory_evidence().owned_finding_bytes,0);
  EXPECT_EQ(val->memory_evidence().referenced_rtc_output_fact_block_count,1);
  EXPECT_LE(val->committed_rtc_output_facts_handle()->owned_bytes(),32);
  const auto source=CalRtcSource::bind(outcome.product);
  EXPECT_EQ(source.admission,CalRtcAdmissionState::not_requested);
  EXPECT_FALSE(source.calibrated);EXPECT_FALSE(source.r_is_calibration_input);
  EXPECT_EQ(source.conditioned_x(0,300),grid->value(0,300,NativeReadoutCoordinate::x));
  EXPECT_EQ(source.rtc_terminal_handle()->grid_handle()->align_handle()->paired_handle(),t.parent);
  EXPECT_THROW(CalRtcSource::bind(nullptr),std::invalid_argument);
}

TEST(rtc_terminal, val_publishes_all_slots_without_aliasing_or_stale_generation) {
  Input in(1600);Trial t(in);
  auto result=complete_apply(t,RtcPipelinePlan::consider(complete_plans(t),t.joint->joint_handle(),31));
  auto a=RtcOutputGrid::prepare(result,output_align(t)),b=RtcOutputGrid::prepare(result,output_align(t));
  auto facts=ValRtcOutputFacts::preserve(a);
  auto next=ValSnapshot::commit_rtc_output(t.val,facts);
  auto x=RtcOutputGrid::val_target(a,0,0,NativeReadoutCoordinate::x);
  auto r=RtcOutputGrid::val_target(a,0,0,NativeReadoutCoordinate::r);
  EXPECT_FALSE(facts->at(x).numerical_available);EXPECT_FALSE(facts->at(r).numerical_available);
  EXPECT_EQ(facts->at(x).coordinate,NativeReadoutCoordinate::x);
  EXPECT_EQ(facts->at(r).coordinate,NativeReadoutCoordinate::r);
  EXPECT_EQ(facts->at(x).occurrence.representative,facts->at(r).occurrence.representative);
  EXPECT_THROW(facts->at(RtcOutputGrid::val_target(b,0,0,NativeReadoutCoordinate::x)),std::invalid_argument);
  EXPECT_THROW(ValSnapshot::commit_rtc_output(next,facts),std::invalid_argument);
  EXPECT_THROW(ValSnapshot::commit_rtc_output(ValSnapshot::initial(t.parent),facts),std::invalid_argument);
  ValDeltaBuilder delta(next,{ValProducer::rtc,32});
  delta.propose(x,ValFactCode{100},ValFactState{2},ValFactCause{3});
  auto later=ValSnapshot::commit(delta.freeze());
  EXPECT_EQ(later->generation().value,2);
  EXPECT_EQ(later->parent_snapshot_handle()->committed_rtc_output_facts_handle(),facts);
  EXPECT_FALSE(next->find({{ValProducer::rtc,32},x,ValFactCode{100}}));
}

TEST(rtc_terminal, donor_support_and_coordinate_local_facts_survive_publication) {
  Input in;in.spike();Trial t(in,10,RtcSpikeProtection::outside_source);
  auto donor=explicit_donor(t);
  auto plan=RtcPipelinePlan::consider(complete_plans(t,{.25,.5,.25},{donor}),t.joint->joint_handle(),31);
  auto grid=RtcOutputGrid::prepare(complete_apply(t,plan),output_align(t));
  RtcPipelineTerminalSlot slot;auto outcome=finalize_rtc_only({10},grid,slot);
  ASSERT_TRUE(outcome.complete())<<outcome.reason;
  const auto facts=outcome.product->val_snapshot_handle()->committed_rtc_output_facts_handle();
  auto x=facts->at(RtcOutputGrid::val_target(grid,0,249,NativeReadoutCoordinate::x));
  auto r=facts->at(RtcOutputGrid::val_target(grid,0,249,NativeReadoutCoordinate::r));
  EXPECT_TRUE(x.numerical_available);EXPECT_FALSE(r.numerical_available);
  EXPECT_TRUE(x.occurrence.replacement_influence);EXPECT_FALSE(x.occurrence.representative_excluded);
  auto support=outcome.product->support(0,249);ASSERT_EQ(support.donors.size(),1);
  EXPECT_EQ(support.donors[0],donor);EXPECT_EQ(support.plan,plan->detector_plans()[0]);
  EXPECT_FALSE(support.donors[0]->medians().empty());
  EXPECT_EQ(support.donors[0]->input_handle()->parent_handle(),t.parent);
  EXPECT_TRUE(outcome.product->support(1,249).donors.empty());
}

TEST(rtc_terminal, failure_is_atomic_and_occupied_slot_preserves_prior_completion) {
  RtcPipelineTerminalSlot slot;
  EXPECT_FALSE(finalize_rtc_only({10},nullptr,slot).complete());EXPECT_FALSE(slot.snapshot());
  Input in(1600);Trial t(in);
  auto result=complete_apply(t,RtcPipelinePlan::consider(complete_plans(t),t.joint->joint_handle(),31));
  auto grid=RtcOutputGrid::prepare(result,output_align(t));
  auto invalid=finalize_rtc_only({0},grid,slot);
  EXPECT_EQ(invalid.state,RtcOnlyTerminalState::finalization_failed);EXPECT_FALSE(slot.snapshot());
  EXPECT_EQ(invalid.failure_cause,RtcOnlyFailureCause::invalid_run_identity);
  auto first=finalize_rtc_only({10},grid,slot);ASSERT_TRUE(first.complete());
  auto second=finalize_rtc_only({11},grid,slot);
  EXPECT_EQ(second.state,RtcOnlyTerminalState::publication_failed);EXPECT_FALSE(second.product);
  EXPECT_EQ(second.failure_cause,RtcOnlyFailureCause::publication_slot_occupied);
  EXPECT_EQ(slot.snapshot(),first.product);EXPECT_EQ(slot.snapshot()->finalization().run.run,10);
}

TEST(rtc_terminal, unavailable_values_are_complete_facts_and_do_not_compress_schedule) {
  Input in(1600);Trial t(in,250);
  auto result=complete_apply(t,RtcPipelinePlan::consider(complete_plans(t),t.joint->joint_handle(),31));
  auto grid=RtcOutputGrid::prepare(result,output_align(t));
  RtcPipelineTerminalSlot slot;auto outcome=finalize_rtc_only({10},grid,slot);
  ASSERT_TRUE(outcome.complete())<<outcome.reason;
  EXPECT_EQ(outcome.product->finalization().scheduled_slots,2400);
  auto facts=outcome.product->val_snapshot_handle()->committed_rtc_output_facts_handle();
  for(std::size_t d=0;d<3;++d)for(std::size_t s=0;s<800;++s) {
    auto target=RtcOutputGrid::val_target(grid,d,s,NativeReadoutCoordinate::x);
    EXPECT_EQ(facts->at(target).occurrence.representative.network_occurrence.native_row(),100+2*s);
    EXPECT_EQ(facts->at(target).numerical_available,grid->occurrence(d,s).x_available);
  }
}

TEST(rtc_terminal, unresolved_or_foreign_final_decision_cannot_publish) {
  Input in(1600);Trial t(in);
  auto result=complete_apply(t,RtcPipelinePlan::consider(complete_plans(t),t.joint->joint_handle(),31));
  auto evidence=decision_evidence(t,result);
  auto unavailable=RtcPipelineDecision::consider(evidence,t.val,std::nullopt,44);
  auto retained=RtcPipelineDecision::consider(evidence,t.val,retain_selection(evidence),44);
  auto grid=RtcOutputGrid::prepare(result,output_align(t));
  RtcPipelineTerminalSlot slot;
  EXPECT_FALSE(finalize_rtc_only({10},grid,slot,unavailable).complete());EXPECT_FALSE(slot.snapshot());
  auto good=finalize_rtc_only({11},grid,slot,retained);
  ASSERT_TRUE(good.complete())<<good.reason;EXPECT_EQ(good.product->final_decision_handle(),retained);
  auto other=complete_apply(t,RtcPipelinePlan::consider(complete_plans(t),t.joint->joint_handle(),32));
  RtcPipelineTerminalSlot other_slot;
  EXPECT_FALSE(finalize_rtc_only({12},RtcOutputGrid::prepare(other,output_align(t)),other_slot,retained).complete());
  EXPECT_FALSE(other_slot.snapshot());
  auto replay=complete_apply(t,result->plan_handle());
  EXPECT_FALSE(finalize_rtc_only({13},RtcOutputGrid::prepare(replay,output_align(t)),other_slot,retained).complete());
}

namespace {
struct CalFixture {
  Input input;
  Trial trial;
  std::shared_ptr<const RtcPipelineTerminal> terminal;
  std::shared_ptr<const AstRtcCoordinates> ast;
  std::shared_ptr<const CalWvrEvidence> wvr;
  std::vector<CalDetectorFactor> factors;
  NativeTelescopeData telescope;
  std::shared_ptr<const NativePointingOffsetModel> offsets;
  std::vector<AstRtcDetectorGeometry> geometry;
  static Input make_input(bool donor) {Input in(1600);if(donor)in.spike();return in;}
  explicit CalFixture(bool donor=false):input{make_input(donor)},
      trial{input,10,donor?RtcSpikeProtection::outside_source:RtcSpikeProtection::unavailable} {
    const auto plans=donor?complete_plans(trial,{.25,.5,.25},{explicit_donor(trial)}):complete_plans(trial);
    const auto result=complete_apply(trial,RtcPipelinePlan::consider(plans,trial.joint->joint_handle(),31));
    auto grid=RtcOutputGrid::prepare(result,output_align(trial));RtcPipelineTerminalSlot slot;
    const auto outcome=finalize_rtc_only({44},grid,slot);if(!outcome.complete())throw std::runtime_error(outcome.reason);
    terminal=outcome.product;
    telescope["TelTime"]=Eigen::VectorXd::LinSpaced(100,999,1100);
    for(const auto *name:{"TelRa","TelDec","TelAzAct","TelElCor","ActParAng"})telescope[name]=Eigen::VectorXd::Zero(100);
    telescope["TelElAct"]=Eigen::VectorXd::Constant(100,std::numbers::pi/4);
    NativePointingOffsetsArcsec off{{"az",Eigen::VectorXd::Zero(1)},{"alt",Eigen::VectorXd::Zero(1)}};
    Eigen::VectorXd support(2);support<<999,1100;
    offsets=std::make_shared<const NativePointingOffsetModel>(off,support);
    for(std::size_t d=0;d<grid->detectors().size();++d) {
      const auto b=trial.parent->network(0).detector(d);const auto row="controlled-APT:row="+std::to_string(d);
      geometry.push_back({b,row,1.,0.,0});factors.push_back({b,row,0,true,d==1?-2.:2.});
    }
    ast=pointing(grid,telescope);
    wvr=CalWvrEvidence::learn(trial.parent->scope(),"controlled-constant-motion","controlled-ALIGN-Unix",
        {{"a",999,.1,true,999,1100},{"b",1100,.1,true,999,1100}});
  }
  std::shared_ptr<const AstRtcCoordinates> pointing(std::shared_ptr<const RtcOutputGrid> grid,const NativeTelescopeData &data) const {
    return AstRtcCoordinates::realize_v2(grid,trial.parent->scope(),"controlled-constant-motion",
        std::make_shared<const RawTelescopeTrajectory>(data),0,0,"controlled-offset-model",offsets,geometry);
  }
  auto source() const {return CalRtcSource::bind(terminal);}
  auto evidence() const {return CalEvidence::learn(source(),ast,wvr,CalAtmosphereSurface::frozen(),"controlled-APT",factors);}
  auto plan() const {return CalPlan::consider(evidence(),terminal->val_snapshot_handle(),1);}
};
}

TEST(point_rtc_source_probe, native_midpoints_AST_pixels_and_signed_CAL_preserve_original_pair) {
  CalFixture f;
  // Move 0.2 arcsec per native sample across the one-arcsec pixel edge.
  // The one-arcsec detector offset rotates to (-sqrt(.5),sqrt(.5)).
  const double rate=.2/.008192, center=f.input.times[700];
  for(Eigen::Index i=0;i<f.telescope["TelTime"].size();++i)
    f.telescope["TelRa"][i]=(.9+std::sqrt(.5)+rate*(f.telescope["TelTime"][i]-center))*std::numbers::pi/(180*3600);
  auto align=output_align(f.trial);const auto &net=f.trial.parent->network(0);
  Eigen::VectorXd times(net.occurrence_count());
  for(Eigen::Index t=0;t<times.size();++t) {
    times[t]=align->occurrence_assignment(0,100+t).assigned_time_unix_sec;
    EXPECT_DOUBLE_EQ(times[t],f.input.times[t]);
  }
  auto schedule=evaluate_ast_rtc_schedule(RawTelescopeTrajectory(f.telescope),*f.offsets,0,0,times);
  auto xy=schedule.detector_tangent_deg(1.,0.);
  EXPECT_NEAR(xy(700,0)*3600,.9,1e-7);EXPECT_NEAR(xy(701,0)*3600,1.1,1e-7);
  EXPECT_NEAR(xy(700,1)*3600,std::sqrt(.5),1e-7);
  std::vector<double> brightness(1681,0);brightness[840]=12;brightness[839]=-3;
  FruitPointModel sky("native-fixture",{41,41,"grid"},21,21,-2./3600,2./3600,
      brightness,std::vector<std::uint8_t>(1681,1));
  EXPECT_DOUBLE_EQ(sky.at(xy(700,0),xy(700,1)).value,12);
  EXPECT_DOUBLE_EQ(sky.at(xy(701,0),xy(701,1)).value,-3);
  EXPECT_EQ(sky.at(xy(0,0),xy(0,1)).support,FruitModelSupport::outside);
  auto original_x=net.values(NativeReadoutCoordinate::x);
  auto xs=std::vector<NativeReadoutCoordinateState>(net.states(NativeReadoutCoordinate::x).begin(),net.states(NativeReadoutCoordinate::x).end());
  const auto rs=std::vector<NativeReadoutCoordinateState>(net.states(NativeReadoutCoordinate::r).begin(),net.states(NativeReadoutCoordinate::r).end());
  xs[700*3+2]=NativeReadoutCoordinateState::measured(true,false,true,false);
  original_x(700,2)=NAN;
  auto mapping=std::make_shared<NativeReadoutMappingAuthority>(net.mapping_authority());
  auto original=NativePairedReadoutNetwork::admit(net.occurrence_axis_handle(),net.detectors(),mapping,
      original_x,net.values(NativeReadoutCoordinate::r),xs,rs);
  auto injected=original_x;
  for(Eigen::Index d=0;d<3;++d)for(Eigen::Index t=0;t<times.size();++t) {
    const double multiplier=*f.factors[d].flxscale_mJy_beam_per_x *
        *CalAtmosphereSurface::frozen()->correction(0,.1,schedule.elevation_deg[t]);
    const auto operand=sky.at(xy(t,0),xy(t,1));
    auto q=point_rtc_source_probe(original_x(t,d),original.state(NativeReadoutCoordinate::x,100+t,d).valid(),operand,multiplier);
    injected(t,d)=q.x;
    if(original.state(NativeReadoutCoordinate::x,100+t,d).valid()) {
      EXPECT_NEAR(q.raw_increment*multiplier,operand.value,1e-13);
      EXPECT_NEAR((q.x-original_x(t,d))*multiplier,operand.value,1e-11);
    }
  }
  auto derived=NativePairedReadoutNetwork::admit(net.occurrence_axis_handle(),net.detectors(),mapping,
      injected,original.values(NativeReadoutCoordinate::r),xs,rs);
  EXPECT_TRUE(std::isnan(derived.value(NativeReadoutCoordinate::x,800,2)));
  EXPECT_GT(derived.value(NativeReadoutCoordinate::x,800,0),original.value(NativeReadoutCoordinate::x,800,0));
  EXPECT_LT(derived.value(NativeReadoutCoordinate::x,800,1),original.value(NativeReadoutCoordinate::x,800,1));
  for(Eigen::Index d=0;d<3;++d)for(Eigen::Index t=0;t<times.size();++t) {
    EXPECT_DOUBLE_EQ(derived.value(NativeReadoutCoordinate::r,100+t,d),original.value(NativeReadoutCoordinate::r,100+t,d));
    for(auto coord:{NativeReadoutCoordinate::x,NativeReadoutCoordinate::r})
      EXPECT_EQ(derived.state(coord,100+t,d).valid(),original.state(coord,100+t,d).valid());
  }
}

TEST(ptc_cal_source, exact_cal_and_VAL_binding_preserves_values_occurrences_and_lineage) {
  CalFixture f;
  auto signal=CalAppliedSignal::apply(f.plan(),f.source(),f.terminal->val_snapshot_handle());
  auto val=ValSnapshot::commit_cal_output(f.terminal->val_snapshot_handle(),ValCalOutputFacts::preserve(signal));
  auto source=PtcCalSource::bind(signal,val);
  EXPECT_EQ(source.signal_handle().get(),signal.get());
  EXPECT_EQ(source.val_snapshot_handle().get(),val.get());
  EXPECT_EQ(source.grid_handle().get(),f.terminal->grid_handle().get());
  EXPECT_EQ(source.value(0,300),signal->value(0,300));
  EXPECT_EQ(source.causes(0,300),signal->causes(0,300));
  EXPECT_EQ(source.occurrence(0,300).representative,
            f.terminal->grid_handle()->occurrence(0,300).representative);
  EXPECT_EQ(source.detector_factors()[0].selected_row_identity,f.factors[0].selected_row_identity);
  EXPECT_EQ(source.opacity_quality().classification,signal->plan_handle()->evidence_handle()->opacity_quality().classification);
  EXPECT_FALSE(source.ptc_use_admitted);
  EXPECT_THROW(source.value(0,99999),std::out_of_range);
}
TEST(ptc_cal_source, foreign_replay_or_pre_CAL_snapshot_cannot_impersonate_exact_parent) {
  CalFixture f,other;auto plan=f.plan();
  auto signal=CalAppliedSignal::apply(plan,f.source(),f.terminal->val_snapshot_handle());
  auto replay=CalAppliedSignal::apply(plan,f.source(),f.terminal->val_snapshot_handle());
  auto val=ValSnapshot::commit_cal_output(f.terminal->val_snapshot_handle(),ValCalOutputFacts::preserve(signal));
  auto foreign=CalAppliedSignal::apply(other.plan(),other.source(),other.terminal->val_snapshot_handle());
  EXPECT_THROW(PtcCalSource::bind(nullptr,val),std::invalid_argument);
  EXPECT_THROW(PtcCalSource::bind(signal,nullptr),std::invalid_argument);
  EXPECT_THROW(PtcCalSource::bind(signal,f.terminal->val_snapshot_handle()),std::invalid_argument);
  EXPECT_THROW(PtcCalSource::bind(replay,val),std::invalid_argument);
  EXPECT_THROW(PtcCalSource::bind(foreign,val),std::invalid_argument);
}
TEST(ptc_cal_source, donor_replacements_and_missing_CAL_remain_unavailable_without_time_collapse) {
  CalFixture f(true);
  auto signal=CalAppliedSignal::apply(f.plan(),f.source(),f.terminal->val_snapshot_handle());
  auto val=ValSnapshot::commit_cal_output(f.terminal->val_snapshot_handle(),ValCalOutputFacts::preserve(signal));
  auto source=PtcCalSource::bind(signal,val);
  EXPECT_FALSE(source.value(0,250));
  EXPECT_NE(source.causes(0,250)&cal_direct_replacement_or_exclusion,0);
  EXPECT_TRUE(source.occurrence(0,250).representative_replaced);
  EXPECT_EQ(source.value(0,300),signal->value(0,300));
  EXPECT_EQ(source.grid_handle()->detectors()[0].scheduled_count,f.terminal->grid_handle()->detectors()[0].scheduled_count);
  f.wvr=CalWvrEvidence::learn(f.trial.parent->scope(),"controlled-constant-motion","controlled-ALIGN-Unix",{});
  auto absent=CalAppliedSignal::apply(f.plan(),f.source(),f.terminal->val_snapshot_handle());
  auto absent_val=ValSnapshot::commit_cal_output(f.terminal->val_snapshot_handle(),ValCalOutputFacts::preserve(absent));
  auto unsupported=PtcCalSource::bind(absent,absent_val);
  EXPECT_FALSE(unsupported.value(0,300));
  EXPECT_EQ(unsupported.causes(0,300),cal_outside_supported_calibration);
  EXPECT_EQ(unsupported.occurrence(0,300).representative,source.occurrence(0,300).representative);
}
TEST(cal_pipeline, actual_conditioned_x_gets_selected_factor_and_atmosphere_once_without_calibrating_r) {
  CalFixture f;const auto x=f.source().conditioned_x(0,300);ASSERT_TRUE(x);
  const auto raw_before=f.trial.parent->network(0).value(NativeReadoutCoordinate::x,700,0);
  const auto r_before=f.terminal->grid_handle()->value(0,300,NativeReadoutCoordinate::r);
  auto p=f.plan();auto y=CalAppliedSignal::apply(p,f.source(),f.terminal->val_snapshot_handle());
  const double c=*CalAtmosphereSurface::frozen()->correction(0,.1,45);
  ASSERT_TRUE(y->value(0,300));EXPECT_DOUBLE_EQ(*y->value(0,300),*x*(2*c));
  EXPECT_DOUBLE_EQ(*y->value(1,300),*f.source().conditioned_x(1,300)*(-2*c));
  EXPECT_EQ(f.terminal->grid_handle()->value(0,300,NativeReadoutCoordinate::r),r_before);
  EXPECT_EQ(f.trial.parent->network(0).value(NativeReadoutCoordinate::x,700,0),raw_before);
  EXPECT_FALSE(y->r_calibrated);EXPECT_FALSE(y->literal_peak_response_qualified);
  EXPECT_DOUBLE_EQ(p->evidence_handle()->opacity_quality().last,f.input.times.back());
  EXPECT_EQ(p->entries()[0].size(),800);EXPECT_FALSE(y->value(0,0));
}
TEST(cal_pipeline, absent_opacity_preserves_upstream_values_and_publishes_exact_CAL_VAL_facts) {
  CalFixture f;f.wvr=CalWvrEvidence::learn(f.trial.parent->scope(),"controlled-constant-motion","controlled-ALIGN-Unix",{});
  auto p=f.plan();auto y=CalAppliedSignal::apply(p,f.source(),f.terminal->val_snapshot_handle());
  EXPECT_EQ(y->available_count(),0);EXPECT_TRUE(f.source().conditioned_x(0,300));
  EXPECT_EQ(p->entries()[0][300].wvr_cause,CalWvrCause::absent);
  EXPECT_EQ(y->causes(0,300),cal_outside_supported_calibration);
  auto facts=ValCalOutputFacts::preserve(y);auto v=ValSnapshot::commit_cal_output(f.terminal->val_snapshot_handle(),facts);
  EXPECT_EQ(v->generation().value,f.terminal->val_snapshot_handle()->generation().value+1);
  EXPECT_EQ(v->committed_cal_output_facts_handle()->at(y,0,300),cal_outside_supported_calibration);
  auto replay=CalAppliedSignal::apply(p,f.source(),f.terminal->val_snapshot_handle());
  EXPECT_THROW(facts->at(replay,0,300),std::invalid_argument);
  EXPECT_THROW(ValSnapshot::commit_cal_output(f.trial.val,facts),std::invalid_argument);
}
TEST(cal_pipeline, single_observation_reading_matches_constant_series_with_varying_elevation) {
  CalFixture f;
  f.telescope["TelElAct"]=Eigen::VectorXd::LinSpaced(100,.6,1.1);
  f.ast=f.pointing(f.terminal->grid_handle(),f.telescope);
  auto reference_plan=f.plan();auto reference=CalAppliedSignal::apply(reference_plan,f.source(),f.terminal->val_snapshot_handle());
  f.wvr=CalWvrEvidence::learn(f.trial.parent->scope(),"controlled-constant-motion","controlled-ALIGN-Unix",
      {{"header",std::nullopt,.1,true,NAN,NAN}},CalWvrObservationInterval{f.input.times.front(),f.input.times.back()});
  auto plan=f.plan();auto result=CalAppliedSignal::apply(plan,f.source(),f.terminal->val_snapshot_handle());
  EXPECT_GT(result->available_count(),0);EXPECT_EQ(result->available_count(),reference->available_count());
  for(std::size_t d=0;d<plan->entries().size();++d)for(std::size_t s=0;s<plan->entries()[d].size();++s) {
    EXPECT_EQ(result->value(d,s),reference->value(d,s));EXPECT_EQ(result->causes(d,s),reference->causes(d,s));
  }
  EXPECT_NE(*plan->entries()[0][100].multiplier,*plan->entries()[0][700].multiplier);
  EXPECT_EQ(plan->evidence_handle()->opacity_quality().cause,"single-reading-observation-constant");
  auto val=ValSnapshot::commit_cal_output(f.terminal->val_snapshot_handle(),ValCalOutputFacts::preserve(result));
  EXPECT_EQ(val->generation().value,f.terminal->val_snapshot_handle()->generation().value+1);
}
TEST(cal_pipeline, single_reading_cannot_be_bound_to_a_shortened_or_extended_observation) {
  CalFixture f;
  for(double start:{f.input.times.front()-1,f.input.times.front()+1}) {
    f.wvr=CalWvrEvidence::learn(f.trial.parent->scope(),"controlled-constant-motion","controlled-ALIGN-Unix",
        {{"header",std::nullopt,.1,true,NAN,NAN}},CalWvrObservationInterval{start,f.input.times.back()});
    EXPECT_THROW(f.evidence(),std::invalid_argument);
  }
}
TEST(point_atmosphere, whole_observation_domain_and_boundaries) {
  using P=PointAtmosphere;
  EXPECT_EQ(point_atmosphere_trial(.25,25,80,false),P::standard);
  EXPECT_EQ(point_atmosphere_trial(.251,65,66,false),P::outside_domain);
  EXPECT_EQ(point_atmosphere_trial(.037,17,18,false),P::outside_domain);
  EXPECT_EQ(point_atmosphere_trial(.037,24,26,false),P::standard);
  EXPECT_EQ(point_atmosphere_trial(.037,31,32,true),P::forced_control);
  EXPECT_THROW(point_atmosphere_trial(.251,31,32,true),std::invalid_argument);
  EXPECT_THROW(point_atmosphere_trial(NAN,31,32,false),std::invalid_argument);
  EXPECT_THROW(point_atmosphere_trial(-.01,31,32,false),std::invalid_argument);
  EXPECT_THROW(point_atmosphere_multiplier(P::outside_domain,.05,31.,1.2),std::logic_error);
}
TEST(point_atmosphere, unsupported_weather_preserves_signed_factors_and_exclusions) {
  CalFixture f(true);
  f.wvr=CalWvrEvidence::learn(f.trial.parent->scope(),"controlled-constant-motion","controlled-ALIGN-Unix",
      {{"a",999,.251,true,999,1100},{"b",1100,.251,true,999,1100}});
  f.factors[2].uniquely_matched=false;
  auto val=f.terminal->val_snapshot_handle();
  auto strict=CalAppliedSignal::apply(f.plan(),f.source(),val);
  EXPECT_EQ(strict->available_count(),0);
  auto p=CalPlan::consider(f.evidence(),val,1,PointAtmosphere::outside_domain);
  auto y=CalAppliedSignal::apply(p,f.source(),val);
  for(int d=0;d<2;++d) {
    ASSERT_TRUE(y->value(d,300));
    ASSERT_TRUE(f.source().conditioned_x(d,300));
    EXPECT_DOUBLE_EQ(*y->value(d,300),(d==0?2.:-2.) * *f.source().conditioned_x(d,300));
  }
  EXPECT_FALSE(y->value(2,300));
  EXPECT_NE(y->causes(2,300)&cal_invalid_factor,0);
  EXPECT_NE(y->causes(0,250)&cal_direct_replacement_or_exclusion,0);
  EXPECT_FALSE(y->value(0,250));
  CalFixture low;
  low.telescope["TelElAct"].setConstant(17.*std::numbers::pi/180.);
  low.ast=low.pointing(low.terminal->grid_handle(),low.telescope);
  auto lv=low.terminal->val_snapshot_handle();
  EXPECT_EQ(CalAppliedSignal::apply(low.plan(),low.source(),lv)->available_count(),0);
  auto lp=CalPlan::consider(low.evidence(),lv,1,PointAtmosphere::outside_domain);
  auto ly=CalAppliedSignal::apply(lp,low.source(),lv);
  ASSERT_TRUE(ly->value(1,300));
  ASSERT_TRUE(low.source().conditioned_x(1,300));
  EXPECT_DOUBLE_EQ(*ly->value(1,300),-2.* *low.source().conditioned_x(1,300));
}
TEST(point_atmosphere, missing_opacity_or_geometry_stays_unavailable) {
  CalFixture f;
  f.geometry[0].x_t_arcsec=NAN;
  f.ast=f.pointing(f.terminal->grid_handle(),f.telescope);
  auto val=f.terminal->val_snapshot_handle();
  auto p=CalPlan::consider(f.evidence(),val,1,PointAtmosphere::forced_control);
  auto y=CalAppliedSignal::apply(p,f.source(),val);
  EXPECT_NE(y->causes(0,300)&cal_pointing_unavailable,0);
  EXPECT_TRUE(y->value(1,300));
  f.wvr=CalWvrEvidence::learn(f.trial.parent->scope(),"controlled-constant-motion","controlled-ALIGN-Unix",{});
  p=CalPlan::consider(f.evidence(),val,1,PointAtmosphere::outside_domain);
  EXPECT_EQ(CalAppliedSignal::apply(p,f.source(),val)->available_count(),0);
}
TEST(cal_pipeline, unsupported_samples_do_not_erase_supported_neighbors_or_collapse_native_time) {
  CalFixture f;
  f.wvr=CalWvrEvidence::learn(f.trial.parent->scope(),"controlled-constant-motion","controlled-ALIGN-Unix",
      {{"a",1001,.1,true,1001,1005},{"b",1005,.1,true,1001,1005}});
  auto p=f.plan();auto y=CalAppliedSignal::apply(p,f.source(),f.terminal->val_snapshot_handle());
  EXPECT_FALSE(y->value(0,20));EXPECT_TRUE(y->value(0,100));EXPECT_FALSE(y->value(0,500));
  EXPECT_GT(y->available_count(),0);EXPECT_LT(y->available_count(),f.terminal->finalization().x_available);
  EXPECT_EQ(p->entries()[0].size(),800);
  EXPECT_EQ(p->evidence_handle()->opacity_quality().classification,CalOpacityQuality::opacity_quality_unavailable);
}
TEST(cal_pipeline, zero_missing_and_ambiguous_factors_are_local_failures_not_unity_fallbacks) {
  CalFixture f;f.factors[0].flxscale_mJy_beam_per_x=0;f.factors[1].flxscale_mJy_beam_per_x.reset();f.factors[2].uniquely_matched=false;
  auto p=f.plan();auto y=CalAppliedSignal::apply(p,f.source(),f.terminal->val_snapshot_handle());
  EXPECT_EQ(y->available_count(),0);for(int d=0;d<3;++d)EXPECT_EQ(y->causes(d,300),cal_invalid_factor);
  EXPECT_TRUE(f.source().conditioned_x(0,300));
}
TEST(cal_pipeline, foreign_pointing_factors_VAL_and_original_RTC_realizations_are_rejected) {
  CalFixture f,other;auto p=f.plan();
  EXPECT_THROW(CalAppliedSignal::apply(p,other.source(),f.terminal->val_snapshot_handle()),std::invalid_argument);
  EXPECT_THROW(CalPlan::consider(f.evidence(),f.trial.val,2),std::invalid_argument);
  EXPECT_THROW(CalEvidence::learn(f.source(),other.ast,f.wvr,CalAtmosphereSurface::frozen(),"controlled-APT",f.factors),std::invalid_argument);
  f.factors[0].selected_row_identity="foreign-row";EXPECT_THROW(f.evidence(),std::invalid_argument);
}
TEST(cal_pipeline, donor_neighbors_keep_conditioned_x_and_history_but_replacements_never_become_independent_samples) {
  CalFixture f(true);auto p=f.plan();auto y=CalAppliedSignal::apply(p,f.source(),f.terminal->val_snapshot_handle());
  const auto &grid=f.terminal->grid_handle();
  EXPECT_TRUE(grid->occurrence(0,249).replacement_influence);EXPECT_FALSE(grid->occurrence(0,249).r_available);
  EXPECT_TRUE(y->value(0,249));EXPECT_FALSE(y->value(0,250));
  EXPECT_NE(y->causes(0,250)&cal_direct_replacement_or_exclusion,0);
  EXPECT_EQ(y->plan_handle()->evidence_handle()->source().rtc_terminal_handle(),f.terminal);
  EXPECT_FALSE(y->plan_handle()->evidence_handle()->source().rtc_terminal_handle()->support(0,249).donors.empty());
}
TEST(cal_pipeline, invalid_atmosphere_and_numeric_overflow_are_not_ordinary_calibrated_values) {
  CalFixture f;f.wvr=CalWvrEvidence::learn(f.trial.parent->scope(),"controlled-constant-motion","controlled-ALIGN-Unix",
      {{"a",999,-.1,true,999,1100},{"b",1100,-.1,true,999,1100}});
  auto p=f.plan();auto y=CalAppliedSignal::apply(p,f.source(),f.terminal->val_snapshot_handle());
  EXPECT_EQ(y->causes(0,300),cal_invalid_atmosphere);EXPECT_FALSE(y->value(0,300));
  CalFixture huge;huge.factors[0].flxscale_mJy_beam_per_x=std::numeric_limits<double>::max();
  p=huge.plan();y=CalAppliedSignal::apply(p,huge.source(),huge.terminal->val_snapshot_handle());
  EXPECT_EQ(y->causes(0,300),cal_numeric_failure);EXPECT_TRUE(y->value(1,300));
}
TEST(ast_rtc_coordinates, missing_detector_geometry_is_local_and_cannot_poison_shared_atmosphere) {
  CalFixture f;
  const auto reference=CalAppliedSignal::apply(f.plan(),f.source(),f.terminal->val_snapshot_handle());
  f.geometry[0].x_t_arcsec=NAN;
  f.ast=f.pointing(f.terminal->grid_handle(),f.telescope);
  EXPECT_EQ(f.ast->cause(0,300),AstRtcCoordinateCause::missing_detector_geometry);
  EXPECT_FALSE(f.ast->at(0,300));EXPECT_DOUBLE_EQ(*f.ast->telescope_elevation_deg(0,300),45.);
  const auto result=CalAppliedSignal::apply(f.plan(),f.source(),f.terminal->val_snapshot_handle());
  EXPECT_FALSE(result->value(0,300));EXPECT_EQ(result->causes(0,300),cal_pointing_unavailable);
  for(std::size_t d=1;d<3;++d)for(std::size_t slot=0;slot<800;++slot) {
    EXPECT_EQ(result->causes(d,slot),reference->causes(d,slot));
    EXPECT_EQ(result->value(d,slot),reference->value(d,slot));
  }
  f.wvr=CalWvrEvidence::learn(f.trial.parent->scope(),"controlled-constant-motion","controlled-ALIGN-Unix",
      {{"a",999,.3,true,999,1100},{"b",1100,.3,true,999,1100}});
  const auto outside=CalAppliedSignal::apply(f.plan(),f.source(),f.terminal->val_snapshot_handle());
  EXPECT_EQ(outside->causes(0,300),cal_pointing_unavailable|cal_outside_supported_calibration);
  EXPECT_EQ(outside->causes(1,300),cal_outside_supported_calibration);
  f.geometry[0].detector.detector_occurrence_id="foreign";
  EXPECT_THROW(f.pointing(f.terminal->grid_handle(),f.telescope),std::invalid_argument);
}
TEST(ast_rtc_coordinates, exact_RTC_schedule_uses_existing_pointing_rotation_without_filtering_angles) {
  CalFixture f;auto p=f.ast->at(0,300);ASSERT_TRUE(p);
  EXPECT_EQ(AstRtcCoordinates::role,"SCI-AST:rtc_output_grid_coordinates@1");
  EXPECT_NEAR(p->tangent_lon_deg,-std::sqrt(.5)/3600,1e-15);
  EXPECT_NEAR(p->tangent_lat_deg,std::sqrt(.5)/3600,1e-15);EXPECT_DOUBLE_EQ(p->telescope_elevation_deg,45);
  EXPECT_EQ(f.ast->grid_handle(),f.terminal->grid_handle());
  auto missing=f.telescope;missing.erase("ActParAng");
  EXPECT_THROW(f.pointing(f.terminal->grid_handle(),missing),std::invalid_argument);
  auto short_support=f.telescope;short_support["TelTime"]=Eigen::VectorXd::LinSpaced(100,1005,1010);
  EXPECT_THROW(f.pointing(f.terminal->grid_handle(),short_support),std::invalid_argument);
  f.geometry[0].detector.detector_occurrence_id="wrong-detector";
  EXPECT_THROW(f.pointing(f.terminal->grid_handle(),f.telescope),std::invalid_argument);
}

TEST(ast_rtc_coordinates, horizontal_POINT_calibrates_the_same_native_slots_without_a_celestial_center) {
  CalFixture f;
  const auto grid = f.terminal->grid_handle();
  const auto &support = f.telescope.at("TelTime");
  f.telescope["TelElAct"] = support.unaryExpr([](double t) { return .81 + .001*(t - 1000.); });
  f.telescope["TelElCor"].setConstant(.01);
  f.telescope["TelAzAct"] = support.unaryExpr([](double t) { return .4 + .0001*(t - 1000.); });
  f.ast = f.pointing(grid, f.telescope);
  ASSERT_EQ(f.ast->map_frame(), AstRtcMapFrame::fk5_tan);
  ASSERT_TRUE(f.ast->fk5_center());
  EXPECT_DOUBLE_EQ(f.ast->fk5_center()->ra_rad, 0.);
  EXPECT_DOUBLE_EQ(f.ast->fk5_center()->dec_rad, 0.);
  const auto reference = CalAppliedSignal::apply(f.plan(), f.source(), f.terminal->val_snapshot_handle());

  // The calibrated data and causes depend on the same native elevation and
  // valid detector geometry. Pointing now uses only the measured AltAz track.
  f.telescope.erase("TelRa");
  f.telescope.erase("TelDec");
  f.telescope.erase("ActParAng");
  f.telescope["SourceAz"] = Eigen::VectorXd::Constant(support.size(), .4);
  f.telescope["SourceEl"] = f.telescope.at("TelElAct");
  f.telescope["TelAzCor"] = Eigen::VectorXd::Zero(support.size());
  auto horizontal = [&]() {
    return AstRtcCoordinates::realize_source_offset_altaz(
        grid, f.trial.parent->scope(), "controlled-constant-motion",
        std::make_shared<const RawTelescopeTrajectory>(f.telescope),
        "controlled-offset-model", f.offsets, f.geometry);
  };
  f.ast = horizontal();
  ASSERT_EQ(f.ast->map_frame(), AstRtcMapFrame::delta_source_altaz);
  EXPECT_FALSE(f.ast->fk5_center());
  ASSERT_EQ(f.ast->grid_handle(), grid);
  const auto actual = CalAppliedSignal::apply(f.plan(), f.source(), f.terminal->val_snapshot_handle());
  ASSERT_GT(actual->available_count(), 0u);
  for (std::size_t detector = 0; detector < grid->detectors().size(); ++detector) {
    for (std::size_t slot = 0; slot < grid->detectors()[detector].scheduled_count; ++slot) {
      EXPECT_EQ(actual->causes(detector, slot), reference->causes(detector, slot));
      EXPECT_EQ(actual->value(detector, slot), reference->value(detector, slot));
    }
  }
  constexpr double degrees = 180. / std::numbers::pi;
  for (std::size_t slot : {100u, 300u, 600u}) {
    const double seconds = grid->times(0).at(slot) - 1000.;
    const double corrected_el = .8 + .001*seconds;
    const auto direction = f.ast->at(0, slot);
    ASSERT_TRUE(direction);
    // CalFixture's detector has a +1 arcsec focal-plane x offset.
    EXPECT_NEAR(direction->telescope_elevation_deg, corrected_el*degrees, 1e-10);
    EXPECT_NEAR(direction->tangent_lon_deg, std::cos(corrected_el)*(.0001*seconds*degrees + 1./3600.), 1e-10);
    EXPECT_NEAR(direction->tangent_lat_deg, -.01*degrees + std::sin(corrected_el)/3600., 1e-10);
  }
  f.telescope.erase("SourceEl");
  EXPECT_THROW(horizontal(), std::invalid_argument);
}

namespace {
ProcessingScanNativeProjection ptc_segments(const CalFixture &f) {
    ProcessingScanNativeProjection out;
    out.binding=RtcExistingScanBinding::admit(f.trial.parent,"controlled-PTC-scan","controlled-native-relation","controlled-clock",
        RtcExistingScanSupportState::conservative_native_support_bound,{{0,{0,100,900}},{1,{0,900,1700}}});return out;
}
}
TEST(ptc_pipeline, exact_CAL_to_PTC_VAL_and_frozen_response_preserve_parents) {
    CalFixture f;auto cal=CalAppliedSignal::apply(f.plan(),f.source(),f.terminal->val_snapshot_handle());
    auto val=ValSnapshot::commit_cal_output(f.terminal->val_snapshot_handle(),ValCalOutputFacts::preserve(cal));
    auto source=PtcCalSource::bind(cal,val);auto scans=ptc_segments(f);PtcSolverRequest request;request.rank=1;
    auto evidence=PtcEvidence::learn(source,scans,request);ASSERT_EQ(evidence->groups().size(),2);
    auto plan=PtcPlan::consider(evidence,val,1);auto result=PtcAppliedSignal::apply(plan,source,val);
    auto committed=ValSnapshot::commit_ptc_output(val,ValPtcOutputFacts::preserve(result));
    EXPECT_EQ(committed->parent_snapshot_handle(),val);EXPECT_EQ(committed->generation().value,val->generation().value+1);
    EXPECT_EQ(plan->evidence_handle()->source().signal_handle(),cal);
    EXPECT_GT(result->available_count(),0);
    for(std::size_t g=0;g<result->groups().size();++g) {
        const auto &input=evidence->groups()[g].input;
        auto h=PtcMatrix::Ones(input.centered.rows(),input.centered.cols()).eval();
        auto response=result->response(g,source,h);EXPECT_EQ(response.retained,result->groups()[g].retained);
        EXPECT_EQ(committed->committed_ptc_output_facts_handle()->at(result,g,0,0),result->groups()[g].causes(0,0));
    }
    EXPECT_THROW(PtcPlan::consider(evidence,f.terminal->val_snapshot_handle(),2),std::invalid_argument);
    EXPECT_THROW(PtcAppliedSignal::apply(plan,source,f.terminal->val_snapshot_handle()),std::invalid_argument);
    auto replay=PtcAppliedSignal::apply(plan,source,val);
    EXPECT_THROW(committed->committed_ptc_output_facts_handle()->at(replay,0,0,0),std::invalid_argument);
    EXPECT_THROW(ValSnapshot::commit_ptc_output(f.terminal->val_snapshot_handle(),ValPtcOutputFacts::preserve(result)),std::invalid_argument);
    CalFixture other;EXPECT_THROW(PtcEvidence::learn(source,ptc_segments(other),request),std::invalid_argument);
}
TEST(ptc_pipeline, donor_centers_excluded_original_neighbors_retained_and_rank_failure_published) {
    CalFixture f(true);auto cal=CalAppliedSignal::apply(f.plan(),f.source(),f.terminal->val_snapshot_handle());
    auto val=ValSnapshot::commit_cal_output(f.terminal->val_snapshot_handle(),ValCalOutputFacts::preserve(cal));auto source=PtcCalSource::bind(cal,val);
    PtcSolverRequest request;request.rank=1;auto evidence=PtcEvidence::learn(source,ptc_segments(f),request);
    const auto &g=evidence->groups().front();auto local=[&](std::size_t s){return std::find(g.slots.begin(),g.slots.end(),s)-g.slots.begin();};
    ASSERT_LT(local(250),g.slots.size());EXPECT_EQ(g.input.eligible(local(250),0),0);
    EXPECT_EQ(g.input.eligible(local(300),0),1);
    request.rank=1000;auto failed=PtcEvidence::learn(source,ptc_segments(f),request);
    auto plan=PtcPlan::consider(failed,val,1);auto signal=PtcAppliedSignal::apply(plan,source,val);
    EXPECT_EQ(signal->available_count(),0);EXPECT_EQ(failed->groups().front().fit.stopping_reason,"requested-rank-exceeds-shape");
    EXPECT_EQ(failed->groups().front().fit.request.rank,1000);
}

TEST(rtc_partial_completion, empty_detector_stays_unavailable_without_blocking_terminal) {
    Input in(1600);Trial t(in);auto plans=complete_plans(t);plans[1]=t.plan(false,true,{},1);
    auto current=complete_apply(t,RtcPipelinePlan::consider(plans,t.joint->joint_handle(),31));
    auto e=decision_evidence(t,current);auto s=retain_selection(e);
    EXPECT_EQ(RtcPipelineDecision::consider(e,t.val,s,44)->disposition(),RtcPipelineDisposition::unavailable);
    s.outcome_requirement=RtcOutcomeRequirement::available_detector_outputs;
    auto d=RtcPipelineDecision::consider(e,t.val,s,44);
    ASSERT_EQ(d->disposition(),RtcPipelineDisposition::retain);
    EXPECT_EQ(d->cause(),RtcPipelineDecisionCause::authorized_partial_candidate);
    ASSERT_EQ(d->issues().size(),2);for(const auto &issue:d->issues())EXPECT_EQ(issue.scope->detector,1);
    auto step=advance_trial(t,current,d);EXPECT_EQ(step.candidate,current);EXPECT_FALSE(step.revision_executed);
    RtcPipelineTerminalSlot slot;auto grid=RtcOutputGrid::prepare(current,output_align(t));
    auto terminal=finalize_rtc_only({45},grid,slot,d);ASSERT_TRUE(terminal.complete());
    EXPECT_EQ(terminal.product->grid_handle()->detectors().size(),3);
    EXPECT_FALSE(current->detector_results()[1]->coordinate_stage_available(NativeReadoutCoordinate::x,900,true));
    EXPECT_TRUE(current->detector_results()[0]->coordinate_stage_available(NativeReadoutCoordinate::x,900,true));
    EXPECT_FALSE(d->scientifically_qualified);
    s.intent=RtcPipelineSelectionIntent::require_scientific_qualification;
    EXPECT_EQ(RtcPipelineDecision::consider(e,t.val,s,44)->disposition(),RtcPipelineDisposition::unavailable);
}
TEST(rtc_partial_completion, usable_but_unassessed_intermediate_missing_and_all_empty_still_stop) {
    for(int which=0;which<4;++which) {
        Input in(which==0?490:1600);Trial t(in);auto plans=complete_plans(t);
        if(which==1)for(std::uint32_t d=0;d<3;++d)plans[d]=t.plan(false,true,{},d);
        if(which==2)plans[1]=t.plan(false,true,{},1);
        auto current=complete_apply(t,RtcPipelinePlan::consider(plans,t.joint->joint_handle(),31));
        auto e=decision_evidence(t,current,40,which!=2,which!=3);auto s=retain_selection(e);
        s.outcome_requirement=RtcOutcomeRequirement::available_detector_outputs;
        auto d=RtcPipelineDecision::consider(e,t.val,s,44);
        EXPECT_EQ(d->disposition(),RtcPipelineDisposition::unavailable)<<which;
        EXPECT_FALSE(d->selected_plan());EXPECT_EQ(advance_trial(t,current,d).candidate,current);
    }
}
TEST(rtc_partial_completion, declared_invalid_original_pair_stays_unavailable_without_blocking_good_detectors) {
    for(bool nonfinite_declared_invalid:{false,true}) {
        Input in(1600);
        for(std::size_t i=0;i<in.times.size();++i) {
            in.xs[i*3+1]=in.rs[i*3+1]=NativeReadoutCoordinateState::measured(true,false,true,!nonfinite_declared_invalid);
            if(nonfinite_declared_invalid)in.x(i,1)=in.r(i,1)=NAN;
        }
        Trial t(in);auto current=complete_apply(t,RtcPipelinePlan::consider(complete_plans(t),t.joint->joint_handle(),31));
        auto e=decision_evidence(t,current);auto selection=retain_selection(e);
        EXPECT_EQ(RtcPipelineDecision::consider(e,t.val,selection,44)->disposition(),RtcPipelineDisposition::unavailable);
        selection.outcome_requirement=RtcOutcomeRequirement::available_detector_outputs;
        auto d=RtcPipelineDecision::consider(e,t.val,selection,44);
        ASSERT_EQ(d->disposition(),RtcPipelineDisposition::retain);
        EXPECT_EQ(d->cause(),RtcPipelineDecisionCause::authorized_partial_candidate);
        ASSERT_EQ(d->issues().size(),2);for(const auto &issue:d->issues())EXPECT_EQ(issue.scope->detector,1);
        for(auto c:{NativeReadoutCoordinate::x,NativeReadoutCoordinate::r}) {
            const auto &s=e->outcome_handle()->original_handle()->spectrum(0,1,c);
            EXPECT_EQ(s.cause,RtcSpectralCause::insufficient_windows);EXPECT_TRUE(s.centering_support.empty());
            EXPECT_EQ(s.runs.front().admitted_samples,0);EXPECT_EQ(s.runs.front().declared_invalid_samples,1600);
            EXPECT_FALSE(current->detector_results()[1]->coordinate_stage_available(c,900,true));
            EXPECT_FALSE(t.parent->network(0).state(c,900,1).valid());
        }
        auto step=advance_trial(t,current,d);EXPECT_EQ(step.candidate,current);EXPECT_FALSE(step.revision_executed);
        RtcPipelineTerminalSlot slot;
        auto terminal=finalize_rtc_only({45},RtcOutputGrid::prepare(current,output_align(t)),slot,d);
        ASSERT_TRUE(terminal.complete());EXPECT_EQ(terminal.product->grid_handle()->detectors().size(),3);
        EXPECT_TRUE(current->detector_results()[0]->coordinate_stage_available(NativeReadoutCoordinate::x,900,true));
        EXPECT_FALSE(d->scientifically_qualified);
    }
}
TEST(rtc_partial_completion, nonempty_inconsistent_asymmetric_and_all_invalid_originals_still_stop) {
    for(int scenario=0;scenario<4;++scenario) {
        Input in(1600);
        for(std::size_t i=0;i<in.times.size();++i)for(std::size_t detector=0;detector<3;++detector) {
            if(scenario!=3 && detector!=1)continue;
            in.xs[i*3+detector]=NativeReadoutCoordinateState::measured(true,false,true,true);
            if(scenario!=2)in.rs[i*3+detector]=in.xs[i*3+detector];
        }
        if(scenario<2) {
            in.xs[301]=in.rs[301]=NativeReadoutCoordinateState::measured(true,true,true,true);
            if(scenario==1) {
                in.x(100,1)=NAN;
                EXPECT_THROW(in.freeze(),std::invalid_argument);
                continue; // Inconsistent declared payload cannot enter RTC.
            }
        }
        Trial t(in);auto plans=complete_plans(t);plans[1]=t.plan(false,true,{},1);
        auto current=complete_apply(t,RtcPipelinePlan::consider(plans,t.joint->joint_handle(),31));
        auto e=decision_evidence(t,current);auto selection=retain_selection(e);
        selection.outcome_requirement=RtcOutcomeRequirement::available_detector_outputs;
        auto d=RtcPipelineDecision::consider(e,t.val,selection,44);
        EXPECT_EQ(d->disposition(),RtcPipelineDisposition::unavailable)<<scenario;
        EXPECT_FALSE(d->selected_plan());EXPECT_EQ(advance_trial(t,current,d).candidate,current);
    }
}
TEST(ptc_partial_completion, zero_support_omission_is_prefit_shared_and_output_identity_is_complete) {
    CalFixture f;f.factors[1].flxscale_mJy_beam_per_x.reset();
    auto cal=CalAppliedSignal::apply(f.plan(),f.source(),f.terminal->val_snapshot_handle());
    auto val=ValSnapshot::commit_cal_output(f.terminal->val_snapshot_handle(),ValCalOutputFacts::preserve(cal));
    auto source=PtcCalSource::bind(cal,val);PtcSolverRequest request;request.rank=1;
    std::vector<std::vector<std::size_t>> memberships;
    for(auto method:{PtcMethod::observed_als,PtcMethod::pairwise_covariance}) {
        request.method=method;auto evidence=PtcEvidence::learn(source,ptc_segments(f),request);
        auto plan=PtcPlan::consider(evidence,val,1);auto signal=PtcAppliedSignal::apply(plan,source,val);
        auto facts=ValPtcOutputFacts::preserve(signal);EXPECT_GT(signal->available_count(),0);
        for(std::size_t g=0;g<evidence->groups().size();++g) {
            const auto &group=evidence->groups()[g];memberships.push_back(group.fit_columns);
            EXPECT_EQ(group.detectors,(std::vector<std::size_t>{0,1,2}));
            EXPECT_EQ(group.fit_columns,(std::vector<std::size_t>{0,2}));EXPECT_EQ(group.eligible_per_detector[1],0);
            EXPECT_EQ(group.input.centered.cols(),2);EXPECT_EQ(signal->groups()[g].values.cols(),3);
            auto direct=ptc_apply(group.input,group.fit);
            for(Eigen::Index t=0;t<direct.values.rows();++t) {
                EXPECT_EQ(signal->groups()[g].values(t,2),direct.values(t,1));
                EXPECT_EQ(facts->at(signal,g,t,1),17);EXPECT_EQ(signal->groups()[g].values(t,1),0);
            }
            PtcMatrix response=PtcMatrix::Ones(group.slots.size(),3);response.col(1).setConstant(NAN);
            auto applied=signal->response(g,source,response);
            EXPECT_EQ(applied.retained,signal->groups()[g].retained);EXPECT_TRUE(applied.values.allFinite());
            EXPECT_TRUE((applied.causes.col(1)==17).all());
            EXPECT_THROW(signal->response(g,source,PtcMatrix::Ones(group.slots.size(),2)),std::invalid_argument);
        }
    }
    EXPECT_EQ(memberships[0],memberships[2]);EXPECT_EQ(memberships[1],memberships[3]);
    EXPECT_FALSE(source.value(1,300));EXPECT_TRUE(source.value(0,300));
}
TEST(ptc_partial_completion, no_or_single_admitted_detector_publishes_unavailable_full_domain) {
    for(int supported:{0,1}) {
        CalFixture f;for(int d=supported;d<3;++d)f.factors[d].flxscale_mJy_beam_per_x.reset();
        auto cal=CalAppliedSignal::apply(f.plan(),f.source(),f.terminal->val_snapshot_handle());
        auto val=ValSnapshot::commit_cal_output(f.terminal->val_snapshot_handle(),ValCalOutputFacts::preserve(cal));
        auto source=PtcCalSource::bind(cal,val);PtcSolverRequest request;request.rank=1;
        auto evidence=PtcEvidence::learn(source,ptc_segments(f),request);
        auto signal=PtcAppliedSignal::apply(PtcPlan::consider(evidence,val,1),source,val);
        EXPECT_EQ(signal->available_count(),0);ASSERT_EQ(evidence->groups().size(),2);
        for(std::size_t g=0;g<2;++g) {
            EXPECT_EQ(evidence->groups()[g].fit_columns.size(),supported);
            EXPECT_EQ(evidence->groups()[g].fit.stopping_reason,"fewer-than-two-admitted-detectors");
            EXPECT_EQ(signal->groups()[g].values.cols(),3);EXPECT_TRUE((signal->groups()[g].causes!=0).all());
        }
    }
}
TEST(rtc_partial_completion, an_active_donor_dependency_prevents_empty_detector_bypass) {
    Input in(1100);in.spike();Trial t(in,10,RtcSpikeProtection::outside_source);
    auto donor=explicit_donor(t);ASSERT_EQ(donor->cause(),RtcDonorFillCause::ready);
    auto plans=complete_plans(t,{}, {donor});
    auto baseline=complete_apply(t,RtcPipelinePlan::consider(plans,t.joint->joint_handle(),31));
    auto first=decision_evidence(t,baseline);auto selected=retain_selection(first);
    selected.outcome_requirement=RtcOutcomeRequirement::available_detector_outputs;
    ASSERT_EQ(RtcPipelineDecision::consider(first,t.val,selected,44)->disposition(),RtcPipelineDisposition::retain);
    // Detector 1 remains valid as an original donor but its own wider finite
    // filter has no final support. A dependency must not be silently isolated.
    plans[1]=t.plan(false,false,std::vector<double>(1201,1./1201),1);
    auto result=complete_apply(t,RtcPipelinePlan::consider(plans,t.joint->joint_handle(),31));
    auto evidence=decision_evidence(t,result);selected=retain_selection(evidence);
    selected.outcome_requirement=RtcOutcomeRequirement::available_detector_outputs;
    auto decision=RtcPipelineDecision::consider(evidence,t.val,selected,44);
    ASSERT_EQ(decision->issues().size(),2);
    for(const auto &issue:decision->issues())EXPECT_EQ(issue.scope->detector,1);
    EXPECT_EQ(decision->disposition(),RtcPipelineDisposition::unavailable);
}

namespace {
TEST(rtc_event_treatment, context_only_jump_keeps_full_filter_footprints_inside_science) {
    for (const auto &timing:std::vector<std::vector<RtcEventRange>>{
            {{100,200},{580,1200}}, {{580,1200},{100,200}},
            {{700,1200},{150,200},{580,800},{100,175}}}) {
        Input in;in.step(500,4,0);
        Trial t(in,10,RtcSpikeProtection::outside_source,{{1,{0,200,580}}},
            RtcExistingProcessingDomain{{{1,{0,200,650}}},{{0,100,200},{0,580,1200}}});
        const auto &jump=t.transient->jump_plan_handle();ASSERT_FALSE(jump->processing_support().empty());
        EXPECT_TRUE(jump->processing_support()[0].science_scans.empty());
        EXPECT_EQ(jump->processing_support()[0].context_scans,(std::vector<std::uint64_t>{1}));
        EXPECT_THROW(t.plan(),std::invalid_argument); // no filter may omit outside-domain facts
        EXPECT_THROW(resolve_events(t),std::invalid_argument);
        const auto decision=RtcEventTreatmentDecision::consider(t.review,t.transient,resolved_factors(t),
            "known-prior","same-units",{{0,timing}},t.val,2000);
        RtcLineTransferSpecification spec;spec.identity="controlled-context-test";
        spec.lowpass_identity="centered3";spec.state_support_identity="complete-finite-footprints";
        spec.input_interval_seconds=t.lines->spectral_handle()->network(0).interval_seconds;spec.factor=2;spec.centered_lowpass={.25,.5,.25};
        auto assessment=RtcLineTransferAssessment::consider(
            RtcLineTransferCandidate::bind(t.lines,0,0,spec),t.joint,t.val,22);
        const auto plan=RtcNotchRecoveryPlan::consider(assessment,t.transient,t.val,t.domain,23,{},decision,true);
        const auto result=t.apply(plan);ASSERT_FALSE(result->output_native_rows().empty());
        RtcRecoveryInjection perturb{plan,"outside-science-injection",Eigen::Matrix<double,Eigen::Dynamic,2>::Zero(1100,2)};
        perturb.delta.topRows(100).setConstant(1e8);
        perturb.delta.bottomRows(620).setConstant(1e8);
        const auto injected=t.apply(plan,&perturb);
        EXPECT_EQ(result->output_native_rows(),injected->output_native_rows());
        for (auto row:result->output_native_rows()) {
            EXPECT_GE(row-plan->full_support_half_samples(),200);
            EXPECT_LT(row+plan->full_support_half_samples(),580);
            for(int c=0;c<2;++c)EXPECT_DOUBLE_EQ(result->filtered_native_pair()(row-100,c),injected->filtered_native_pair()(row-100,c));
        }
        EXPECT_EQ(plan->input_causes()[0],RtcNotchRecoveryCause::processing_support_unavailable);
        EXPECT_EQ(plan->input_causes()[480],RtcNotchRecoveryCause::processing_support_unavailable);
        EXPECT_FALSE(result->coordinate_stage_available(NativeReadoutCoordinate::x,580,true));
        EXPECT_FALSE(result->coordinate_stage_available(NativeReadoutCoordinate::r,600,true));
        for (const auto &r:jump->processing_support())for(auto outside:r.outside_science)
            EXPECT_EQ(plan->input_causes()[outside.first-100],RtcNotchRecoveryCause::transient_excluded);
    }
}
}

TEST(rtc_binary_output, contiguous_column_major_strided_and_nonfinite_bits_match_scalar_order) {
  const auto dir=std::filesystem::temp_directory_path()/"citlali-rtc-binary-fixture";
  std::filesystem::create_directories(dir);
  PtcMatrix row(3,4);row<<1,2,3,4,5,-0.,7,8,9,10,11,12;
  row(2,3)=std::bit_cast<double>(std::uint64_t{0x7ff8000000000123});
  Eigen::MatrixXd column=row;
  auto verify=[&](const auto &m,const std::string &name){
    const auto path=dir/name;citlali::cli::detail::write_row_major_binary(path,m);
    std::ifstream stream(path,std::ios::binary);
    for(Eigen::Index i=0;i<m.rows();++i)for(Eigen::Index j=0;j<m.cols();++j){
      std::uint64_t actual;stream.read(reinterpret_cast<char*>(&actual),8);
      EXPECT_EQ(actual,std::bit_cast<std::uint64_t>(double(m(i,j))));
    }
    EXPECT_EQ(stream.peek(),std::char_traits<char>::eof());std::filesystem::remove(path);
  };
  verify(row,"row");verify(column,"column");verify(row.block(0,1,3,2),"strided");
  EXPECT_THROW(citlali::cli::detail::write_row_major_binary(dir/"absent/file",row),std::runtime_error);
  std::filesystem::remove(dir);
}

#include "../src/citlali/cli/point_fixed11_input.h"
#include <cstring>
TEST(point_fixed11, exact_membership_identity_cadence_and_coefficients_fail_closed) {
  const auto root=std::filesystem::path(__FILE__).parent_path().parent_path();
  auto manifest=YAML::LoadFile((root/"validation/rtc_fixed11_2026-09-27/APPLICABILITY.json").string());
  auto design=YAML::LoadFile((root/"validation/rtc_fixed11_2026-09-27/DESIGN.json").string());
  auto cfg=YAML::LoadFile((root/"validation/rtc_cost_response_2026-09-27/compact/A-REF-rep1/inputs/network11-input.json").string());
  std::vector<NativeReadoutDetectorBinding> detectors;std::vector<int> channels;
  for(const auto &d:manifest["networks"][0]["detectors"]){
    NativeReadoutDetectorBinding b;b.detector_occurrence_id=d["occurrence"].as<std::string>();
    b.detector_association_record_id=d["array_association"].as<std::string>();detectors.push_back(b);channels.push_back(d["channel"].as<int>());
  }
  auto run=[&](const YAML::Node &c,const YAML::Node &m,const YAML::Node &h,double dt=.008192062377929688){
    citlali::cli::detail::validate_point_fixed11(c,m,h,11,dt,{{0,7821}},detectors,channels);
  };
  cfg["fixed11"]["arm"]="B-control";EXPECT_NO_THROW(run(cfg,manifest,design));
  cfg["fixed11"]["arm"]="C-fixed11";cfg["finite_notch"]=design["finite_notch"];cfg["finite_notch_identity"]=design["finite_notch_identity"];
  for(std::size_t d=0;d<detectors.size();++d)cfg["detectors"][d]["filter"]=manifest["networks"][0]["detectors"][d]["disposition"].as<std::string>()=="selected"?"w1-t3":"lowpass";
  EXPECT_NO_THROW(run(cfg,manifest,design));
  auto wrong=YAML::Clone(cfg);wrong["detectors"][0]["filter"]="w1-t3";EXPECT_THROW(run(wrong,manifest,design),std::invalid_argument);
  wrong=YAML::Clone(manifest);wrong["networks"][0]["detectors"][0]["occurrence"]="foreign";EXPECT_THROW(run(cfg,wrong,design),std::invalid_argument);
  wrong=YAML::Clone(manifest);wrong["networks"][0]["native_runs"][0][1]=7820;EXPECT_THROW(run(cfg,wrong,design),std::invalid_argument);
  EXPECT_THROW(run(cfg,manifest,design,.016384),std::invalid_argument);
  wrong=YAML::Clone(design);wrong["finite_notch"][0]=1.;EXPECT_THROW(run(cfg,manifest,wrong),std::invalid_argument);
  wrong=YAML::Clone(design);wrong["phase"]=1;EXPECT_THROW(run(cfg,manifest,wrong),std::invalid_argument);
  wrong=YAML::Clone(cfg);wrong["tune"]["sha256"]="foreign";EXPECT_THROW(run(wrong,manifest,design),std::invalid_argument);
}
TEST(point_fixed11, historical_coefficients_preserve_unselected_pair_and_physical_gap_support) {
  const auto root=std::filesystem::path(__FILE__).parent_path().parent_path();
  const auto design=YAML::LoadFile((root/"validation/rtc_fixed11_2026-09-27/DESIGN.json").string());
  const auto h=design["finite_notch"].as<std::vector<double>>();
  auto lp=citlali::cli::detail::read_rtc_array_filter(fixed_array_lowpass(2),2);
  for(bool gap:{false,true}) {
    Input in(6000,.008192062377929688);
    if(gap)for(std::size_t i=3000;i<in.times.size();++i){in.times[i]+=1;in.counters[i]+=122;}
    Trial t(in);auto base=t.apply(t.plan(false,false,{},1,{},&lp));
    auto selected=t.plan(false,false,h,0,{},&lp);
    auto a=t.apply(selected);RtcRecoveryInjection inj{selected,"fixed11-paired-tone",Eigen::Matrix<double,Eigen::Dynamic,2>::Zero(6000,2)};
    const double f=design["historical_center_hz"].as<double>(),dt=selected->assessment_handle()->candidate_handle()->specification().input_interval_seconds;
    for(int i=0;i<6000;++i){const double v=std::sin(2*std::numbers::pi*f*dt*i);inj.delta(i,0)=v;inj.delta(i,1)=-2*v;}
    auto b=t.apply(selected,&inj);
    auto unchanged=t.apply(t.plan(false,false,{},1,{},&lp));
    EXPECT_EQ(base->output_native_rows(),unchanged->output_native_rows());
    EXPECT_EQ(std::memcmp(base->filtered_native_pair().data(),unchanged->filtered_native_pair().data(),base->filtered_native_pair().size()*sizeof(double)),0);
    const double gain=selected->assessment_handle()->candidate_handle()->combined_response(f).real();
    for(auto row:a->output_native_rows()){
      auto i=row-100;EXPECT_GE(i,336);EXPECT_LT(i,6000-336);
      if(gap)EXPECT_TRUE(i<3000-336 || i>=3000+336);
      const double v=gain*std::sin(2*std::numbers::pi*f*dt*i);
      EXPECT_NEAR(b->filtered_native_pair()(i,0)-a->filtered_native_pair()(i,0),v,1e-9);
      EXPECT_NEAR(b->filtered_native_pair()(i,1)-a->filtered_native_pair()(i,1),-2*v,1e-9);
    }
    EXPECT_EQ(a->causes(),b->causes());EXPECT_EQ(a->output_native_rows(),b->output_native_rows());
    EXPECT_TRUE((t.parent->network(0).values(NativeReadoutCoordinate::x).array()==in.x.array()).all());
    EXPECT_TRUE((t.parent->network(0).values(NativeReadoutCoordinate::r).array()==in.r.array()).all());
  }
}

TEST(rtc_quarantine, exact_frozen_physical_run_and_foreign_bindings) {
  const auto path=std::filesystem::path(__FILE__).parent_path().parent_path()/
      "validation/rtc_two_stage_2026-09-28/QUARANTINE.json";
  const auto n=YAML::LoadFile(path.string());
  EXPECT_EQ(citlali::utils::sha256_file(path),citlali::cli::detail::rtc_quarantine_digest);
  std::vector<std::uint32_t> channels(100);std::iota(channels.begin(),channels.end(),0);
  std::vector<std::string> occurrences(100,"other");occurrences[88]=n["members"][0]["occurrence"].as<std::string>();
  const std::vector<std::pair<std::int64_t,std::int64_t>> runs{{0,7821}};
  auto call=[&](const YAML::Node &q,int obs=152430,int sub=0,int scan=2,int nw=2,int array=0) {
    return citlali::cli::detail::read_rtc_quarantine(q,obs,sub,scan,nw,array,channels,occurrences,runs);
  };
  EXPECT_EQ(call(n),std::vector<std::uint32_t>({88}));
  EXPECT_TRUE(call(n,152430,0,2,1).empty());
  EXPECT_THROW(call(n,152420),std::invalid_argument);
  EXPECT_THROW(call(n,152430,1),std::invalid_argument);
  EXPECT_THROW(call(n,152430,0,3),std::invalid_argument);
  EXPECT_THROW(call(n,152430,0,2,11),std::invalid_argument);
  EXPECT_THROW(call(n,152430,0,2,2,2),std::invalid_argument);
  occurrences[88]="foreign";EXPECT_THROW(call(n),std::invalid_argument);
  occurrences[88]=n["members"][0]["occurrence"].as<std::string>();
  channels[88]=89;EXPECT_THROW(call(n),std::invalid_argument);channels[88]=88;
  EXPECT_THROW(citlali::cli::detail::read_rtc_quarantine(n,152430,0,2,2,0,channels,occurrences,{{0,3900},{3900,7821}}),std::invalid_argument);
  auto foreign=YAML::Clone(n);foreign["members"][0]["native_interval"][1]=7820;EXPECT_THROW(call(foreign),std::invalid_argument);
  foreign=YAML::Clone(n);foreign["members"][0]["detector"]=89;EXPECT_THROW(call(foreign),std::invalid_argument);
  foreign=YAML::Clone(n);foreign["members"].push_back(YAML::Clone(n["members"][0]));EXPECT_THROW(call(foreign),std::invalid_argument);
}

TEST(rtc_pipeline, physical_run_rejection_preserves_other_run_and_original_validity) {
  Input in(2200);for(std::size_t i=1100;i<in.times.size();++i){in.times[i]+=1;in.counters[i]+=100;}
  Trial t(in);const auto runs=t.parent->network(0).occurrence_axis().contiguous_runs();ASSERT_EQ(runs.size(),2u);
  auto base=t.plan();auto b=t.apply(base);
  t.domain.rejected_physical_runs={{runs[0].first_native_row,runs[0].past_last_native_row}};
  auto p=t.plan();auto q=t.apply(p);
  for(auto row=runs[0].first_native_row;row<runs[0].past_last_native_row;++row){
    EXPECT_EQ(p->input_causes()[row-p->first_native_row()],RtcNotchRecoveryCause::rejection);
    EXPECT_FALSE(p->center_admitted(row));EXPECT_FALSE(q->coordinate_stage_available(NativeReadoutCoordinate::x,row,true));EXPECT_FALSE(q->coordinate_stage_available(NativeReadoutCoordinate::r,row,true));EXPECT_TRUE(t.parent->network(0).state(NativeReadoutCoordinate::x,row,0).valid());
  }
  for(auto row=runs[1].first_native_row;row<runs[1].past_last_native_row;++row){
    EXPECT_EQ(base->input_causes()[row-p->first_native_row()],p->input_causes()[row-p->first_native_row()]);
    for(auto c:{NativeReadoutCoordinate::x,NativeReadoutCoordinate::r}) {
      EXPECT_EQ(b->coordinate_stage_available(c,row,true),q->coordinate_stage_available(c,row,true));
      if(b->coordinate_stage_available(c,row,true))EXPECT_EQ(b->filtered_native_pair()(row-p->first_native_row(),int(c)),q->filtered_native_pair()(row-p->first_native_row(),int(c)));
    }
  }
  // Half a physical run is never a legal quarantine, including across a gap.
  t.domain.rejected_physical_runs={{runs[0].first_native_row,runs[0].past_last_native_row-1}};
  EXPECT_THROW(t.plan(),std::invalid_argument);
  t.domain.rejected_physical_runs.clear();auto neutral=t.plan();
  EXPECT_EQ(base->input_causes(),neutral->input_causes());EXPECT_EQ(base->support_causes(),neutral->support_causes());
}

TEST(rtc_multidetector_caller, configured_point_requires_explicit_current_scope) {
  const std::string authority="owner-configurable-POINT-no-spatial-mask-2026-10-28";
  EXPECT_NO_THROW(caller::require_no_mask_scope(NativeObservationScope{152418,0,2},authority,false,true));
  EXPECT_THROW(caller::require_no_mask_scope(NativeObservationScope{152418,0,2},authority),std::invalid_argument);
  EXPECT_THROW(caller::require_no_mask_scope(NativeObservationScope{152418,0,1},authority,false,true),std::invalid_argument);
  EXPECT_THROW(caller::require_no_mask_scope(NativeObservationScope{0,0,2},authority,false,true),std::invalid_argument);
  EXPECT_THROW(caller::require_no_mask_scope(NativeObservationScope{152418,0,2},"unknown",false,true),std::invalid_argument);
}

#include <citlali/core/pipeline/timestream_rtc_window_integrity.h>
TEST(rtc_window_support, nonfinite_event_fit_cannot_be_counted_as_missing_samples) {
    using namespace citlali::pipeline;
    RtcEventCoordinateBackground background;
    RtcEventRecovery recovery;
    background.support_cause=RtcEventFitCause::insufficient_samples;
    EXPECT_NO_THROW(require_finite_window_background(background, recovery));
    background.cubic_with_offset.cause=RtcEventFitCause::nonfinite;
    EXPECT_THROW(require_finite_window_background(background, recovery), std::overflow_error);
    RtcJumpShortFit fit;
    fit.cause=RtcJumpShortFitCause::context_truncated;
    EXPECT_NO_THROW(require_finite_window_short_fit(fit));
    fit.pre_scale_fit.cause=RtcEventFitCause::nonfinite;
    EXPECT_THROW(require_finite_window_short_fit(fit), std::overflow_error);
}
