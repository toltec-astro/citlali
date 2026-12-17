#include <gtest/gtest.h>

#include <citlali/core/engine/beammap.h>
#include <citlali/core/engine/engine.h>
#include <citlali/core/mapmaking/map.h>
#include <citlali/core/pipeline/map_image_output_helpers.h>
#include <citlali/core/pipeline/jinc_processing_provenance.h>
#include <citlali/core/pipeline/mapmaking_provenance.h>
#include <citlali/core/pipeline/mapmaking_provenance_lifecycle.h>
#include <citlali/core/pipeline/noise_provenance.h>
#include <citlali/core/pipeline/observation_output_execution.h>
#include <citlali/core/pipeline/raw_timestream_provenance_lifecycle.h>
#include <citlali/core/pipeline/timestream_clock_input.h>
#include <citlali/core/pipeline/science_map_provenance_serialization.h>
#include <citlali/core/utils/fits_io.h>

#include <fitsio.h>
#include <spdlog/sinks/null_sink.h>
#include <spdlog/sinks/ostream_sink.h>
#include <cstdlib>
#include <future>
#include <iostream>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <stdexcept>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

struct CapturedHdu {
    std::map<std::string, std::string> keys;

    template <class Value>
    void addKey(const std::string &name, const Value &value,
                const std::string &, bool = false) {
        std::ostringstream stream;
        stream << value;
        keys[name] = stream.str();
    }
};

struct CapturedImage {
    std::string name;
    std::string data_type;
    Eigen::Index rows = 0;
    Eigen::Index cols = 0;
    std::vector<double> values;
};

struct CapturedFitsEntry {
    std::string filepath = "captured-science-map-products";
    std::vector<std::shared_ptr<CapturedHdu>> hdus;
    std::vector<CapturedImage> images;

    template <class Derived>
    void add_hdu(const std::string &name,
                 const Eigen::DenseBase<Derived> &data) {
        using Scalar = std::remove_cv_t<typename Derived::Scalar>;
        std::string data_type;
        if constexpr (std::is_same_v<Scalar, double>) {
            data_type = "float64";
        }
        else if constexpr (std::is_same_v<Scalar, std::int64_t>) {
            data_type = "int64";
        }
        else if constexpr (std::is_same_v<Scalar, std::uint8_t>) {
            data_type = "uint8";
        }
        else {
            data_type = "unexpected";
        }
        std::vector<double> values;
        values.reserve(static_cast<std::size_t>(data.size()));
        for (Eigen::Index row = 0; row < data.rows(); ++row) {
            for (Eigen::Index col = 0; col < data.cols(); ++col) {
                values.push_back(
                    static_cast<double>(data.derived()(row, col)));
            }
        }
        images.push_back(
            {name, data_type, data.rows(), data.cols(), std::move(values)});
        hdus.push_back(std::make_shared<CapturedHdu>());
    }

    template <class Hdu, class Wcs>
    void add_wcs(const Hdu &, const Wcs &, double) {}
};

struct DummyWcs {};

using ScienceMapBufferFixture = mapmaking::MapBuffer;

std::shared_ptr<spdlog::logger> science_map_test_logger() {
    static const auto logger = [] {
        if (std::getenv("BEAM_QUALIFICATION_ERROR_LOG")) {
            auto sink = std::make_shared<spdlog::sinks::ostream_sink_mt>(std::cerr);
            auto logged = std::make_shared<spdlog::logger>("science-map-fits-test", sink);
            logged->set_level(spdlog::level::err);
            logged->set_pattern("[%l] %v");
            return logged;
        }
        auto sink = std::make_shared<spdlog::sinks::null_sink_mt>();
        return std::make_shared<spdlog::logger>("science-map-fits-test", sink);
    }();
    return logger;
}

std::shared_ptr<ScienceMapBufferFixture> make_science_map_buffer(
    bool coadd = true) {
    auto map = std::make_shared<ScienceMapBufferFixture>(
        coadd ? "cmb" : "omb");
    map->n_rows = 2;
    map->n_cols = 2;
    map->n_noise = 0;
    map->sig_unit = "mJy/beam";
    map->map_grouping = "array";
    map->cov_cut = 1.0;
    map->science_products.allocate(1, 2, 2, coadd, true, true);
    auto &products = map->science_products;
    auto &realized = products.realized[0];
    mapmaking::ScienceMapBundleIdentity identity;
    identity.grouping = map->map_grouping;
    identity.signal_unit = map->sig_unit;
    identity.estimator_identity =
        mapmaking::science_map_coadd_estimator_version;
    identity.response_identity = "identity-response";
    identity.rows = map->n_rows;
    identity.cols = map->n_cols;
    identity.wcs.coordinate_frame = "equatorial-j2000";
    identity.wcs.projection = "TAN";
    identity.wcs.axis_types = {"RA---TAN", "DEC--TAN"};
    identity.wcs.axis_units = {"deg", "deg"};
    identity.wcs.pixel_scale = {-1.0 / 3600.0, 1.0 / 3600.0};
    identity.wcs.reference_world = {123.25, -45.5};
    identity.wcs.reference_pixel = {0.5, 0.5};
    identity.wcs.source_epoch = 2000.0;
    mapmaking::ScienceMapSlotIdentity slot;
    slot.grouping = "array";
    slot.group_identity = "array:0";
    slot.array_identity = 0;
    slot.frequency_hz = 150.0e9;
    identity.ordered_slots.push_back(slot);
    products.bundle_identity = identity;
    products.identity_admitted = true;
    realized.normalization.support_algorithm =
        mapmaking::science_map_normalization_support_version;
    realized.normalization.coefficient_stage =
        products.is_coadd
            ? mapmaking::science_map_coadd_normalization_coefficient_stage
            : mapmaking::science_map_observation_normalization_coefficient_stage;
    realized.science_policy.support_algorithm =
        mapmaking::science_map_policy_support_version;
    realized.science_policy.coefficient_stage = products.coefficient_stage;
    realized.normalization.requested_cut = 0.1;
    realized.normalization.realized_cut = 0.1;
    realized.normalization.realized_threshold = 0.3;
    realized.normalization.selected_positive_value = 3.0;
    realized.normalization.positive_value_count = 3;
    realized.normalization.selected_zero_based_index = 2;
    realized.normalization.selected_index_available = true;
    realized.science_policy.requested_cut = 1.0;
    realized.science_policy.realized_cut = 1.0;
    realized.science_policy.realized_threshold = 3.0;
    realized.science_policy.selected_positive_value = 3.0;
    realized.science_policy.positive_value_count = 3;
    realized.science_policy.selected_zero_based_index = 2;
    realized.science_policy.selected_index_available = true;

    products.geometric_hits[0] << 1, 2, 3, 4;
    products.contributing_hits[0] << 0, 1, 2, 3;
    products.coadd_observation_count[0] << 0, 0, 0, 0;
    products.upstream_eligible_exposure[0] << 0.5, 1.0, 1.5, 2.0;
    products.retained_exposure[0] << 0.0, 1.0, 1.5, 2.0;
    products.normalization_support[0] << 0, 1, 1, 1;
    products.science_policy_support[0] << 0, 0, 1, 1;
    products.science_valid[0] << 0, 0, 1, 1;
    map->signal = {Eigen::MatrixXd::Ones(2, 2)};
    Eigen::MatrixXd weight(2, 2);
    weight << 0.0, 1.0, 3.0, 3.0;
    map->weight = {weight};
    map->coverage = {products.retained_exposure[0]};
    map->median_err = Eigen::VectorXd::Constant(1, 3.0);
    map->median_rms = Eigen::VectorXd::Constant(1, 4.0);
    map->wcs.ctype = identity.wcs.axis_types;
    map->wcs.cunit = identity.wcs.axis_units;
    map->wcs.crval = {123.25F, -45.5F};
    map->wcs.cdelt = {-1.0F / 3600.0F, 1.0F / 3600.0F};
    map->wcs.crpix = {0.5F, 0.5F};
    map->wcs.naxis = {2, 2};
    mapmaking::science_map_finalize_realized_product_facts(*map, 0);
    return map;
}

const CapturedHdu &captured_hdu(const CapturedFitsEntry &entry,
                                const std::string &name) {
    for (std::size_t i = 0; i < entry.images.size(); ++i) {
        if (entry.images[i].name == name) {
            return *entry.hdus[i];
        }
    }
    throw std::runtime_error("missing captured HDU " + name);
}

const CapturedImage &captured_image(const CapturedFitsEntry &entry,
                                    const std::string &name) {
    for (const auto &image : entry.images) {
        if (image.name == name) {
            return image;
        }
    }
    throw std::runtime_error("missing captured image " + name);
}

bool captured_has_image(const CapturedFitsEntry &entry,
                        const std::string &name) {
    for (const auto &image : entry.images) {
        if (image.name == name) {
            return true;
        }
    }
    return false;
}

std::size_t captured_image_count(const CapturedFitsEntry &entry,
                                 const std::string &name) {
    return static_cast<std::size_t>(std::count_if(
        entry.images.begin(), entry.images.end(),
        [&](const auto &image) { return image.name == name; }));
}

void set_noise_stack(
    mapmaking::MapBuffer &map,
    const std::vector<Eigen::MatrixXd> &realizations) {
    ASSERT_FALSE(realizations.empty());
    map.n_noise = static_cast<Eigen::Index>(realizations.size());
    map.noise.clear();
    map.noise.emplace_back(map.n_rows, map.n_cols, map.n_noise);
    for (Eigen::Index realization = 0; realization < map.n_noise;
         ++realization) {
        ASSERT_EQ(realizations[static_cast<std::size_t>(realization)].rows(),
                  map.n_rows);
        ASSERT_EQ(realizations[static_cast<std::size_t>(realization)].cols(),
                  map.n_cols);
        for (Eigen::Index row = 0; row < map.n_rows; ++row) {
            for (Eigen::Index col = 0; col < map.n_cols; ++col) {
                map.noise[0](row, col, realization) =
                    realizations[static_cast<std::size_t>(realization)](
                        row, col);
            }
        }
    }
}

std::shared_ptr<mapmaking::MapBuffer> make_noise_product_fixture(
    const Eigen::MatrixXd &signal, const Eigen::MatrixXd &weight,
    const std::vector<Eigen::MatrixXd> &realizations) {
    auto map = std::make_shared<mapmaking::MapBuffer>("noise-fixture");
    map->n_rows = signal.rows();
    map->n_cols = signal.cols();
    map->cov_cut = 0.0;
    map->signal = {signal};
    map->weight = {weight};
    set_noise_stack(*map, realizations);
    return map;
}

TEST(science_map_fits_products,
     conditional_stack_scatter_R1_is_descriptive_but_not_uncertainty) {
    const Eigen::MatrixXd signal = Eigen::MatrixXd::Constant(1, 1, 2.0);
    const Eigen::MatrixXd weight = Eigen::MatrixXd::Ones(1, 1);
    auto map = make_noise_product_fixture(
        signal, weight,
        {Eigen::MatrixXd::Constant(1, 1, 5.0)});

    map->calc_noise_products(Eigen::Index{0}, false, true);

    EXPECT_DOUBLE_EQ(map->noise_mean[0](0, 0), 5.0);
    EXPECT_DOUBLE_EQ(map->noise_variance[0](0, 0), 0.0);
    EXPECT_EQ(map->noise_stack_scatter_valid(0), 1);
    EXPECT_EQ(map->noise_uncertainty_use_valid(0), 0);
    EXPECT_EQ(map->noise_weight_scale_valid(0), 0);
    EXPECT_TRUE(std::isnan(map->noise_weight_scale(0)));
    EXPECT_TRUE(std::isnan(map->sig2noise_pixel[0](0, 0)));
    EXPECT_TRUE(std::isnan(map->point_source_uncertainty[0](0, 0)));
    EXPECT_TRUE(std::isnan(map->sig2noise_point_source[0](0, 0)));

    auto required_scale = make_noise_product_fixture(
        signal, weight,
        {Eigen::MatrixXd::Constant(1, 1, 5.0)});
    EXPECT_THROW(required_scale->calc_noise_products(
                     Eigen::Index{0}, true, true),
                 std::runtime_error);

    auto uncentered = make_noise_product_fixture(
        signal, weight,
        {Eigen::MatrixXd::Constant(1, 1, 5.0)});
    EXPECT_THROW(uncentered->calc_noise_products(
                     Eigen::Index{0}, false, false),
                 std::invalid_argument);
}

TEST(science_map_fits_products,
     conditional_stack_scatter_R2_uses_completed_R_normalization) {
    const Eigen::MatrixXd signal = Eigen::MatrixXd::Constant(1, 1, 2.0);
    const Eigen::MatrixXd weight = Eigen::MatrixXd::Constant(1, 1, 0.25);
    auto map = make_noise_product_fixture(
        signal, weight,
        {Eigen::MatrixXd::Constant(1, 1, -2.0),
         Eigen::MatrixXd::Constant(1, 1, 2.0)});

    map->calc_noise_products(Eigen::Index{0}, false, true);

    EXPECT_DOUBLE_EQ(map->noise_mean[0](0, 0), 0.0);
    EXPECT_DOUBLE_EQ(map->noise_variance[0](0, 0), 4.0);
    EXPECT_EQ(map->noise_uncertainty_use_valid(0), 1);
    EXPECT_EQ(map->noise_weight_scale_valid(0), 1);
    EXPECT_DOUBLE_EQ(map->noise_weight_median_ratio(0), 1.0);
    EXPECT_DOUBLE_EQ(map->noise_weight_scale(0), 1.0);
    EXPECT_DOUBLE_EQ(map->weight_empirical[0](0, 0), 0.25);
    EXPECT_DOUBLE_EQ(map->sig2noise_pixel[0](0, 0), 1.0);
    EXPECT_DOUBLE_EQ(map->point_source_uncertainty[0](0, 0), 2.0);
    EXPECT_DOUBLE_EQ(map->sig2noise_point_source[0](0, 0), 1.0);

    auto existing_use_only = make_noise_product_fixture(
        signal, Eigen::MatrixXd::Constant(1, 1, 0.5),
        {Eigen::MatrixXd::Constant(1, 1, -2.0),
         Eigen::MatrixXd::Constant(1, 1, 2.0)});
    existing_use_only->calc_noise_products(Eigen::Index{0}, true, true);
    EXPECT_DOUBLE_EQ(existing_use_only->weight_formal[0](0, 0), 0.5);
    EXPECT_DOUBLE_EQ(existing_use_only->noise_weight_scale(0), 0.5);
    EXPECT_DOUBLE_EQ(existing_use_only->weight[0](0, 0), 0.25);
}

TEST(science_map_fits_products,
     duplicate_complementary_and_simple_R2_designs_are_exact) {
    const Eigen::MatrixXd signal = Eigen::MatrixXd::Ones(1, 1);
    const Eigen::MatrixXd weight = Eigen::MatrixXd::Ones(1, 1);

    auto duplicate = make_noise_product_fixture(
        signal, weight,
        {Eigen::MatrixXd::Constant(1, 1, 3.0),
         Eigen::MatrixXd::Constant(1, 1, 3.0)});
    duplicate->calc_noise_products(Eigen::Index{0}, false, true);
    EXPECT_DOUBLE_EQ(duplicate->noise_variance[0](0, 0), 0.0);
    EXPECT_EQ(duplicate->noise_weight_scale_valid(0), 0);
    EXPECT_TRUE(std::isnan(duplicate->sig2noise_point_source[0](0, 0)));

    auto complementary = make_noise_product_fixture(
        signal, weight,
        {Eigen::MatrixXd::Constant(1, 1, -2.0),
         Eigen::MatrixXd::Constant(1, 1, 2.0)});
    complementary->calc_noise_products(Eigen::Index{0}, false, true);
    EXPECT_DOUBLE_EQ(complementary->noise_variance[0](0, 0), 4.0);

    auto simple = make_noise_product_fixture(
        signal, weight,
        {Eigen::MatrixXd::Constant(1, 1, 0.0),
         Eigen::MatrixXd::Constant(1, 1, 2.0)});
    simple->calc_noise_products(Eigen::Index{0}, false, true);
    EXPECT_DOUBLE_EQ(simple->noise_mean[0](0, 0), 1.0);
    EXPECT_DOUBLE_EQ(simple->noise_variance[0](0, 0), 1.0);
}

TEST(science_map_fits_products,
     empty_scale_calibration_region_is_unavailable_and_fails_closed) {
    const Eigen::MatrixXd signal = Eigen::MatrixXd::Ones(1, 1);
    const Eigen::MatrixXd zero_weight = Eigen::MatrixXd::Zero(1, 1);
    const std::vector<Eigen::MatrixXd> realizations{
        Eigen::MatrixXd::Constant(1, 1, -1.0),
        Eigen::MatrixXd::Constant(1, 1, 1.0)};
    auto diagnostic = make_noise_product_fixture(
        signal, zero_weight, realizations);

    diagnostic->calc_noise_products(Eigen::Index{0}, false, true);
    EXPECT_EQ(diagnostic->noise_valid_pixels(0), 0.0);
    EXPECT_EQ(diagnostic->noise_weight_scale_valid(0), 0);
    EXPECT_TRUE(std::isnan(diagnostic->noise_weight_median_ratio(0)));
    EXPECT_TRUE(std::isnan(diagnostic->noise_weight_scale(0)));
    EXPECT_TRUE(std::isnan(diagnostic->sig2noise_pixel[0](0, 0)));

    auto required_scale = make_noise_product_fixture(
        signal, zero_weight, realizations);
    EXPECT_THROW(required_scale->calc_noise_products(
                     Eigen::Index{0}, true, true),
                 std::runtime_error);
}

TEST(science_map_fits_products,
     fixed_projection_preserves_two_pixel_covariance_without_dense_matrix) {
    Eigen::MatrixXd signal = Eigen::MatrixXd::Zero(1, 2);
    Eigen::MatrixXd weight = Eigen::MatrixXd::Ones(1, 2);
    Eigen::MatrixXd plus = Eigen::MatrixXd::Ones(1, 2);
    Eigen::MatrixXd minus = -Eigen::MatrixXd::Ones(1, 2);
    auto map = make_noise_product_fixture(signal, weight, {plus, minus});
    map->calc_noise_products(Eigen::Index{0}, false, true);

    Eigen::MatrixXd aperture = Eigen::MatrixXd::Ones(1, 2);
    const double projected_scatter =
        map->calc_fixed_projection_stack_scatter(0, aperture);
    const double diagonal_only = map->noise_variance[0].sum();
    EXPECT_DOUBLE_EQ(diagonal_only, 2.0);
    EXPECT_DOUBLE_EQ(projected_scatter, 4.0);
    EXPECT_DOUBLE_EQ(
        map->calc_fixed_projection_stack_scatter(0, aperture, 2.0),
        1.0);

    Eigen::MatrixXd first(1, 2);
    first << 2.0, 0.0;
    Eigen::MatrixXd second(1, 2);
    second << 0.0, 2.0;
    auto template_map = make_noise_product_fixture(
        signal, weight, {first, second});
    Eigen::MatrixXd fixed_template(1, 2);
    fixed_template << 0.5, -0.5;
    EXPECT_DOUBLE_EQ(
        template_map->calc_fixed_projection_stack_scatter(
            0, fixed_template),
        1.0);
    EXPECT_THROW(
        template_map->calc_fixed_projection_stack_scatter(
            0, fixed_template, 0.0),
        std::invalid_argument);
}

TEST(science_map_fits_products,
     filtered_scatter_validity_distinguishes_exact_failure_reasons) {
    const Eigen::MatrixXd finite_scatter =
        Eigen::MatrixXd::Ones(2, 2);
    Eigen::MatrixXd nonfinite_scatter =
        Eigen::MatrixXd::Constant(
            2, 2, std::numeric_limits<double>::quiet_NaN());
    mapmaking::ScienceMapMaskPlane supported =
        mapmaking::ScienceMapMaskPlane::Ones(2, 2);
    mapmaking::ScienceMapMaskPlane unsupported =
        mapmaking::ScienceMapMaskPlane::Zero(2, 2);
    Eigen::MatrixXd finite_only_off_support(2, 2);
    finite_only_off_support <<
        1.0, 2.0,
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::quiet_NaN();
    mapmaking::ScienceMapMaskPlane mixed_support(2, 2);
    mixed_support << 0, 0, 1, 1;

    auto validity = citlali::pipeline::filtered_scatter_validity(
        1, finite_scatter, 1.0, &supported);
    EXPECT_FALSE(validity.available);
    EXPECT_STREQ(validity.status, "R_lt_2");

    validity = citlali::pipeline::filtered_scatter_validity(
        2, nonfinite_scatter, 1.0, &supported);
    EXPECT_FALSE(validity.available);
    EXPECT_STREQ(validity.status, "scatter_unavailable_or_nonfinite");

    validity = citlali::pipeline::filtered_scatter_validity(
        2, finite_scatter, 0.0, &supported);
    EXPECT_FALSE(validity.available);
    EXPECT_STREQ(validity.status, "response_invalid");

    validity = citlali::pipeline::filtered_scatter_validity(
        2, finite_scatter, 1.0, &unsupported);
    EXPECT_FALSE(validity.available);
    EXPECT_STREQ(validity.status, "support_invalid");

    validity = citlali::pipeline::filtered_scatter_validity(
        2, finite_only_off_support, 1.0, &mixed_support);
    EXPECT_FALSE(validity.available);
    EXPECT_STREQ(validity.status, "scatter_unavailable_or_nonfinite");

    validity = citlali::pipeline::filtered_scatter_validity(
        2, finite_scatter, 1.0, &supported);
    EXPECT_TRUE(validity.available);
    EXPECT_STREQ(
        validity.status, "available_where_finite_on_valid_support");
}

TEST(science_map_fits_products,
     mixed_filtered_scatter_fails_closed_with_exact_reason) {
    auto map = make_science_map_buffer(false);
    set_noise_stack(
        *map,
        {Eigen::MatrixXd::Constant(2, 2, -2.0),
         Eigen::MatrixXd::Constant(2, 2, 2.0)});
    mapmaking::science_map_finalize_realized_product_facts(*map, 0);
    map->calc_noise_products(Eigen::Index{0}, false, true);
    map->freeze_raw_science_parent();

    const double unavailable =
        std::numeric_limits<double>::quiet_NaN();
    map->point_source_uncertainty[0] <<
        1.0, 2.0, unavailable, unavailable;
    map->sig2noise_point_source[0] << 10.0, 20.0, 30.0, 40.0;

    CapturedFitsEntry output;
    DummyWcs wcs;
    citlali::pipeline::add_coverage_support_image_hdus(
        output, map, 0, "", "I", wcs, 2000.0, true, true, false,
        science_map_test_logger());

    const auto &scatter =
        captured_image(output, "point_source_uncertainty_I");
    const auto &ratio =
        captured_image(output, "sig2noise_point_source_I");
    ASSERT_EQ(scatter.values.size(), 4U);
    ASSERT_EQ(ratio.values.size(), 4U);
    EXPECT_TRUE(std::all_of(
        scatter.values.begin(), scatter.values.end(),
        [](double value) { return std::isnan(value); }));
    EXPECT_TRUE(std::all_of(
        ratio.values.begin(), ratio.values.end(),
        [](double value) { return std::isnan(value); }));
    EXPECT_EQ(
        captured_hdu(output, "point_source_uncertainty_I")
            .keys.at("NOIVALID"),
        "scatter_unavailable_or_nonfinite");
    EXPECT_EQ(
        captured_hdu(output, "sig2noise_point_source_I")
            .keys.at("NOIVALID"),
        "scatter_unavailable_or_nonfinite");
}

TEST(science_map_fits_products,
     retains_one_compatible_noise_plane_with_canonical_identity_metadata) {
    auto map = make_science_map_buffer(false);
    set_noise_stack(
        *map,
        {Eigen::MatrixXd::Constant(2, 2, -2.0),
         Eigen::MatrixXd::Constant(2, 2, 2.0)});
    map->science_products.bundle_identity->required_companions = {
        "noise_realization_0_I", "noise_realization_1_I"};
    mapmaking::science_map_finalize_realized_product_facts(*map, 0);
    map->calc_noise_products(Eigen::Index{0}, false, true);
    ASSERT_EQ(map->noise_weight_scale_valid(0), 1);
    CapturedFitsEntry primary;
    CapturedFitsEntry raw_support;
    DummyWcs wcs;

    citlali::pipeline::add_primary_map_image_hdus(
        primary, map, 0, "", "I", wcs, 2000.0, false, true, false,
        false, false, science_map_test_logger());
    citlali::pipeline::add_coverage_support_image_hdus(
        raw_support, map, 0, "", "I", wcs, 2000.0, false, true, false,
        science_map_test_logger());

    EXPECT_FALSE(captured_has_image(
        primary, "conditional_stack_scatter_I"));
    ASSERT_TRUE(captured_has_image(primary, "noise_variance_I"));
    const auto &scatter = captured_hdu(primary, "noise_variance_I").keys;
    EXPECT_EQ(scatter.at("ESTTYPE"),
              "conditional_finite_stack_scatter");
    EXPECT_EQ(scatter.at("NOIPKG"), "citlali-noise-products");
    EXPECT_EQ(scatter.at("NOIPROV"),
              "noise_products_provenance.yaml");
    EXPECT_EQ(scatter.at("NOIPRID"),
              "conditional_finite_stack_scatter");
    EXPECT_EQ(scatter.at("NOIPVER"), "SCI-NOI-002-v1");
    EXPECT_EQ(scatter.at("NOIDGST"),
              citlali::pipeline::noise_product_semantic_digest(
                  citlali::pipeline::
                      noise_conditional_stack_scatter_product_id));
    EXPECT_EQ(scatter.find("NOIRCOMP"), scatter.end());
    EXPECT_EQ(scatter.at("DEPRCATD"), "true");
    EXPECT_EQ(scatter.find("ALIASOF"), scatter.end());

    EXPECT_FALSE(captured_has_image(
        raw_support, "coefficient_standardized_signal_I"));
    const auto &standardized = captured_hdu(
        raw_support, "sig2noise_I").keys;
    EXPECT_EQ(standardized.at("ESTTYPE"),
              "coefficient_standardized_signal");
    EXPECT_EQ(standardized.at("SIGSTAT"), "not_significance");
    EXPECT_EQ(standardized.at("NOIPRID"),
              "coefficient_standardized_signal");
    EXPECT_EQ(standardized.find("ALIASOF"), standardized.end());
    EXPECT_EQ(captured_image_count(raw_support, "sig2noise_I"), 1U);
    EXPECT_FALSE(captured_has_image(raw_support, "sig2noise_pixel_I"));

    map->freeze_raw_science_parent();
    CapturedFitsEntry filtered_support;
    citlali::pipeline::add_coverage_support_image_hdus(
        filtered_support, map, 0, "", "I", wcs, 2000.0, true, true,
        false, science_map_test_logger());

    EXPECT_EQ(captured_image_count(filtered_support, "sig2noise_I"), 1U);
    EXPECT_FALSE(captured_has_image(
        filtered_support, "sig2noise_pixel_I"));
    EXPECT_FALSE(captured_has_image(
        filtered_support, "coefficient_standardized_signal_I"));
    EXPECT_FALSE(captured_has_image(
        filtered_support, "filtered_pixel_stack_scatter_I"));
    const auto &filtered_scatter = captured_hdu(
        filtered_support, "point_source_uncertainty_I").keys;
    EXPECT_EQ(filtered_scatter.at("ESTTYPE"),
              "filtered_pixel_stack_scatter");
    EXPECT_EQ(filtered_scatter.at("NOIPRID"),
              "filtered_pixel_stack_scatter");
    EXPECT_NE(filtered_scatter.at("NOIRESTR").find(
                  "strict_parity_pending_FLT"),
              std::string::npos);
    EXPECT_EQ(filtered_scatter.find("ALIASOF"), filtered_scatter.end());
    EXPECT_EQ(filtered_scatter.at("NOIVALID"),
              "available_where_finite_on_valid_support");
    EXPECT_FALSE(captured_has_image(
        filtered_support, "conditional_stack_scatter_ratio_I"));
    const auto &ratio = captured_hdu(
        filtered_support, "sig2noise_point_source_I").keys;
    EXPECT_EQ(ratio.at("ESTTYPE"),
              "conditional_stack_scatter_ratio");
    EXPECT_EQ(ratio.at("SIGSTAT"), "not_significance");
    EXPECT_EQ(ratio.at("NOIPRID"),
              "conditional_stack_scatter_ratio");
    EXPECT_EQ(ratio.find("ALIASOF"), ratio.end());
    EXPECT_EQ(
        ratio.at("NOIVALID"),
        "available_where_finite_positive_denominator_on_valid_support");
}

TEST(science_map_fits_products, writes_canonical_typed_planes_and_aliases) {
    auto map = make_science_map_buffer();
    CapturedFitsEntry output;
    DummyWcs wcs;

    citlali::pipeline::add_science_map_product_image_hdus(
        output, map, 0, "", "I", wcs, 2000.0,
        science_map_test_logger());

    ASSERT_EQ(output.images.size(), 10U);
    EXPECT_EQ(captured_image(output, "geometric_hits_I").data_type, "int64");
    EXPECT_EQ(captured_image(output, "contributing_hits_I").data_type,
              "int64");
    EXPECT_EQ(captured_image(output, "coadd_observation_count_I").data_type,
              "int64");
    EXPECT_EQ(captured_image(output, "upstream_eligible_exposure_I").data_type,
              "float64");
    EXPECT_EQ(captured_image(output, "retained_exposure_I").data_type,
              "float64");
    EXPECT_EQ(captured_image(output, "normalization_support_I").data_type,
              "uint8");
    EXPECT_EQ(captured_image(output, "science_policy_support_I").data_type,
              "uint8");
    EXPECT_EQ(captured_image(output, "science_valid_I").data_type, "uint8");
    EXPECT_EQ(captured_image(output, "coverage_I").data_type, "float64");
    EXPECT_EQ(captured_image(output, "coverage_bool_I").data_type, "uint8");

    const auto &valid = captured_hdu(output, "science_valid_I").keys;
    EXPECT_EQ(valid.at("DATTYP"), "uint8");
    EXPECT_EQ(valid.at("VALAUTH"), "true");
    EXPECT_EQ(valid.at("ESTTYPE"), valid.at("TYPE"));

    const auto &coverage = captured_hdu(output, "coverage_I").keys;
    EXPECT_EQ(coverage.at("BUNIT"), "detector s");
    EXPECT_EQ(coverage.at("ALIASOF"), "retained_exposure_I");
    EXPECT_EQ(coverage.at("DEPRCATD"), "false");
    EXPECT_EQ(coverage.at("VALAUTH"), "false");

    const auto &coverage_bool =
        captured_hdu(output, "coverage_bool_I").keys;
    EXPECT_EQ(coverage_bool.at("ALIASOF"), "science_policy_support_I");
    EXPECT_EQ(coverage_bool.at("DEPRCATD"), "true");
    EXPECT_EQ(coverage_bool.at("VALAUTH"), "false");
    EXPECT_EQ(coverage_bool.at("WTTHRESH"), "3");
}

TEST(science_map_fits_products,
     jinc_publishes_formal_weight_support_coverage_and_kernel_truth) {
    auto map = std::make_shared<mapmaking::MapBuffer>("omb");
    map->n_rows = 2;
    map->n_cols = 2;
    map->n_noise = 0;
    map->sig_unit = "mJy/beam";
    map->signal = {Eigen::MatrixXd::Ones(2, 2)};
    map->weight = {Eigen::MatrixXd::Constant(2, 2, 2.0)};
    map->coverage = {Eigen::MatrixXd::Constant(2, 2, 7.5)};
    map->median_err = Eigen::VectorXd::Ones(1);
    map->jinc_products.allocate(1, 2, 2);
    map->jinc_products.formal_support[0] << 1, 0, 1, 1;
    map->science_products.allocate(
        1, 2, 2, false, false, false,
        "method-specific contribution predicate unavailable");
    CapturedFitsEntry primary;
    CapturedFitsEntry support;
    DummyWcs wcs;

    citlali::pipeline::add_primary_map_image_hdus(
        primary, map, 0, "", "I", wcs, 2000.0, false, false, false,
        true, true, science_map_test_logger());
    citlali::pipeline::add_coverage_support_image_hdus(
        support, map, 0, "", "I", wcs, 2000.0, false, false, true,
        science_map_test_logger());

    const auto &weight = captured_hdu(primary, "weight_I").keys;
    EXPECT_EQ(weight.at("JNCROLE"), "formal_mapmaker");
    EXPECT_EQ(weight.at("ESTTYPE"), "conditional_formal_JINC_C2_over_Q");
    EXPECT_EQ(weight.at("COVSTAT"), "unavailable");
    EXPECT_EQ(captured_image_count(support, "coverage_I"), 1U);
    EXPECT_EQ(captured_image_count(support, "coverage_bool_I"), 1U);
    const auto &coverage = captured_hdu(support, "coverage_I").keys;
    EXPECT_EQ(coverage.at("BUNIT"), "s");
    EXPECT_EQ(coverage.at("ESTTYPE"), mapmaking::jinc_coverage_identity);
    EXPECT_EQ(coverage.at("JNCSUP"), "formal_support_only");
    const auto &formal_support =
        captured_hdu(support, "coverage_bool_I").keys;
    EXPECT_EQ(formal_support.at("VALAUTH"), "true");
    EXPECT_EQ(formal_support.at("ESTTYPE"),
              mapmaking::jinc_formal_support_identity);
    EXPECT_EQ(formal_support.at("JNCCOND"),
              mapmaking::jinc_conditioning_identity);
    EXPECT_FALSE(captured_has_image(support, "science_valid_I"));

    CapturedHdu kernel;
    citlali::pipeline::add_jinc_kernel_map_metadata(kernel, map->sig_unit);
    EXPECT_EQ(kernel.keys.at("ESTTYPE"),
              "processing_filtered_template_JINC_K_over_C");
    EXPECT_EQ(kernel.keys.at("JNCCNTR"), mapmaking::jinc_kernel_identity);
}

TEST(science_map_fits_products, skips_products_declared_unavailable) {
    auto map = make_science_map_buffer(false);
    CapturedFitsEntry output;
    DummyWcs wcs;

    citlali::pipeline::add_science_map_product_image_hdus(
        output, map, 0, "", "I", wcs, 2000.0,
        science_map_test_logger());

    EXPECT_TRUE(captured_has_image(output, "contributing_hits_I"));
    EXPECT_FALSE(captured_has_image(output, "coadd_observation_count_I"));
    EXPECT_TRUE(captured_has_image(output, "science_valid_I"));
}

TEST(science_map_fits_products,
     supported_output_bundle_rejects_all_unavailable_or_missing_inventory) {
    auto map = make_science_map_buffer(false);
    EXPECT_TRUE(citlali::pipeline::science_map_supported_output_bundle_complete(
        map->science_products, map->signal.size(), map->n_rows,
        map->n_cols));

    map->science_products.realized[0].product_available.fill(false);
    EXPECT_FALSE(citlali::pipeline::science_map_supported_output_bundle_complete(
        map->science_products, map->signal.size(), map->n_rows,
        map->n_cols));

    map = make_science_map_buffer(false);
    map->science_products.science_valid.clear();
    EXPECT_FALSE(citlali::pipeline::science_map_supported_output_bundle_complete(
        map->science_products, map->signal.size(), map->n_rows,
        map->n_cols));
}

TEST(science_map_fits_products,
     coadd_writes_f010_hierarchy_without_significance_products) {
    auto map = make_science_map_buffer();
    map->science_products.is_coadd = true;
    map->freeze_raw_science_parent();
    CapturedFitsEntry output;
    DummyWcs wcs;

    EXPECT_NO_THROW(citlali::pipeline::add_coverage_support_image_hdus(
        output, map, 0, "", "I", wcs, 2000.0, true, true, true,
        science_map_test_logger()));

    EXPECT_TRUE(captured_has_image(output, "science_valid_I"));
    EXPECT_FALSE(captured_has_image(output, "formal_standardized_signal_I"));
    EXPECT_FALSE(captured_has_image(
        output, "conditional_stack_scatter_I"));
    EXPECT_FALSE(captured_has_image(
        output, "coefficient_standardized_signal_I"));
    EXPECT_FALSE(captured_has_image(output, "sig2noise_I"));
    EXPECT_FALSE(captured_has_image(output, "sig2noise_pixel_I"));
    EXPECT_FALSE(captured_has_image(output, "point_source_flux_I"));
    EXPECT_FALSE(captured_has_image(output, "point_source_uncertainty_I"));
    EXPECT_FALSE(captured_has_image(
        output, "filtered_pixel_stack_scatter_I"));
    EXPECT_FALSE(captured_has_image(
        output, "conditional_stack_scatter_ratio_I"));
    EXPECT_FALSE(captured_has_image(output, "sig2noise_point_source_I"));
}

TEST(science_map_fits_products,
     selected_frozen_coadd_authority_controls_output_family) {
    auto map = make_science_map_buffer();
    map->freeze_raw_science_parent();
    map->science_products.is_coadd = false;
    CapturedFitsEntry output;
    DummyWcs wcs;

    EXPECT_NO_THROW(citlali::pipeline::add_coverage_support_image_hdus(
        output, map, 0, "", "I", wcs, 2000.0, true, false, true,
        science_map_test_logger()));

    EXPECT_TRUE(captured_has_image(output, "science_valid_I"));
    EXPECT_FALSE(captured_has_image(output, "formal_standardized_signal_I"));
    EXPECT_FALSE(captured_has_image(output, "sig2noise_I"));
}

TEST(science_map_fits_products,
     coadd_primary_weight_omits_uncertainty_metadata) {
    auto map = make_science_map_buffer();
    map->science_products.is_coadd = true;
    CapturedFitsEntry output;
    DummyWcs wcs;

    citlali::pipeline::add_primary_map_image_hdus(
        output, map, 0, "", "I", wcs, 2000.0, false, false, false,
        true, true, science_map_test_logger());

    const auto &weight = captured_hdu(output, "weight_I").keys;
    EXPECT_EQ(weight.at("PRECSTAT"), "not_established");
    EXPECT_EQ(weight.at("COVSTAT"), "unavailable");
    EXPECT_EQ(weight.find("MEDERR"), weight.end());
}

TEST(science_map_fits_products, rejects_nonidentical_coverage_alias) {
    auto map = make_science_map_buffer();
    map->coverage[0](0, 0) = -0.0;
    map->science_products.retained_exposure[0](0, 0) = 0.0;
    CapturedFitsEntry output;
    DummyWcs wcs;

    EXPECT_THROW(
        citlali::pipeline::add_science_map_product_image_hdus(
            output, map, 0, "", "I", wcs, 2000.0,
            science_map_test_logger()),
        citlali::error::Error);
    EXPECT_TRUE(output.images.empty());
}

TEST(science_map_fits_products,
     filtered_output_carries_immutable_raw_parent_after_live_mutation) {
    auto map = make_science_map_buffer(false);
    map->freeze_raw_science_parent();
    ASSERT_TRUE(map->raw_science_parent);
    const auto raw_digest =
        map->raw_science_parent->realized[0].raw_parent_digest;
    const auto raw_valid = map->raw_science_parent->science_valid[0];

    map->signal[0].setConstant(42.0);
    map->weight[0].setConstant(17.0);
    map->science_products.science_valid[0].setZero();
    map->refresh_science_products_after_coefficient_rescale(0);

    EXPECT_EQ(map->raw_science_parent->realized[0].raw_parent_digest,
              raw_digest);
    EXPECT_TRUE(citlali::pipeline::science_map_planes_bitwise_equal(
        map->raw_science_parent->science_valid[0], raw_valid));

    CapturedFitsEntry output;
    DummyWcs wcs;
    citlali::pipeline::add_science_map_product_image_hdus(
        output, map, 0, "", "I", wcs, 2000.0,
        science_map_test_logger(), true);
    const auto &valid = captured_hdu(output, "science_valid_I").keys;
    EXPECT_EQ(valid.at("RAWSTATE"), "immutable_input");
    EXPECT_EQ(valid.at("RAWPDGST"), raw_digest);
    const auto &coverage = captured_hdu(output, "coverage_I").keys;
    EXPECT_EQ(coverage.at("RAWPDGST"), raw_digest);
}

TEST(science_map_fits_products,
     filtered_output_without_frozen_raw_parent_fails_before_write) {
    auto map = make_science_map_buffer(false);
    CapturedFitsEntry output;
    DummyWcs wcs;
    EXPECT_THROW(
        citlali::pipeline::add_science_map_product_image_hdus(
            output, map, 0, "", "I", wcs, 2000.0,
            science_map_test_logger(), true),
        citlali::error::Error);
    EXPECT_TRUE(output.images.empty());
}

TEST(science_map_fits_products,
     missing_empirical_companions_fail_before_any_primary_or_f010_write) {
    auto map = make_science_map_buffer(false);
    DummyWcs wcs;

    CapturedFitsEntry primary_output;
    EXPECT_THROW(
        citlali::pipeline::add_primary_map_image_hdus(
            primary_output, map, 0, "", "I", wcs, 2000.0, true, true,
            false, false, false, science_map_test_logger()),
        citlali::error::Error);
    EXPECT_TRUE(primary_output.images.empty());

    CapturedFitsEntry support_output;
    EXPECT_THROW(
        citlali::pipeline::add_coverage_support_image_hdus(
            support_output, map, 0, "", "I", wcs, 2000.0, false, true,
            false, science_map_test_logger()),
        citlali::error::Error);
    EXPECT_TRUE(support_output.images.empty());
}

TEST(science_map_fits_products,
     missing_median_diagnostic_fails_before_primary_write) {
    auto map = make_science_map_buffer(false);
    map->median_err.resize(0);
    CapturedFitsEntry output;
    DummyWcs wcs;
    EXPECT_THROW(
        citlali::pipeline::add_primary_map_image_hdus(
            output, map, 0, "", "I", wcs, 2000.0, false, false,
            false, false, false, science_map_test_logger()),
        citlali::error::Error);
    EXPECT_TRUE(output.images.empty());
}

TEST(science_map_fits_products,
     products_off_observation_can_prepare_and_publish_median_diagnostic) {
    auto map = make_science_map_buffer(false);
    map->median_err.resize(0);
    map->calc_median_err();
    ASSERT_EQ(map->median_err.size(), 1);
    ASSERT_TRUE(std::isfinite(map->median_err(0)));

    CapturedFitsEntry output;
    DummyWcs wcs;
    EXPECT_NO_THROW(citlali::pipeline::add_primary_map_image_hdus(
        output, map, 0, "", "I", wcs, 2000.0, false, false, false,
        false, false, science_map_test_logger()));
    ASSERT_EQ(output.images.size(), 2U);
    const auto &weight = captured_hdu(output, "weight_I").keys;
    EXPECT_NE(weight.find("MEDERR"), weight.end());
}

TEST(science_map_fits_products, labels_weights_as_nonprecision_coefficients) {
    CapturedHdu hdu;
    citlali::pipeline::add_weight_map_metadata(
        hdu, "1/(mJy/beam)^2", false);

    EXPECT_EQ(hdu.keys.at("ESTTYPE"),
              "nonprecision_normalization_coefficient");
    EXPECT_EQ(hdu.keys.at("TYPE"), hdu.keys.at("ESTTYPE"));
    EXPECT_EQ(hdu.keys.at("PRECSTAT"), "not_established");
    EXPECT_EQ(hdu.keys.at("COVSTAT"), "unavailable");
    EXPECT_EQ(hdu.keys.at("CALTYPE"), "formal");
    EXPECT_EQ(hdu.keys.at("DESCRIP").find("inverse variance"),
              std::string::npos);
}

struct FitsFileCleanup {
    std::string path;
    ~FitsFileCleanup() { std::remove(path.c_str()); }
};

struct FitsDirectoryCleanup {
    std::filesystem::path path;
    ~FitsDirectoryCleanup() {
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }
};

void configure_production_writer_engine(Engine &engine) {
    engine.logger = science_map_test_logger();
    engine.typed_config.runtime.reduction_type =
        citlali::config::ReductionType::science;
    engine.runtime_config_provenance =
        citlali::config::make_runtime_config_provenance(
            engine.typed_config.runtime, false);
    engine.typed_config.mapmaking.enabled = true;
    engine.typed_config.mapmaking.method = citlali::config::MapMethod::naive;
    engine.typed_config.mapmaking.grouping =
        citlali::config::MapGrouping::array;
    engine.typed_config.coadd.enabled = true;
    engine.typed_config.noise.enabled = true;
    engine.typed_config.noise.n_noise_maps = 2;
    engine.typed_config.noise.write_realizations = true;
    engine.typed_config.noise.products_enabled = true;
    engine.typed_config.post_processing.map_filtering.enabled = false;

    engine.map_indices.n_maps = 1;
    engine.map_indices.maps_to_arrays.resize(1);
    engine.map_indices.maps_to_arrays.setZero();
    engine.map_indices.arrays_to_maps.resize(1);
    engine.map_indices.arrays_to_maps.setZero();
    engine.map_indices.maps_to_stokes.resize(1);
    engine.map_indices.maps_to_stokes.setZero();
    engine.calib.n_arrays = 1;
    engine.calib.arrays.resize(1);
    engine.calib.arrays.setZero();
    engine.omb.map_grouping = "array";
    engine.telescope.pixel_axes = "radec";
    engine.telescope.sim_obs = false;
    engine.telescope.tel_header["Header.Source.Epoch"] =
        Eigen::VectorXd::Constant(1, 2000.0);
    engine.rtcproc.run_polarization = false;
    engine.rtcproc.polarization.stokes_params.clear();
    engine.rtcproc.polarization.stokes_params[0] = "I";
}

std::shared_ptr<ScienceMapBufferFixture> make_production_science_map_buffer(
    const Engine &engine, bool coadd, Eigen::Index rows, Eigen::Index cols,
    const std::array<double, 2> &reference_pixel) {
    auto map = std::make_shared<ScienceMapBufferFixture>(
        coadd ? "cmb" : "omb");
    map->n_rows = rows;
    map->n_cols = cols;
    map->n_noise = 2;
    map->pixel_size_rad = 2.0 * ASEC_TO_RAD;
    map->sig_unit = "mJy/beam";
    map->map_grouping = "array";
    map->cov_cut = 1.0;
    map->science_products.allocate(1, rows, cols, coadd, true, true);

    auto &products = map->science_products;
    auto &realized = products.realized[0];
    mapmaking::ScienceMapBundleIdentity identity;
    identity.grouping = map->map_grouping;
    identity.signal_unit = map->sig_unit;
    identity.estimator_identity =
        mapmaking::science_map_coadd_estimator_version;
    identity.response_identity =
        citlali::pipeline::science_map_response_identity(
            engine.rtcproc.kernel, false);
    identity.required_companions = {
        "noise_realization_0_I", "noise_realization_1_I"};
    identity.rows = rows;
    identity.cols = cols;
    identity.wcs.coordinate_frame = "radec";
    identity.wcs.projection = "TAN";
    identity.wcs.axis_types = {"RA---TAN", "DEC--TAN"};
    identity.wcs.axis_units = {"deg", "deg"};
    identity.wcs.pixel_scale = {
        -0.00055555555555555556, 0.00055555555555555556};
    identity.wcs.reference_world = {
        187.046325, 44.093558300000005};
    identity.wcs.reference_pixel = {
        reference_pixel[0], reference_pixel[1]};
    identity.wcs.source_epoch = 2000.0;
    identity.wcs.orientation_rad = 0.0;
    mapmaking::ScienceMapSlotIdentity slot;
    slot.ordered_slot = 0;
    slot.grouping = "array";
    slot.group_identity = "array:0";
    slot.array_identity = 0;
    slot.stokes_identity = 0;
    slot.frequency_hz = engine.toltec_io.array_freq_map.at(0);
    identity.ordered_slots.push_back(slot);
    products.bundle_identity = identity;
    products.identity_admitted = true;

    realized.normalization.support_algorithm =
        mapmaking::science_map_normalization_support_version;
    realized.normalization.coefficient_stage = coadd
        ? mapmaking::science_map_coadd_normalization_coefficient_stage
        : mapmaking::science_map_observation_normalization_coefficient_stage;
    realized.normalization.requested_cut = 0.1;
    realized.normalization.realized_cut = 0.1;
    realized.normalization.realized_threshold = 0.001453413509532904;
    realized.normalization.selected_positive_value = 0.01453413509532904;
    realized.normalization.positive_value_count =
        static_cast<std::size_t>(rows * cols - 1);
    realized.normalization.selected_zero_based_index =
        realized.normalization.positive_value_count / 2;
    realized.normalization.selected_index_available = true;
    realized.science_policy.support_algorithm =
        mapmaking::science_map_policy_support_version;
    realized.science_policy.coefficient_stage =
        realized.normalization.coefficient_stage;
    realized.science_policy.requested_cut = 1.0;
    realized.science_policy.realized_cut = 1.0;
    realized.science_policy.realized_threshold = 0.01453413509532904;
    realized.science_policy.selected_positive_value = 0.01453413509532904;
    realized.science_policy.positive_value_count =
        realized.normalization.positive_value_count;
    realized.science_policy.selected_zero_based_index =
        realized.normalization.selected_zero_based_index;
    realized.science_policy.selected_index_available = true;

    map->signal.assign(1, Eigen::MatrixXd::Zero(rows, cols));
    map->weight.assign(1, Eigen::MatrixXd::Zero(rows, cols));
    map->coverage.assign(1, Eigen::MatrixXd::Zero(rows, cols));
    map->weight_formal.assign(1, Eigen::MatrixXd::Zero(rows, cols));
    map->noise_variance.assign(1, Eigen::MatrixXd::Zero(rows, cols));
    map->sig2noise_pixel.assign(1, Eigen::MatrixXd::Zero(rows, cols));
    map->noise.emplace_back(rows, cols, map->n_noise);
    map->noise[0].setZero();
    for (Eigen::Index row = 0; row < rows; ++row) {
        for (Eigen::Index col = 0; col < cols; ++col) {
            const bool supported = row != 0 || col != 0;
            products.geometric_hits[0](row, col) = 1;
            products.contributing_hits[0](row, col) = supported ? 1 : 0;
            products.coadd_observation_count[0](row, col) =
                coadd && supported ? 1 : 0;
            products.upstream_eligible_exposure[0](row, col) = 1.0;
            products.retained_exposure[0](row, col) = supported ? 1.0 : 0.0;
            products.normalization_support[0](row, col) = supported ? 1 : 0;
            products.science_policy_support[0](row, col) = supported ? 1 : 0;
            products.science_valid[0](row, col) = supported ? 1 : 0;
            map->signal[0](row, col) =
                supported ? 10.0 + row + 0.01 * col : 0.0;
            map->weight[0](row, col) =
                supported ? realized.science_policy.realized_threshold : 0.0;
            map->coverage[0](row, col) =
                products.retained_exposure[0](row, col);
            map->weight_formal[0](row, col) =
                supported ? 2.0 * map->weight[0](row, col) : 0.0;
            map->noise_variance[0](row, col) = supported ? 4.0 : 0.0;
            map->sig2noise_pixel[0](row, col) =
                supported ? map->signal[0](row, col) / 2.0 : 0.0;
            for (Eigen::Index realization = 0;
                 realization < map->n_noise; ++realization) {
                map->noise[0](row, col, realization) = supported
                    ? 100.0 * (realization + 1) + 10.0 * row + col
                    : 0.0;
            }
        }
    }
    map->median_err = Eigen::VectorXd::Constant(1, 1.0);
    map->median_rms = Eigen::VectorXd::Constant(1, 2.0);
    map->wcs.ctype = {"RA---TAN", "DEC--TAN", "FREQ", "STOKES"};
    map->wcs.cunit = {"deg", "deg", "Hz", "1"};
    map->wcs.crval = {0.0F, 0.0F, 0.0F, 0.0F};
    map->wcs.cdelt = {0.0F, 0.0F, 1.0F, 1.0F};
    map->wcs.crpix = {0.0F, 0.0F, 0.0F, 0.0F};
    map->wcs.naxis = {
        static_cast<int>(cols), static_cast<int>(rows), 1, 1};
    mapmaking::science_map_finalize_realized_product_facts(*map, 0);
    return map;
}

std::shared_ptr<ScienceMapBufferFixture> make_production_beammap_noise_buffer(
    Eigen::Index map_count) {
    auto map = std::make_shared<ScienceMapBufferFixture>("omb");
    map->n_rows = 2;
    map->n_cols = 3;
    map->n_noise = 2;
    map->pixel_size_rad = 2.0 * ASEC_TO_RAD;
    map->sig_unit = "mJy/beam";
    map->map_grouping = "detector";
    map->exposure_time = 1.0;
    map->science_products.allocate(
        map_count, map->n_rows, map->n_cols, false, false, false);
    map->signal.assign(
        static_cast<std::size_t>(map_count),
        Eigen::MatrixXd::Ones(map->n_rows, map->n_cols));
    map->weight.assign(
        static_cast<std::size_t>(map_count),
        Eigen::MatrixXd::Constant(map->n_rows, map->n_cols, 2.0));
    map->weight_formal.assign(
        static_cast<std::size_t>(map_count),
        Eigen::MatrixXd::Constant(map->n_rows, map->n_cols, 3.0));
    map->noise_variance.assign(
        static_cast<std::size_t>(map_count),
        Eigen::MatrixXd::Constant(map->n_rows, map->n_cols, 4.0));
    map->sig2noise_pixel.assign(
        static_cast<std::size_t>(map_count),
        Eigen::MatrixXd::Constant(map->n_rows, map->n_cols, 0.5));
    for (Eigen::Index map_index = 0; map_index < map_count; ++map_index) {
        map->noise.emplace_back(map->n_rows, map->n_cols, map->n_noise);
        map->noise.back().setConstant(
            static_cast<double>(map_index + 1));
    }
    map->median_err = Eigen::VectorXd::Ones(map_count);
    map->median_rms = Eigen::VectorXd::Constant(map_count, 2.0);
    map->noise_stack_scatter_valid = Eigen::VectorXi::Ones(map_count);
    map->noise_weight_scale_valid = Eigen::VectorXi::Ones(map_count);
    map->noise_weight_median_ratio = Eigen::VectorXd::Ones(map_count);
    map->noise_weight_scale = Eigen::VectorXd::Ones(map_count);
    map->noise_valid_pixels = Eigen::VectorXd::Constant(
        map_count, static_cast<double>(map->n_rows * map->n_cols));
    map->wcs.ctype = {"AZ---TAN", "EL---TAN", "FREQ", "STOKES"};
    map->wcs.cunit = {"deg", "deg", "Hz", "1"};
    map->wcs.crval = {0.0F, 0.0F, 0.0F, 0.0F};
    map->wcs.cdelt = {-0.001F, 0.001F, 1.0F, 1.0F};
    map->wcs.crpix = {1.0F, 1.0F, 0.0F, 0.0F};
    map->wcs.naxis = {
        static_cast<int>(map->n_cols), static_cast<int>(map->n_rows), 1, 1};
    return map;
}

void configure_production_beammap_writer(
    Beammap &beammap, const std::vector<int> &array_ids,
    const std::vector<int> &flags, Eigen::Index array_count) {
    configure_production_writer_engine(beammap);
    beammap.typed_config.runtime.reduction_type =
        citlali::config::ReductionType::beammap;
    beammap.typed_config.mapmaking.grouping =
        citlali::config::MapGrouping::detector;
    beammap.typed_config.coadd.enabled = false;
    beammap.typed_config.beammap.split_fits_by_flag.enabled = true;
    beammap.typed_config.beammap.split_fits_by_flag.flag_values = {0};
    beammap.noise_plan.reset_from_request(
        beammap.typed_config.noise, true);

    const auto map_count = static_cast<Eigen::Index>(array_ids.size());
    beammap.map_indices.n_maps = map_count;
    beammap.map_indices.maps_to_arrays.resize(map_count);
    beammap.map_indices.arrays_to_maps.resize(map_count);
    beammap.map_indices.maps_to_stokes.resize(map_count);
    beammap.map_indices.maps_to_stokes.setZero();
    for (Eigen::Index map_index = 0; map_index < map_count; ++map_index) {
        beammap.map_indices.maps_to_arrays(map_index) =
            array_ids[static_cast<std::size_t>(map_index)];
        beammap.map_indices.arrays_to_maps(map_index) =
            array_ids[static_cast<std::size_t>(map_index)];
    }

    beammap.calib.n_dets = map_count;
    beammap.calib.n_arrays = array_count;
    beammap.calib.arrays.resize(array_count);
    for (Eigen::Index array_index = 0; array_index < array_count;
         ++array_index) {
        beammap.calib.arrays(array_index) = array_index;
    }
    beammap.calib.run_hwpr = false;
    beammap.calib.apt_header_keys.clear();
    beammap.calib.apt_header_units.clear();
    beammap.calib.apt["flag"].resize(map_count);
    beammap.flag2 = Eigen::Matrix<uint16_t, Eigen::Dynamic, 1>::Zero(
        map_count);
    for (Eigen::Index map_index = 0; map_index < map_count; ++map_index) {
        beammap.calib.apt["flag"](map_index) =
            flags[static_cast<std::size_t>(map_index)];
    }
    for (Eigen::Index array_index = 0; array_index < array_count;
         ++array_index) {
        beammap.calib.array_fwhms[array_index] = {
            6.0 * ASEC_TO_RAD, 5.0 * ASEC_TO_RAD};
        beammap.calib.array_pas[array_index] = 0.0;
        beammap.calib.array_beam_areas[array_index] = 1.0;
    }
    beammap.telescope.fsmp = 1.0;
    beammap.telescope.source_name = "beammap-fixture";
    beammap.telescope.project_id = "SCI-NOI-002";
    beammap.telescope.obs_goal = "beammap";
}

struct FitsSpatialWcs {
    std::array<double, 2> cdelt{};
    std::array<double, 2> crpix{};
    std::array<double, 2> crval{};
    std::array<std::string, 2> ctype{};
    std::array<std::string, 2> cunit{};
    long cols = 0;
    long rows = 0;
};

double read_required_fits_double(fitsfile *file, const char *key) {
    double value = 0.0;
    int status = 0;
    if (fits_read_key(file, TDOUBLE, key, &value, nullptr, &status) != 0) {
        throw std::runtime_error(std::string{"missing FITS double key "} + key);
    }
    return value;
}

std::string read_required_fits_string(fitsfile *file, const char *key) {
    char value[FLEN_VALUE] = {};
    int status = 0;
    if (fits_read_key(file, TSTRING, key, value, nullptr, &status) != 0) {
        throw std::runtime_error(std::string{"missing FITS string key "} + key);
    }
    return value;
}

void move_to_required_image(fitsfile *file, const std::string &name) {
    int status = 0;
    if (fits_movnam_hdu(file, IMAGE_HDU, const_cast<char *>(name.c_str()), 0,
                       &status) != 0) {
        throw std::runtime_error("missing FITS image " + name);
    }
}

FitsSpatialWcs read_spatial_wcs(fitsfile *file, const std::string &name) {
    move_to_required_image(file, name);
    FitsSpatialWcs wcs;
    for (std::size_t axis = 0; axis < 2; ++axis) {
        const auto suffix = std::to_string(axis + 1);
        wcs.cdelt[axis] =
            read_required_fits_double(file, ("CDELT" + suffix).c_str());
        wcs.crpix[axis] =
            read_required_fits_double(file, ("CRPIX" + suffix).c_str());
        wcs.crval[axis] =
            read_required_fits_double(file, ("CRVAL" + suffix).c_str());
        wcs.ctype[axis] =
            read_required_fits_string(file, ("CTYPE" + suffix).c_str());
        wcs.cunit[axis] =
            read_required_fits_string(file, ("CUNIT" + suffix).c_str());
    }
    long axes[4] = {};
    int status = 0;
    if (fits_get_img_size(file, 4, axes, &status) != 0) {
        throw std::runtime_error("cannot read FITS image shape");
    }
    wcs.cols = axes[0];
    wcs.rows = axes[1];
    return wcs;
}

std::array<double, 2> inverse_tan_world(const FitsSpatialWcs &wcs,
                                        long row, long col) {
    const double deg_to_rad = M_PI / 180.0;
    const double xi =
        ((static_cast<double>(col) + 1.0) - wcs.crpix[0]) *
        wcs.cdelt[0] * deg_to_rad;
    const double eta =
        ((static_cast<double>(row) + 1.0) - wcs.crpix[1]) *
        wcs.cdelt[1] * deg_to_rad;
    const double ra0 = wcs.crval[0] * deg_to_rad;
    const double dec0 = wcs.crval[1] * deg_to_rad;
    const double denominator = std::cos(dec0) - eta * std::sin(dec0);
    const double ra = ra0 + std::atan2(xi, denominator);
    const double dec = std::atan2(
        std::sin(dec0) + eta * std::cos(dec0),
        std::hypot(denominator, xi));
    return {ra, dec};
}

double sky_separation_arcsec(const std::array<double, 2> &lhs,
                             const std::array<double, 2> &rhs) {
    const double half_delta_ra = (lhs[0] - rhs[0]) / 2.0;
    const double half_delta_dec = (lhs[1] - rhs[1]) / 2.0;
    const double haversine =
        std::sin(half_delta_dec) * std::sin(half_delta_dec) +
        std::cos(lhs[1]) * std::cos(rhs[1]) *
            std::sin(half_delta_ra) * std::sin(half_delta_ra);
    return 2.0 * std::asin(std::sqrt(std::clamp(haversine, 0.0, 1.0))) *
        (180.0 / M_PI) * 3600.0;
}

double maximum_wcs_separation_arcsec(
    const mapmaking::ScienceMapWcsIdentity &typed,
    const FitsSpatialWcs &physical) {
    FitsSpatialWcs typed_wcs;
    typed_wcs.cdelt = {typed.pixel_scale[0], typed.pixel_scale[1]};
    typed_wcs.crpix = {
        typed.reference_pixel[0] + 1.0,
        typed.reference_pixel[1] + 1.0};
    typed_wcs.crval = {typed.reference_world[0], typed.reference_world[1]};
    double maximum = 0.0;
    for (long row = 0; row < physical.rows; ++row) {
        for (long col = 0; col < physical.cols; ++col) {
            maximum = std::max(
                maximum,
                sky_separation_arcsec(
                    inverse_tan_world(typed_wcs, row, col),
                    inverse_tan_world(physical, row, col)));
        }
    }
    return maximum;
}

TEST(science_map_fits_products, preserves_native_fits_scalar_types) {
    const auto nonce = std::chrono::high_resolution_clock::now()
                           .time_since_epoch()
                           .count();
    const std::string base =
        (std::filesystem::temp_directory_path() /
         ("citlali-science-map-fits-types-" + std::to_string(nonce)))
            .string();
    FitsFileCleanup cleanup{base + ".fits"};

    using FitsOutput = fitsIO<file_type_enum::write_fits, CCfits::ExtHDU *>;
    FitsOutput output{base};
    Eigen::Matrix<std::int64_t, Eigen::Dynamic, Eigen::Dynamic> counts(1, 3);
    counts << -((std::int64_t{1} << 54) + 7), 17,
        (std::int64_t{1} << 54) + 3;
    Eigen::Matrix<std::uint8_t, Eigen::Dynamic, Eigen::Dynamic> mask(1, 3);
    mask << 0, 1, 255;
    Eigen::MatrixXd values(1, 3);
    values << -2.5, 0.0, 7.25;
    output.add_hdu("counts", counts);
    output.add_hdu("mask", mask);
    output.add_hdu("values", values);
    output.pfits.reset();

    fitsfile *file = nullptr;
    int status = 0;
    ASSERT_EQ(fits_open_file(&file, cleanup.path.c_str(), READONLY, &status), 0);

    auto move_to_image = [&](const char *name, int expected_bitpix) {
        ASSERT_EQ(fits_movnam_hdu(file, IMAGE_HDU,
                                  const_cast<char *>(name), 0, &status),
                  0);
        int bitpix = 0;
        ASSERT_EQ(fits_get_img_type(file, &bitpix, &status), 0);
        EXPECT_EQ(bitpix, expected_bitpix);
    };

    move_to_image("counts", LONGLONG_IMG);
    long long count_values[3] = {};
    int any_null = 0;
    ASSERT_EQ(fits_read_img(file, TLONGLONG, 1, 3, nullptr, count_values,
                            &any_null, &status),
              0);
    EXPECT_EQ(count_values[0], static_cast<long long>(counts(0, 2)));
    EXPECT_EQ(count_values[1], static_cast<long long>(counts(0, 1)));
    EXPECT_EQ(count_values[2], static_cast<long long>(counts(0, 0)));

    move_to_image("mask", BYTE_IMG);
    unsigned char mask_values[3] = {};
    ASSERT_EQ(fits_read_img(file, TBYTE, 1, 3, nullptr, mask_values,
                            &any_null, &status),
              0);
    EXPECT_EQ(mask_values[0], 255);
    EXPECT_EQ(mask_values[1], 1);
    EXPECT_EQ(mask_values[2], 0);

    move_to_image("values", DOUBLE_IMG);
    double double_values[3] = {};
    ASSERT_EQ(fits_read_img(file, TDOUBLE, 1, 3, nullptr, double_values,
                            &any_null, &status),
              0);
    EXPECT_DOUBLE_EQ(double_values[0], values(0, 2));
    EXPECT_DOUBLE_EQ(double_values[1], values(0, 1));
    EXPECT_DOUBLE_EQ(double_values[2], values(0, 0));

    EXPECT_EQ(fits_close_file(file, &status), 0);
}

TEST(science_map_fits_products,
     round_trips_complete_f010_bundle_metadata_aliases_and_wcs) {
    const auto nonce = std::chrono::high_resolution_clock::now()
                           .time_since_epoch()
                           .count();
    const std::string base =
        (std::filesystem::temp_directory_path() /
         ("citlali-science-map-f010-bundle-" + std::to_string(nonce)))
            .string();
    FitsFileCleanup cleanup{base + ".fits"};
    using FitsOutput = fitsIO<file_type_enum::write_fits, CCfits::ExtHDU *>;
    FitsOutput output{base};
    auto map = make_science_map_buffer(true);

    citlali::pipeline::add_science_map_product_image_hdus(
        output, map, 0, "", "I", map->wcs, 2000.0,
        science_map_test_logger());
    output.pfits.reset();

    fitsfile *file = nullptr;
    int status = 0;
    ASSERT_EQ(fits_open_file(&file, cleanup.path.c_str(), READONLY, &status), 0);
    const std::vector<std::pair<std::string, int>> products = {
        {"geometric_hits_I", LONGLONG_IMG},
        {"contributing_hits_I", LONGLONG_IMG},
        {"coadd_observation_count_I", LONGLONG_IMG},
        {"upstream_eligible_exposure_I", DOUBLE_IMG},
        {"retained_exposure_I", DOUBLE_IMG},
        {"normalization_support_I", BYTE_IMG},
        {"science_policy_support_I", BYTE_IMG},
        {"science_valid_I", BYTE_IMG},
        {"coverage_I", DOUBLE_IMG},
        {"coverage_bool_I", BYTE_IMG},
    };
    auto read_string_key = [&](const char *key) {
        char value[FLEN_VALUE] = {};
        char comment[FLEN_COMMENT] = {};
        EXPECT_EQ(fits_read_key(file, TSTRING, key, value, comment, &status),
                  0);
        return std::string(value);
    };
    for (const auto &[name, expected_bitpix] : products) {
        ASSERT_EQ(fits_movnam_hdu(file, IMAGE_HDU,
                                  const_cast<char *>(name.c_str()), 0,
                                  &status),
                  0)
            << name;
        int bitpix = 0;
        ASSERT_EQ(fits_get_img_type(file, &bitpix, &status), 0) << name;
        EXPECT_EQ(bitpix, expected_bitpix) << name;
        EXPECT_EQ(read_string_key("CTYPE1"), "RA---TAN") << name;
        EXPECT_EQ(read_string_key("CUNIT1"), "deg") << name;
        double value = 0.0;
        ASSERT_EQ(fits_read_key(file, TDOUBLE, "CRVAL1", &value, nullptr,
                                &status),
                  0)
            << name;
        EXPECT_DOUBLE_EQ(value, 123.25) << name;
        ASSERT_EQ(fits_read_key(file, TDOUBLE, "CRPIX1", &value, nullptr,
                                &status),
                  0)
            << name;
        EXPECT_DOUBLE_EQ(value, 1.5) << name;
        ASSERT_EQ(fits_read_key(file, TDOUBLE, "EQUINOX", &value, nullptr,
                                &status),
                  0)
            << name;
        EXPECT_DOUBLE_EQ(value, 2000.0) << name;
    }

    ASSERT_EQ(fits_movnam_hdu(file, IMAGE_HDU,
                              const_cast<char *>("coverage_I"), 0, &status),
              0);
    EXPECT_EQ(read_string_key("ALIASOF"), "retained_exposure_I");
    EXPECT_EQ(read_string_key("BUNIT"), "detector s");
    double coverage[4] = {};
    int any_null = 0;
    ASSERT_EQ(fits_read_img(file, TDOUBLE, 1, 4, nullptr, coverage, &any_null,
                            &status),
              0);
    ASSERT_EQ(fits_movnam_hdu(file, IMAGE_HDU,
                              const_cast<char *>("retained_exposure_I"), 0,
                              &status),
              0);
    double retained[4] = {};
    ASSERT_EQ(fits_read_img(file, TDOUBLE, 1, 4, nullptr, retained, &any_null,
                            &status),
              0);
    for (std::size_t index = 0; index < 4; ++index) {
        EXPECT_EQ(std::memcmp(&coverage[index], &retained[index],
                              sizeof(double)),
                  0);
    }

    ASSERT_EQ(fits_movnam_hdu(file, IMAGE_HDU,
                              const_cast<char *>("coverage_bool_I"), 0,
                              &status),
              0);
    EXPECT_EQ(read_string_key("ALIASOF"), "science_policy_support_I");
    EXPECT_EQ(read_string_key("DEPRCATD"), "true");
    EXPECT_EQ(read_string_key("VALAUTH"), "false");
    unsigned char coverage_mask[4] = {};
    ASSERT_EQ(fits_read_img(file, TBYTE, 1, 4, nullptr, coverage_mask,
                            &any_null, &status),
              0);
    ASSERT_EQ(fits_movnam_hdu(file, IMAGE_HDU,
                              const_cast<char *>("science_policy_support_I"),
                              0, &status),
              0);
    unsigned char policy_mask[4] = {};
    ASSERT_EQ(fits_read_img(file, TBYTE, 1, 4, nullptr, policy_mask,
                            &any_null, &status),
              0);
    for (std::size_t index = 0; index < 4; ++index) {
        EXPECT_EQ(coverage_mask[index], policy_mask[index]);
    }

    ASSERT_EQ(fits_movnam_hdu(file, IMAGE_HDU,
                              const_cast<char *>("science_valid_I"), 0,
                              &status),
              0);
    EXPECT_EQ(read_string_key("VALAUTH"), "true");
    EXPECT_EQ(read_string_key("DATTYP"), "uint8");
    EXPECT_EQ(fits_close_file(file, &status), 0);
}

TEST(science_map_fits_products,
     filtered_fits_round_trips_complete_raw_parent_digest) {
    const auto nonce = std::chrono::high_resolution_clock::now()
                           .time_since_epoch()
                           .count();
    const std::string base =
        (std::filesystem::temp_directory_path() /
         ("citlali-science-map-filtered-parent-" +
          std::to_string(nonce)))
            .string();
    FitsFileCleanup cleanup{base + ".fits"};
    using FitsOutput = fitsIO<file_type_enum::write_fits, CCfits::ExtHDU *>;
    FitsOutput output{base};
    auto map = make_science_map_buffer(false);
    map->freeze_raw_science_parent();
    ASSERT_TRUE(map->raw_science_parent);
    const auto expected =
        map->raw_science_parent->realized[0].raw_parent_digest;
    ASSERT_GT(expected.size(), 68U);
    map->signal[0].setConstant(5.0);

    citlali::pipeline::add_science_map_product_image_hdus(
        output, map, 0, "", "I", map->wcs, 2000.0,
        science_map_test_logger(), true);
    output.pfits.reset();

    fitsfile *file = nullptr;
    int status = 0;
    ASSERT_EQ(fits_open_file(&file, cleanup.path.c_str(), READONLY, &status),
              0);
    ASSERT_EQ(fits_movnam_hdu(
                  file, IMAGE_HDU,
                  const_cast<char *>("science_valid_I"), 0, &status),
              0);
    char *value = nullptr;
    char comment[FLEN_COMMENT] = {};
    ASSERT_EQ(fits_read_key_longstr(file, "RAWPDGST", &value, comment,
                                    &status),
              0);
    ASSERT_NE(value, nullptr);
    EXPECT_EQ(std::string(value), expected);
    int free_status = 0;
    fits_free_memory(value, &free_status);
    EXPECT_EQ(free_status, 0);
    EXPECT_EQ(fits_close_file(file, &status), 0);
}

TEST(science_map_fits_products,
     coadd_enabled_observation_inventory_keeps_required_noise_file) {
    const auto nonce = std::chrono::high_resolution_clock::now()
                           .time_since_epoch()
                           .count();
    FitsDirectoryCleanup cleanup{
        std::filesystem::temp_directory_path() /
        ("citlali-science-map-observation-inventory-" +
         std::to_string(nonce))};
    Engine engine;
    configure_production_writer_engine(engine);
    engine.output_paths.obsnum_dir_name = cleanup.path.string() + "/";
    engine.observation_identity.obsnum = "152390";
    std::filesystem::create_directories(cleanup.path / "raw");

    ASSERT_NO_THROW(engine.create_obs_map_files());
    ASSERT_EQ(engine.map_fits_outputs.obs.size(), 1U);
    ASSERT_EQ(engine.map_fits_outputs.obs_noise.size(), 1U);
    EXPECT_TRUE(engine.map_fits_outputs.filtered_obs.empty());
    EXPECT_TRUE(engine.map_fits_outputs.filtered_obs_noise.empty());
    EXPECT_NE(engine.map_fits_outputs.obs[0].filepath.find("152390"),
              std::string::npos);
    EXPECT_NE(engine.map_fits_outputs.obs_noise[0].filepath.find("152390"),
              std::string::npos);
    EXPECT_NE(engine.map_fits_outputs.obs_noise[0].filepath.find("_noise"),
              std::string::npos);
}

TEST(science_map_fits_products,
    coadd_writer_finalizes_unscaled_and_scaled_only_packages) {
    for (const bool successor_profile_available : {false, true}) {
        for (const bool apply_empirical_weights : {false, true}) {
            SCOPED_TRACE(successor_profile_available);
            SCOPED_TRACE(apply_empirical_weights);
        const auto nonce = std::chrono::high_resolution_clock::now()
                               .time_since_epoch()
                               .count();
        FitsDirectoryCleanup cleanup{
            std::filesystem::temp_directory_path() /
            ("citlali-noise-coadd-package-" +
             std::to_string(nonce) + "-" +
             std::to_string(successor_profile_available) + "-" +
             std::to_string(apply_empirical_weights))};
        std::filesystem::create_directories(cleanup.path);

        Engine engine;
        configure_production_writer_engine(engine);
        engine.typed_config.noise.apply_empirical_weights =
            apply_empirical_weights;
        engine.noise_plan.reset_from_request(
            engine.typed_config.noise, true);
        citlali::pipeline::begin_noise_product_publication(
            cleanup.path, engine.noise_plan);

        decltype(engine.map_fits_outputs.obs) observation_data_files;
        decltype(engine.map_fits_outputs.obs_noise)
            observation_realization_files;
        const auto observation_data_base =
            (cleanup.path / "observation_map").string();
        const auto observation_realization_base =
            (cleanup.path / "observation_noise").string();
        observation_data_files.emplace_back(observation_data_base);
        observation_realization_files.emplace_back(
            observation_realization_base);
        auto observation = make_production_science_map_buffer(
            engine, false, 3, 4, {2.0, 1.5});
        auto *observation_data_ptr = &observation_data_files;
        auto *observation_realization_ptr =
            &observation_realization_files;
        ASSERT_NO_THROW(engine.write_maps(
            observation_data_ptr, observation_realization_ptr,
            observation, 0));
        const std::vector<std::filesystem::path> observation_data_paths{
            observation_data_base + ".fits"};
        const std::vector<std::filesystem::path>
            observation_realization_paths{
                observation_realization_base + ".fits"};
        observation_data_files.clear();
        observation_realization_files.clear();
        ASSERT_NO_THROW(
            citlali::pipeline::record_noise_map_output_publication(
                engine.noise_plan, false, false, *observation,
                observation_data_paths, observation_realization_paths));
        ASSERT_EQ(
            *engine.noise_plan.realized.empirical_product_map_count, 1U);
        ASSERT_EQ(
            *engine.noise_plan.realized.realization_image_write_count, 2U);

        decltype(engine.map_fits_outputs.coadd) data_files;
        decltype(engine.map_fits_outputs.coadd_noise) realization_files;
        const auto data_base =
            (cleanup.path / "coadd_map").string();
        const auto realization_base =
            (cleanup.path / "coadd_noise").string();
        data_files.emplace_back(data_base);
        realization_files.emplace_back(realization_base);
        auto coadd = make_production_science_map_buffer(
            engine, true, 3, 4, {2.0, 1.5});
        if (!successor_profile_available) {
            coadd->science_products.allocate(
                1, 3, 4, true, false, false,
                "method-specific contribution predicate unavailable");
        }
        EXPECT_EQ(
            citlali::pipeline::science_map_successor_coadd_product(
                coadd->science_products),
            successor_profile_available);
        EXPECT_TRUE(citlali::pipeline::science_map_coadd_output_product(
            coadd->science_products));
        auto *data_file_ptr = &data_files;
        auto *realization_file_ptr = &realization_files;
        ASSERT_NO_THROW(engine.write_maps(
            data_file_ptr, realization_file_ptr, coadd, 0));

        const std::vector<std::filesystem::path> data_paths{
            data_base + ".fits"};
        const std::vector<std::filesystem::path> realization_paths{
            realization_base + ".fits"};
        data_files.clear();
        realization_files.clear();

        fitsfile *coadd_file = nullptr;
        int coadd_fits_status = 0;
        ASSERT_EQ(
            fits_open_file(
                &coadd_file, data_paths.front().c_str(), READONLY,
                &coadd_fits_status),
            0);
        ASSERT_NO_THROW(move_to_required_image(coadd_file, "weight_I"));
        if (successor_profile_available) {
            double unexpected_median_rms = 0.0;
            coadd_fits_status = 0;
            EXPECT_EQ(
                fits_read_key(
                    coadd_file, TDOUBLE, "MEDRMS", &unexpected_median_rms,
                    nullptr, &coadd_fits_status),
                KEY_NO_EXIST);
            coadd_fits_status = 0;
        }
        else {
            EXPECT_DOUBLE_EQ(
                read_required_fits_double(coadd_file, "MEDRMS"), 2.0);
        }
        ASSERT_EQ(fits_close_file(coadd_file, &coadd_fits_status), 0);

        ASSERT_NO_THROW(
            citlali::pipeline::record_noise_map_output_publication(
                engine.noise_plan, true, false, *coadd,
                data_paths, realization_paths));
        EXPECT_EQ(
            *engine.noise_plan.realized.empirical_product_map_count, 1U);
        EXPECT_EQ(
            *engine.noise_plan.realized.realization_image_write_count, 4U);

        citlali::config::MapmakingConfig mapmaking_request;
        mapmaking_request.method = citlali::config::MapMethod::naive;
        citlali::pipeline::MapmakingExecutionPlan mapmaking;
        mapmaking.reset_from_request(
            mapmaking_request, citlali::config::ReductionType::science);
        mapmaking.begin_iteration();
        mapmaking.begin_observation(
            0, "152390", 1, 4.848136811e-6, 1);
        citlali::pipeline::complete_mapmaking_observation(mapmaking);
        mapmaking.begin_coadd(1, 1);
        citlali::pipeline::complete_mapmaking_coadd(mapmaking);
        citlali::pipeline::record_mapmaking_run_completed(mapmaking);
        ASSERT_NO_THROW(citlali::pipeline::record_noise_run_completed(
            engine.noise_plan, mapmaking, false));
        EXPECT_EQ(
            engine.noise_plan.expected.empirical_product_map_count, 1U);
        EXPECT_EQ(
            *engine.noise_plan.realized.empirical_product_map_count, 1U);
        EXPECT_EQ(
            *engine.noise_plan.realized.realization_image_write_count, 4U);

        ASSERT_NO_THROW(citlali::pipeline::write_noise_provenance_file(
            cleanup.path, engine.noise_plan));
        const auto package = YAML::LoadFile(
            citlali::pipeline::noise_provenance_path(cleanup.path).string());
        const auto members = package["package"]["member_files"];
        ASSERT_TRUE(members.IsSequence());
        EXPECT_EQ(
            members.size(), apply_empirical_weights ? 4U : 3U);

        const auto observation_join =
            citlali::pipeline::validate_noise_fits_joins(
                observation_data_paths.front());
        EXPECT_EQ(observation_join.empirical_map_product_count, 1U);
        const auto observation_realization_join =
            citlali::pipeline::validate_noise_fits_joins(
                observation_realization_paths.front());
        EXPECT_EQ(observation_realization_join.realization_image_count, 2U);

        const auto realization_join =
            citlali::pipeline::validate_noise_fits_joins(
                realization_paths.front());
        EXPECT_EQ(realization_join.realization_image_count, 2U);
        EXPECT_EQ(realization_join.empirical_map_product_count, 0U);
        if (apply_empirical_weights) {
            const auto scaled_join =
                citlali::pipeline::validate_noise_fits_joins(
                    data_paths.front());
            EXPECT_EQ(scaled_join.empirical_map_product_count, 0U);
            EXPECT_EQ(
                scaled_join.product_identities,
                std::vector<std::string>{
                    citlali::pipeline::
                        noise_scaled_coefficient_product_id});
        }
        else {
            EXPECT_THROW(
                citlali::pipeline::validate_noise_fits_joins(
                    data_paths.front()),
                std::runtime_error);
        }
        }
    }
}

TEST(science_map_fits_products,
     split_beammap_writer_finalizes_logical_maps_and_excludes_empty_files) {
    struct SplitShape {
        std::vector<int> arrays;
        std::vector<int> flags;
        Eigen::Index array_count;
        std::size_t selected_array_count;
    };
    const std::array<SplitShape, 2> shapes{{
        {{0, 1}, {0, 0}, 2, 2},
        {{0, 0, 1}, {0, 0, 1}, 2, 1},
    }};

    for (std::size_t shape_index = 0; shape_index < shapes.size();
         ++shape_index) {
        SCOPED_TRACE(shape_index);
        const auto &shape = shapes[shape_index];
        const auto nonce = std::chrono::high_resolution_clock::now()
                               .time_since_epoch()
                               .count();
        FitsDirectoryCleanup cleanup{
            std::filesystem::temp_directory_path() /
            ("citlali-noise-split-beammap-package-" +
             std::to_string(nonce) + "-" +
             std::to_string(shape_index))};
        std::filesystem::create_directories(cleanup.path);

        Beammap beammap;
        configure_production_beammap_writer(
            beammap, shape.arrays, shape.flags, shape.array_count);
        citlali::pipeline::begin_noise_product_publication(
            cleanup.path, beammap.noise_plan);
        auto buffer = make_production_beammap_noise_buffer(
            static_cast<Eigen::Index>(shape.arrays.size()));

        decltype(beammap.map_fits_outputs.obs) data_files;
        decltype(beammap.map_fits_outputs.obs_noise) realization_files;
        std::vector<std::string> data_bases;
        std::vector<std::string> realization_bases;
        for (Eigen::Index array_index = 0;
             array_index < shape.array_count; ++array_index) {
            data_bases.push_back(
                (cleanup.path /
                 ("array" + std::to_string(array_index) + "_map"))
                    .string());
            realization_bases.push_back(
                (cleanup.path /
                 ("array" + std::to_string(array_index) + "_noise"))
                    .string());
            data_files.emplace_back(data_bases.back());
            realization_files.emplace_back(realization_bases.back());
        }
        auto *data_file_ptr = &data_files;
        auto *realization_file_ptr = &realization_files;
        citlali::pipeline::StageProfileCollector stage_profile;
        ASSERT_NO_THROW(
            beammap.write_beammap_map_products<mapmaking::RawObs>(
                buffer.get(), data_file_ptr, realization_file_ptr,
                stage_profile, cleanup.path.string()));
        EXPECT_TRUE(data_files.empty());
        EXPECT_TRUE(realization_files.empty());

        const std::size_t selected_map_count =
            static_cast<std::size_t>(std::count(
                shape.flags.begin(), shape.flags.end(), 0));
        auto make_mapmaking_plan = [&](std::size_t map_count) {
            citlali::config::MapmakingConfig request;
            request.method = citlali::config::MapMethod::naive;
            request.grouping = citlali::config::MapGrouping::detector;
            citlali::pipeline::MapmakingExecutionPlan plan;
            plan.reset_from_request(
                request, citlali::config::ReductionType::beammap);
            plan.begin_iteration();
            plan.begin_observation(
                0, "152390", map_count, 4.848136811e-6, map_count);
            citlali::pipeline::complete_mapmaking_observation(plan);
            citlali::pipeline::record_mapmaking_run_completed(plan);
            return plan;
        };

        auto inconsistent_plan = beammap.noise_plan;
        auto inconsistent_mapmaking =
            make_mapmaking_plan(selected_map_count + 1);
        EXPECT_THROW(
            citlali::pipeline::record_noise_run_completed(
                inconsistent_plan, inconsistent_mapmaking, false),
            std::logic_error);

        auto mapmaking = make_mapmaking_plan(selected_map_count);
        ASSERT_NO_THROW(citlali::pipeline::record_noise_run_completed(
            beammap.noise_plan, mapmaking, false));
        EXPECT_EQ(
            *beammap.noise_plan.realized.empirical_product_map_count,
            selected_map_count);
        EXPECT_EQ(
            *beammap.noise_plan.realized.realization_image_write_count,
            2U * selected_map_count);
        ASSERT_NO_THROW(citlali::pipeline::write_noise_provenance_file(
            cleanup.path, beammap.noise_plan));

        const auto package = YAML::LoadFile(
            citlali::pipeline::noise_provenance_path(cleanup.path).string());
        const auto members = package["package"]["member_files"];
        ASSERT_TRUE(members.IsSequence());
        EXPECT_EQ(members.size(), 2U * shape.selected_array_count);

        for (Eigen::Index array_index = 0;
             array_index < shape.array_count; ++array_index) {
            std::size_t selected_in_array = 0;
            for (std::size_t detector_index = 0;
                 detector_index < shape.arrays.size(); ++detector_index) {
                if (shape.arrays[detector_index] == array_index &&
                    shape.flags[detector_index] == 0) {
                    ++selected_in_array;
                }
            }
            const std::filesystem::path data_path =
                data_bases[static_cast<std::size_t>(array_index)] +
                "_flag0_good.fits";
            const std::filesystem::path realization_path =
                realization_bases[static_cast<std::size_t>(array_index)] +
                "_flag0_good.fits";
            ASSERT_TRUE(std::filesystem::exists(data_path));
            ASSERT_TRUE(std::filesystem::exists(realization_path));
            if (selected_in_array == 0) {
                EXPECT_THROW(
                    citlali::pipeline::validate_noise_fits_joins(data_path),
                    std::runtime_error);
                auto admitted_empty_plan = beammap.noise_plan;
                citlali::pipeline::record_noise_published_member(
                    admitted_empty_plan, data_path,
                    citlali::pipeline::NoisePublishedMemberKind::fits);
                EXPECT_THROW(
                    citlali::pipeline::write_noise_provenance_file(
                        cleanup.path, admitted_empty_plan),
                    std::runtime_error);
                continue;
            }
            const auto data_join =
                citlali::pipeline::validate_noise_fits_joins(data_path);
            const auto realization_join =
                citlali::pipeline::validate_noise_fits_joins(
                    realization_path);
            EXPECT_EQ(
                data_join.empirical_map_product_count, selected_in_array);
            EXPECT_EQ(
                realization_join.realization_image_count,
                2U * selected_in_array);
        }
    }
}

TEST(science_map_fits_products,
     production_writer_preserves_wcs_threshold_and_realization_contracts) {
    const auto nonce = std::chrono::high_resolution_clock::now()
                           .time_since_epoch()
                           .count();
    FitsDirectoryCleanup cleanup{
        std::filesystem::temp_directory_path() /
        ("citlali-science-map-production-writer-" +
         std::to_string(nonce))};
    Engine engine;
    configure_production_writer_engine(engine);
    engine.output_paths.obsnum_dir_name = cleanup.path.string() + "/obs/";
    engine.observation_identity.obsnum = "152390";
    std::filesystem::create_directories(cleanup.path / "obs" / "raw");
    std::filesystem::create_directories(cleanup.path / "coadd" / "raw");
    ASSERT_NO_THROW(engine.create_obs_map_files());

    const std::string coadd_map_base =
        (cleanup.path / "coadd" / "raw" / "coadd_map").string();
    const std::string coadd_noise_base =
        (cleanup.path / "coadd" / "raw" / "coadd_noise").string();
    engine.map_fits_outputs.coadd.emplace_back(coadd_map_base);
    engine.map_fits_outputs.coadd_noise.emplace_back(coadd_noise_base);

    constexpr Eigen::Index obs_rows = 9;
    constexpr Eigen::Index obs_cols = 11;
    constexpr Eigen::Index coadd_rows = 13;
    constexpr Eigen::Index coadd_cols = 17;
    constexpr long delta_row = 2;
    constexpr long delta_col = 3;
    auto observation = make_production_science_map_buffer(
        engine, false, obs_rows, obs_cols, {5.0, 4.0});
    auto coadd = make_production_science_map_buffer(
        engine, true, coadd_rows, coadd_cols, {8.0, 6.0});
    auto *observation_map_files = &engine.map_fits_outputs.obs;
    auto *observation_noise_files = &engine.map_fits_outputs.obs_noise;
    auto *coadd_map_files = &engine.map_fits_outputs.coadd;
    auto *coadd_noise_files = &engine.map_fits_outputs.coadd_noise;
    ASSERT_NO_THROW(engine.write_maps(
        observation_map_files, observation_noise_files, observation, 0));
    ASSERT_NO_THROW(engine.write_maps(
        coadd_map_files, coadd_noise_files, coadd, 0));

    const auto observation_map_path =
        engine.map_fits_outputs.obs[0].filepath + ".fits";
    const auto observation_noise_path =
        engine.map_fits_outputs.obs_noise[0].filepath + ".fits";
    const auto coadd_map_path = coadd_map_base + ".fits";
    const auto coadd_noise_path = coadd_noise_base + ".fits";

    decltype(engine.map_fits_outputs.obs) failed_map_files;
    decltype(engine.map_fits_outputs.obs_noise) missing_noise_files;
    const std::string failed_map_base =
        (cleanup.path / "required_write_failure").string();
    failed_map_files.emplace_back(failed_map_base);
    auto failed_observation = make_production_science_map_buffer(
        engine, false, obs_rows, obs_cols, {5.0, 4.0});
    const auto failed_wcs = failed_observation->wcs;
    auto *failed_map_file_ptr = &failed_map_files;
    auto *missing_noise_file_ptr = &missing_noise_files;
    EXPECT_THROW(
        engine.write_maps(
            failed_map_file_ptr, missing_noise_file_ptr, failed_observation,
            0),
        std::runtime_error);
    EXPECT_TRUE(failed_map_files[0].hdus.empty());
    EXPECT_EQ(failed_observation->wcs.cdelt, failed_wcs.cdelt);
    EXPECT_EQ(failed_observation->wcs.crpix, failed_wcs.crpix);
    EXPECT_EQ(failed_observation->wcs.crval, failed_wcs.crval);

    engine.map_fits_outputs.obs[0].pfits.reset();
    engine.map_fits_outputs.obs_noise[0].pfits.reset();
    engine.map_fits_outputs.coadd[0].pfits.reset();
    engine.map_fits_outputs.coadd_noise[0].pfits.reset();
    failed_map_files[0].pfits.reset();

    fitsfile *observation_file = nullptr;
    fitsfile *observation_noise_file = nullptr;
    fitsfile *coadd_file = nullptr;
    fitsfile *coadd_noise_file = nullptr;
    int status = 0;
    ASSERT_EQ(fits_open_file(&observation_file, observation_map_path.c_str(),
                             READONLY, &status),
              0);
    status = 0;
    ASSERT_EQ(fits_open_file(&observation_noise_file,
                             observation_noise_path.c_str(), READONLY,
                             &status),
              0);
    status = 0;
    ASSERT_EQ(fits_open_file(&coadd_file, coadd_map_path.c_str(), READONLY,
                             &status),
              0);
    status = 0;
    ASSERT_EQ(fits_open_file(&coadd_noise_file, coadd_noise_path.c_str(),
                             READONLY, &status),
              0);

    const auto observation_wcs =
        read_spatial_wcs(observation_file, "signal_I");
    const auto coadd_wcs = read_spatial_wcs(coadd_file, "signal_I");
    const auto &observation_identity =
        observation->science_products.bundle_identity->wcs;
    const auto &coadd_identity =
        coadd->science_products.bundle_identity->wcs;
    const double observation_max_separation =
        maximum_wcs_separation_arcsec(
            observation_identity, observation_wcs);
    const double coadd_max_separation =
        maximum_wcs_separation_arcsec(coadd_identity, coadd_wcs);
    EXPECT_GT(observation_max_separation, 0.0);
    EXPECT_GT(coadd_max_separation, 0.0);
    EXPECT_LE(observation_max_separation, 0.1);
    EXPECT_LE(coadd_max_separation, 0.1);

    for (const auto *wcs : {&observation_wcs, &coadd_wcs}) {
        EXPECT_EQ(wcs->ctype[0], "RA---TAN");
        EXPECT_EQ(wcs->ctype[1], "DEC--TAN");
        EXPECT_EQ(wcs->cunit[0], "deg");
        EXPECT_EQ(wcs->cunit[1], "deg");
        EXPECT_TRUE(std::signbit(wcs->cdelt[0]));
        EXPECT_FALSE(std::signbit(wcs->cdelt[1]));
    }
    EXPECT_DOUBLE_EQ(observation_identity.orientation_rad, 0.0);
    EXPECT_DOUBLE_EQ(coadd_identity.orientation_rad, 0.0);
    EXPECT_EQ(observation_wcs.rows, obs_rows);
    EXPECT_EQ(observation_wcs.cols, obs_cols);
    EXPECT_EQ(coadd_wcs.rows, coadd_rows);
    EXPECT_EQ(coadd_wcs.cols, coadd_cols);
    EXPECT_DOUBLE_EQ(
        coadd_identity.reference_pixel[0],
        observation_identity.reference_pixel[0] + delta_col);
    EXPECT_DOUBLE_EQ(
        coadd_identity.reference_pixel[1],
        observation_identity.reference_pixel[1] + delta_row);
    EXPECT_DOUBLE_EQ(
        coadd_wcs.crpix[0], observation_wcs.crpix[0] + delta_col);
    EXPECT_DOUBLE_EQ(
        coadd_wcs.crpix[1], observation_wcs.crpix[1] + delta_row);

    const auto &coadd_realized = coadd->science_products.realized[0];
    const auto normalization_sidecar =
        citlali::pipeline::science_map_threshold_realization_node(
            coadd_realized.normalization);
    const auto policy_sidecar =
        citlali::pipeline::science_map_threshold_realization_node(
            coadd_realized.science_policy);
    const double normalization_authority =
        citlali::pipeline::science_map_exact_double_value(
            normalization_sidecar["realized_threshold"]);
    const double policy_authority =
        citlali::pipeline::science_map_exact_double_value(
            policy_sidecar["realized_threshold"]);
    auto verify_threshold_card = [&](const std::string &hdu_name,
                                     const std::string &estimator,
                                     double authority) {
        move_to_required_image(coadd_file, hdu_name);
        const double card = read_required_fits_double(coadd_file, "WTTHRESH");
        EXPECT_TRUE(std::isfinite(card)) << hdu_name;
        EXPECT_EQ(read_required_fits_string(coadd_file, "BUNIT"), "1")
            << hdu_name;
        EXPECT_EQ(read_required_fits_string(coadd_file, "ESTTYPE"), estimator)
            << hdu_name;
        EXPECT_LE(std::abs(card - authority),
                  1.0e-12 * std::abs(authority))
            << hdu_name;
        return card;
    };
    verify_threshold_card(
        "normalization_support_I", "normalization_support",
        normalization_authority);
    const double policy_card = verify_threshold_card(
        "science_policy_support_I", "science_policy_support",
        policy_authority);
    const double alias_card = verify_threshold_card(
        "coverage_bool_I", "science_policy_support", policy_authority);
    EXPECT_DOUBLE_EQ(policy_card, alias_card);
    move_to_required_image(coadd_file, "coverage_bool_I");
    EXPECT_EQ(read_required_fits_string(coadd_file, "ALIASOF"),
              "science_policy_support_I");

    ASSERT_TRUE(observation->science_products.bundle_identity);
    ASSERT_TRUE(coadd->science_products.bundle_identity);
    EXPECT_EQ(
        observation->science_products.bundle_identity->response_identity,
        coadd->science_products.bundle_identity->response_identity);
    EXPECT_EQ(
        observation->science_products.bundle_identity->required_companions,
        coadd->science_products.bundle_identity->required_companions);
    const std::vector<std::string> realization_names = {
        "signal_0_I", "signal_1_I"};
    auto verify_realization_file = [&](
        fitsfile *file, const ScienceMapBufferFixture &map) {
        int hdu_count = 0;
        int local_status = 0;
        ASSERT_EQ(fits_get_num_hdus(file, &hdu_count, &local_status), 0);
        EXPECT_EQ(hdu_count, 3);
        for (Eigen::Index realization = 0;
             realization < map.n_noise; ++realization) {
            const auto realization_index =
                static_cast<std::size_t>(realization);
            const auto realization_wcs =
                read_spatial_wcs(file, realization_names[realization_index]);
            EXPECT_EQ(realization_wcs.rows, map.n_rows);
            EXPECT_EQ(realization_wcs.cols, map.n_cols);
            EXPECT_EQ(read_required_fits_string(file, "UNIT"), map.sig_unit);
            std::vector<double> values(
                static_cast<std::size_t>(map.n_rows * map.n_cols));
            int any_null = 0;
            local_status = 0;
            ASSERT_EQ(
                fits_read_img(file, TDOUBLE, 1,
                              static_cast<long>(values.size()), nullptr,
                              values.data(), &any_null, &local_status),
                0);
            for (Eigen::Index row = 0; row < map.n_rows; ++row) {
                for (Eigen::Index output_col = 0;
                     output_col < map.n_cols; ++output_col) {
                    const Eigen::Index source_col =
                        map.n_cols - output_col - 1;
                    const auto flat = static_cast<std::size_t>(
                        row * map.n_cols + output_col);
                    EXPECT_DOUBLE_EQ(
                        values[flat],
                        map.noise[0](row, source_col, realization));
                    if (!map.science_products.normalization_support[0](
                            row, source_col)) {
                        EXPECT_DOUBLE_EQ(values[flat], 0.0);
                    }
                }
            }
        }
    };
    verify_realization_file(observation_noise_file, *observation);
    verify_realization_file(coadd_noise_file, *coadd);

    status = 0;
    EXPECT_EQ(fits_close_file(observation_file, &status), 0);
    status = 0;
    EXPECT_EQ(fits_close_file(observation_noise_file, &status), 0);
    status = 0;
    EXPECT_EQ(fits_close_file(coadd_file, &status), 0);
    status = 0;
    EXPECT_EQ(fits_close_file(coadd_noise_file, &status), 0);
}

TEST(science_map_fits_products,
     jinc_writer_suppresses_incomplete_provenance_and_joins_bound_realization) {
    const auto nonce = std::chrono::high_resolution_clock::now()
                           .time_since_epoch()
                           .count();
    FitsDirectoryCleanup cleanup{
        std::filesystem::temp_directory_path() /
        ("citlali-jinc-processing-writer-" + std::to_string(nonce))};
    std::filesystem::create_directories(cleanup.path);

    Engine engine;
    configure_production_writer_engine(engine);
    engine.typed_config.mapmaking.method =
        citlali::config::MapMethod::jinc;
    engine.typed_config.noise.enabled = false;
    engine.typed_config.noise.write_realizations = false;
    engine.typed_config.noise.products_enabled = false;
    engine.typed_config.timestream.enabled = true;
    engine.typed_config.timestream.raw_time_chunk.kernel.enabled = false;
    engine.telescope.fsmp = 4.0;
    engine.telescope.d_fsmp = 4.0;
    engine.telescope.scan_indices = Eigen::MatrixXI::Zero(4, 1);
    engine.rtcproc.kernel.type = "disabled";
    engine.rtcproc.filter.iir_highpass_freq_Hz = 0.0;
    engine.rtcproc.filter.iir_highpass_order = 1;
    engine.rtcproc.filter.iir_highpass_zero_phase = false;
    engine.rtcproc.filter.notch_zero_phase = true;
    // Disabled raw filtering may retain requested notch centers for config
    // round-trip, but they are not realized operators and have no Q values.
    engine.typed_config.timestream.raw_time_chunk.filter.enabled = false;
    engine.typed_config.timestream.raw_time_chunk.filter.notch.enabled = true;
    engine.typed_config.timestream.raw_time_chunk.filter.notch.freqs_Hz =
        {15.0};
    engine.typed_config.timestream.raw_time_chunk.filter.notch.delta_f_Hz =
        {0.25};
    engine.rtcproc.run_tod_notch = false;
    engine.rtcproc.filter.w0s = {15.0};
    engine.rtcproc.filter.qs.clear();
    engine.ptcproc.logger = engine.logger;
    engine.ptcproc.cleaner.logger = engine.logger;
    engine.ptcproc.run_clean = false;
    engine.ptcproc.mask_radius_arcsec = 0.0;
    engine.ptcproc.cleaner.stddev_limit = 0.0;
    engine.ptcproc.cleaner.tau = 0.0;
    engine.ptcproc.cleaner.grouping.clear();

    engine.raw_timestream_plan.reset_from_request(
        engine.typed_config.timestream.raw_time_chunk,
        engine.typed_config.interface_sync);
    engine.raw_timestream_plan.begin_observation();
    citlali::pipeline::reset_processed_timestream_execution_plan(
        engine.processed_timestream_plan,
        engine.typed_config.timestream);

    auto prepared = make_production_science_map_buffer(
        engine, false, 3, 4, {2.0, 1.5});
    engine.omb = *prepared;
    engine.omb.jinc_products.allocate(
        1, engine.omb.n_rows, engine.omb.n_cols);
    engine.omb.jinc_products.formal_support[0].setOnes();
    auto map = std::shared_ptr<mapmaking::MapBuffer>(
        &engine.omb, [](mapmaking::MapBuffer *) {});
    engine.mapmaking_plan.reset_from_request(
        engine.typed_config.mapmaking,
        citlali::config::ReductionType::science);
    engine.mapmaking_plan.begin_iteration();
    engine.mapmaking_plan.begin_observation(
        0, "152392", 1, engine.omb.pixel_size_rad, 1);

    decltype(engine.map_fits_outputs.obs) incomplete_files;
    decltype(engine.map_fits_outputs.obs_noise) no_noise_files;
    incomplete_files.emplace_back(
        (cleanup.path / "incomplete_map").string());
    auto *incomplete_file_ptr = &incomplete_files;
    auto *no_noise_file_ptr = &no_noise_files;
    EXPECT_THROW(
        engine.write_maps(
            incomplete_file_ptr, no_noise_file_ptr, map, 0),
        std::runtime_error);
    EXPECT_TRUE(incomplete_files[0].hdus.empty());
    EXPECT_TRUE(
        engine.omb.jinc_products.provenance.realized.product_joins.empty());
    EXPECT_FALSE(
        engine.mapmaking_plan.observations.back().outputs_completed);
    EXPECT_FALSE(
        engine.mapmaking_plan.observations.back().jinc_state.has_value());

    citlali::pipeline::bind_jinc_processing_configuration_if_available(
        engine);
    const auto &configuration =
        engine.omb.jinc_products.provenance;
    EXPECT_TRUE(configuration.processing_configuration_bound);
    EXPECT_FALSE(configuration.processing_realization_bound);
    EXPECT_EQ(configuration.processing_realization_identity, "unavailable");
    const auto has_configuration_fact = [&](const std::string &name,
                                            const std::string &value) {
        return std::find(
            configuration.processing_configuration_facts.begin(),
            configuration.processing_configuration_facts.end(),
            std::pair<std::string, std::string>{name, value}) !=
               configuration.processing_configuration_facts.end();
    };
    EXPECT_TRUE(has_configuration_fact("configured_notch_enabled", "false"));
    EXPECT_TRUE(has_configuration_fact("configured_notch_centers_hz", ""));
    EXPECT_TRUE(has_configuration_fact("configured_notch_widths_hz", ""));
    EXPECT_TRUE(has_configuration_fact("configured_notch_q", ""));
    EXPECT_TRUE(has_configuration_fact("configured_notch_count", "0"));

    using PtcData =
        timestream::TCData<timestream::TCDataKind::PTC, Eigen::MatrixXd>;
    engine.calib.apt["flag"] = Eigen::VectorXd::Zero(1);
    PtcData ptc;
    ptc.scans.data.resize(3, 1);
    ptc.scans.data << 2.0, 4.0, 8.0;
    ptc.kernel.data.resize(3, 1);
    ptc.kernel.data << 1.0, 0.5, -0.25;
    ptc.flags.data =
        Eigen::Matrix<bool, Eigen::Dynamic, Eigen::Dynamic>::Constant(
            3, 1, false);
    ptc.flags.data(1, 0) = true;
    ptc.index.data = 0;
    Eigen::VectorXI map_indices(1);
    map_indices << 0;

    citlali::pipeline::record_jinc_rtc_scan_state_if_available(
        engine, ptc, engine.calib.apt, map_indices);
    engine.ptcproc.run(
        ptc, ptc, engine.calib, engine.telescope.pixel_axes,
        engine.omb.map_grouping);
    citlali::pipeline::record_jinc_ptc_scan_state_if_available(
        engine, ptc, engine.calib.apt, map_indices);
    EXPECT_THROW(
        citlali::pipeline::bind_jinc_processing_realization_if_available(
            engine),
        std::logic_error);

    citlali::pipeline::complete_raw_timestream_observation(
        engine.raw_timestream_plan, 1, 0);
    ASSERT_NO_THROW(
        citlali::pipeline::bind_jinc_processing_realization_if_available(
            engine));
    const auto &realized = engine.omb.jinc_products.provenance;
    EXPECT_TRUE(realized.processing_realization_bound);
    EXPECT_NE(realized.processing_realization_identity, "unavailable");
    EXPECT_EQ(*engine.raw_timestream_plan.realized.flagged_sample_count, 1U);
    EXPECT_EQ(*engine.raw_timestream_plan.realized.dynamic_notch_count, 0U);
    const auto processing_only_provenance = realized;
    auto realized_fact = [&](const std::string &name) {
        const auto it = std::find_if(
            realized.processing_realization_facts.begin(),
            realized.processing_realization_facts.end(),
            [&](const auto &fact) { return fact.first == name; });
        if (it == realized.processing_realization_facts.end()) {
            throw std::runtime_error("missing realized fact " + name);
        }
        return it->second;
    };
    EXPECT_NE(realized_fact("rtc_source_mask_identity"), "unavailable");
    EXPECT_NE(realized_fact("rtc_notch_operator_identity"), "unavailable");

    decltype(engine.map_fits_outputs.obs) complete_files;
    complete_files.emplace_back((cleanup.path / "complete_map").string());
    auto *complete_file_ptr = &complete_files;
    ASSERT_NO_THROW(citlali::pipeline::publish_required_observation_outputs(
        [&] {
            engine.write_maps(
                complete_file_ptr, no_noise_file_ptr, map, 0);
        },
        [&] {
            citlali::pipeline::complete_mapmaking_observation_if_available(
                engine);
        }));
    ASSERT_EQ(realized.realized.product_joins.size(), 4U);
    EXPECT_EQ(realized.realized.product_joins[0].hdu_name, "signal_I");
    EXPECT_EQ(realized.realized.product_joins[1].hdu_name, "weight_I");
    EXPECT_EQ(realized.realized.product_joins[2].hdu_name, "coverage_I");
    EXPECT_EQ(realized.realized.product_joins[3].hdu_name,
              "coverage_bool_I");
    ASSERT_TRUE(
        engine.mapmaking_plan.observations.back().outputs_completed);
    ASSERT_TRUE(
        engine.mapmaking_plan.observations.back().jinc_state.has_value());
    const auto successful_joins = realized.realized.product_joins;
    const auto successful_node =
        citlali::pipeline::mapmaking_provenance_node(
            engine.mapmaking_plan);
    const auto serialized_success =
        successful_node["observations"][0]["jinc_state"];
    ASSERT_TRUE(serialized_success["available"].as<bool>());
    ASSERT_EQ(
        serialized_success["realized"]["product_joins"].size(),
        successful_joins.size());
    for (std::size_t index = 0; index < successful_joins.size(); ++index) {
        const auto serialized =
            serialized_success["realized"]["product_joins"][index];
        EXPECT_EQ(serialized["product_identity"].as<std::string>(),
                  successful_joins[index].product_identity);
        EXPECT_EQ(serialized["product_scope"].as<std::string>(),
                  successful_joins[index].product_scope);
        EXPECT_EQ(serialized["output_file"].as<std::string>(),
                  successful_joins[index].output_file);
        EXPECT_EQ(serialized["hdu_name"].as<std::string>(),
                  successful_joins[index].hdu_name);
        EXPECT_EQ(serialized["content_digest"].as<std::string>(),
                  successful_joins[index].content_digest);
    }

    engine.omb.jinc_products.provenance = processing_only_provenance;
    ASSERT_TRUE(mapmaking::jinc_processing_provenance_complete(
        engine.omb.jinc_products.provenance));
    ASSERT_TRUE(engine.omb.jinc_products.provenance.realized.product_joins.empty());
    engine.omb.jinc_products.formal_support.clear();
    engine.mapmaking_plan.begin_iteration();
    engine.mapmaking_plan.begin_observation(
        1, "152393", 1, engine.omb.pixel_size_rad, 1);
    decltype(engine.map_fits_outputs.obs) failed_files;
    failed_files.emplace_back((cleanup.path / "failed_map").string());
    auto *failed_file_ptr = &failed_files;
    EXPECT_THROW(
        citlali::pipeline::publish_required_observation_outputs(
            [&] {
                engine.write_maps(
                    failed_file_ptr, no_noise_file_ptr, map, 0);
            },
            [&] {
                citlali::pipeline::complete_mapmaking_observation_if_available(
                    engine);
            }),
        std::runtime_error);
    EXPECT_FALSE(failed_files[0].hdus.empty());
    EXPECT_TRUE(
        engine.omb.jinc_products.provenance.realized.product_joins.empty());
    EXPECT_FALSE(
        engine.mapmaking_plan.observations.back().outputs_completed);
    EXPECT_FALSE(
        engine.mapmaking_plan.observations.back().jinc_state.has_value());
    const auto failed_node =
        citlali::pipeline::mapmaking_provenance_node(
            engine.mapmaking_plan);
    EXPECT_FALSE(
        failed_node["observations"][0]["jinc_state"]["available"]
            .as<bool>());
    incomplete_files[0].pfits.reset();
    complete_files[0].pfits.reset();
    failed_files[0].pfits.reset();
}

TEST(science_map_fits_products,
     rtc_realization_records_exact_source_mask_and_fixed_notch_operators) {
    Eigen::Matrix<bool, Eigen::Dynamic, Eigen::Dynamic> source_mask =
        Eigen::Matrix<bool, Eigen::Dynamic, Eigen::Dynamic>::Constant(
            4, 2, false);
    source_mask(1, 0) = true;
    const auto initial_mask_digest =
        timestream::rtc_realization_matrix_digest(source_mask);
    source_mask(2, 1) = true;
    EXPECT_NE(initial_mask_digest,
              timestream::rtc_realization_matrix_digest(source_mask));

    timestream::RTCProc rtc;
    rtc.logger = science_map_test_logger();
    rtc.run_kernel = false;
    rtc.line_audit.enabled = true;
    rtc.line_audit.fixed_notch_enabled = true;
    rtc.line_audit.fixed_notch_freqs_hz = {10.0, 20.0};
    rtc.line_audit.fixed_notch_widths_hz = {0.5, 1.25};
    using RtcData =
        timestream::TCData<timestream::TCDataKind::RTC, Eigen::MatrixXd>;
    RtcData data;
    data.index.data = 7;
    data.scans.data.resize(64, 1);
    for (Eigen::Index row = 0; row < data.scans.data.rows(); ++row) {
        data.scans.data(row, 0) =
            std::sin(0.2 * static_cast<double>(row)) +
            0.25 * std::cos(0.4 * static_cast<double>(row));
    }
    ASSERT_EQ(
        rtc.apply_rtc_line_audit_fixed_notches(
            data, 100.0, rtc.line_audit),
        2);
    const auto notches = rtc.snapshot_notch_operator_summary(7);
    ASSERT_EQ(notches.size(), 2U);
    EXPECT_EQ(notches[0].stage, "line_audit_fixed_pre");
    EXPECT_EQ(notches[0].detector_index, -1);
    EXPECT_DOUBLE_EQ(notches[0].center_hz, 10.0);
    EXPECT_DOUBLE_EQ(notches[0].width_hz, 0.5);
    EXPECT_TRUE(notches[0].zero_phase);
    EXPECT_EQ(notches[1].stage, "line_audit_fixed_pre");
    EXPECT_DOUBLE_EQ(notches[1].center_hz, 20.0);
    EXPECT_DOUBLE_EQ(notches[1].width_hz, 1.25);
}

TEST(science_map_fits_products,
     unavailable_profile_representation_has_explicit_absence) {
    mapmaking::ScienceMapProducts detector;
    detector.allocate(2, 3, 4, false, false, false);
    EXPECT_TRUE(detector.initialized);
    EXPECT_FALSE(detector.ordinary_contribution_predicate_available);
    EXPECT_TRUE(detector.geometric_hits.empty());
    ASSERT_EQ(detector.realized.size(), 2U);
    for (const auto &record : detector.realized) {
        for (const auto &reason : record.product_absence_reason) {
            EXPECT_EQ(reason,
                      "method-specific contribution predicate unavailable");
        }
    }
    EXPECT_TRUE(citlali::pipeline::science_map_unavailable_output_bundle_complete(
        detector, 2));
}

TEST(science_map_fits_products,
     detector_profile_preserves_empty_coverage_output_guard) {
    auto detector = std::make_shared<mapmaking::MapBuffer>("omb");
    detector->n_rows = 3;
    detector->n_cols = 4;
    detector->signal = {Eigen::MatrixXd::Ones(3, 4)};
    detector->weight = {Eigen::MatrixXd::Ones(3, 4)};
    detector->science_products.allocate(
        1, 3, 4, false, false, false,
        "detector-grouping science-map product profile is unavailable");
    ASSERT_TRUE(detector->coverage.empty());
    ASSERT_FALSE(citlali::pipeline::science_map_successor_coadd_product(
        detector->science_products));
    CapturedFitsEntry output;
    DummyWcs wcs;

    EXPECT_NO_THROW(citlali::pipeline::add_coverage_support_image_hdus(
        output, detector, 0, "detector_", "I", wcs, 2000.0, false,
        true, false, science_map_test_logger()));
    EXPECT_TRUE(output.images.empty());
}

TEST(science_map_fits_products,
     unavailable_legacy_coadd_is_not_promoted_to_successor_output_policy) {
    mapmaking::ScienceMapProducts legacy_coadd;
    legacy_coadd.allocate(
        1, 3, 4, true, false, false,
        "method-specific contribution predicate unavailable");

    EXPECT_FALSE(citlali::pipeline::science_map_successor_coadd_product(
        legacy_coadd));
    EXPECT_TRUE(citlali::pipeline::science_map_coadd_output_product(
        legacy_coadd));
}

TEST(science_map_fits_products,
     rejects_tampered_unavailable_inventory_before_first_hdu) {
    mapmaking::ScienceMapProducts unavailable;
    unavailable.allocate(
        1, 3, 4, false, false, false,
        "non-array map-grouping science-map product profile is unavailable");
    unavailable.realized[0].product_absence_reason[0].clear();
    CapturedFitsEntry output;

    EXPECT_THROW(
        citlali::pipeline::require_science_map_output_profile_authority(
            unavailable, 1, 3, 4, science_map_test_logger()),
        std::runtime_error);
    EXPECT_TRUE(output.images.empty());

    unavailable.realized[0].product_absence_reason[0] = "restored";
    unavailable.geometric_hits.emplace_back(
        mapmaking::ScienceMapCountPlane::Zero(3, 4));
    EXPECT_THROW(
        citlali::pipeline::require_science_map_output_profile_authority(
            unavailable, 1, 3, 4, science_map_test_logger()),
        std::runtime_error);
    EXPECT_TRUE(output.images.empty());
}


// Exercise the real Beammap metric, advance boundary, and required sidecar I/O.
class BeammapTerminalDiagnostic : public ::testing::Test {
protected:
    Beammap beam;
    FitsDirectoryCleanup directory;
    citlali::pipeline::StageProfileCollector profile;

    void SetUp() override {
        configure_production_writer_engine(beam);
        beam.typed_config.runtime.reduction_type = citlali::config::ReductionType::beammap;
        beam.typed_config.mapmaking.grouping = citlali::config::MapGrouping::detector;
        auto &config = beam.typed_config.beammap;
        config.iteration.max_iterations = 3;
        config.iteration.tolerance = 0.03;
        config.iteration.convergence_radius_arcsec = 10.;
        config.phase_strategy.enabled = true;
        config.phase_strategy.locator_iter = 0;
        config.phase_strategy.measurement_start_iter = 1;
        beam.map_indices.n_maps = 3;
        beam.calib.n_dets = 3;
        beam.calib.apt["uid"] = Eigen::VectorXd::LinSpaced(3, 10., 12.);
        beam.calib.apt["array"] = Eigen::VectorXd::Zero(3);
        beam.calib.apt["nw"] = Eigen::VectorXd::Zero(3);
        beam.map_fitter.n_params = 6;
        beam.params = Eigen::MatrixXd::Zero(3, 6);
        beam.params.col(1).setConstant(2.);
        beam.params.col(2).setConstant(2.);
        beam.p0 = beam.params;
        beam.perrors = beam.params;
        beam.perror0 = beam.params;
        beam.converged.resize(3);
        beam.converged.setConstant(false);
        beam.converge_iter = Eigen::VectorXi::Constant(3, 1);
        beam.det_in_vec = {0, 1, 2};
        beam.det_out_vec.resize(3);
        beam.omb.parallel_policy = "seq";
        beam.omb.pixel_size_rad = ASEC_TO_RAD;
        beam.omb.signal.assign(3, Eigen::MatrixXd::Ones(5, 5));
        beam.omb.weight.assign(3, Eigen::MatrixXd::Ones(5, 5));
        beam.omb_copy.signal = beam.omb.signal;
        beam.omb_copy.weight = beam.omb.weight;
        beam.current_iter = 2;
        directory.path = std::filesystem::temp_directory_path() /
            ("citlali-terminal-diagnostic-" + std::to_string(
                std::chrono::high_resolution_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(directory.path / "raw");
        beam.output_paths.obsnum_dir_name = directory.path.string() + "/";
    }
    std::filesystem::path sidecar() const {
        return directory.path / "raw/beammap_terminal_convergence_diagnostic.yaml";
    }
};

TEST_F(BeammapTerminalDiagnostic, ThreePassSequencePersistsTerminalPassWithoutFreezing) {
    beam.current_iter = 0;
    EXPECT_TRUE(beam.advance_beammap_iteration_state(profile));
    EXPECT_FALSE(std::filesystem::exists(sidecar()));
    for (auto &map : beam.omb.signal) map.setConstant(2.);
    EXPECT_TRUE(beam.advance_beammap_iteration_state(profile));
    EXPECT_EQ(beam.current_iter, 2);
    EXPECT_FALSE(beam.converged.any());
    EXPECT_FALSE(std::filesystem::exists(sidecar()));
    beam.omb_copy.signal = beam.omb.signal;  // snapshot before measurement 2
    for (auto &map : beam.omb.signal) map.setConstant(2.02);
    const Eigen::MatrixXd previous_fit = beam.p0;
    const Eigen::MatrixXd final_map = beam.omb.signal[0];
    EXPECT_FALSE(beam.advance_beammap_iteration_state(profile));
    const auto diagnostic = YAML::LoadFile(sidecar().string());
    EXPECT_EQ(diagnostic["previous_iteration"].as<int>(), 1);
    EXPECT_EQ(diagnostic["completed_iteration"].as<int>(), 2);
    EXPECT_TRUE(diagnostic["consecutive_measurement_pair"].as<bool>());
    EXPECT_EQ(diagnostic["previous_phase"].as<std::string>(), "measurement_start");
    EXPECT_EQ(diagnostic["completed_phase"].as<std::string>(), "measurement");
    EXPECT_EQ(diagnostic["passing_count"].as<int>(), 3);
    EXPECT_NEAR(diagnostic["rows"][0]["delta"].as<double>(), 0.01, 1e-14);
    EXPECT_EQ(diagnostic["termination_reason"].as<std::string>(), "maximum_iterations");
    EXPECT_FALSE(beam.converged.any());
    EXPECT_TRUE((beam.converge_iter.array() == 1).all());
    EXPECT_EQ(beam.current_iter, 3);
    EXPECT_TRUE((beam.p0.array() == previous_fit.array()).all());
    EXPECT_TRUE((beam.omb.signal[0].array() == final_map.array()).all());
}

TEST_F(BeammapTerminalDiagnostic, FrozenMapsAreNotMisrepresentedAsNewlyCompared) {
    beam.converged(0) = true;
    beam.converge_iter(0) = 2;
    beam.omb.signal[1].setConstant(1.5);
    beam.omb.weight[2].setZero();
    const auto diagnostic = beam.beammap_terminal_convergence_diagnostic();
    EXPECT_EQ(diagnostic["already_frozen_count"].as<int>(), 1);
    EXPECT_EQ(diagnostic["assessed_count"].as<int>(), 2);
    EXPECT_EQ(diagnostic["invalid_count"].as<int>(), 1);
    EXPECT_FALSE(diagnostic["rows"][0]["assessed"].as<bool>());
    EXPECT_TRUE(diagnostic["rows"][0]["completed_iteration"].IsNull());
    EXPECT_FALSE(diagnostic["rows"][1]["passed"].as<bool>());
    EXPECT_EQ(diagnostic["rows"][2]["metric_reason"].as<std::string>(), "no_common_support");
    EXPECT_FALSE(diagnostic["rows"][2]["passed"].as<bool>());
}

TEST_F(BeammapTerminalDiagnostic, EarlierFreezeDecisionAndLegacyIterationRemainUnchanged) {
    beam.current_iter = 1;
    EXPECT_FALSE(beam.advance_beammap_iteration_state(profile));
    EXPECT_TRUE(beam.converged.all());
    EXPECT_TRUE((beam.converge_iter.array() == 2).all());
    EXPECT_EQ(beam.current_iter, 2);
    EXPECT_FALSE(std::filesystem::exists(sidecar()));
}

TEST_F(BeammapTerminalDiagnostic, DisabledAndUnavailableAssessmentsAreExplicit) {
    beam.typed_config.beammap.iteration.tolerance = 0.;
    auto diagnostic = beam.beammap_terminal_convergence_diagnostic();
    EXPECT_EQ(diagnostic["rows"][0]["metric_reason"].as<std::string>(), "tolerance_disabled");
    EXPECT_FALSE(diagnostic["rows"][0]["assessed"].as<bool>());
    beam.typed_config.beammap.iteration.tolerance = 0.03;
    beam.typed_config.mapmaking.enabled = false;
    diagnostic = beam.beammap_terminal_convergence_diagnostic();
    EXPECT_EQ(diagnostic["rows"][0]["metric_reason"].as<std::string>(), "mapmaking_disabled");
    beam.typed_config.mapmaking.enabled = true;
    beam.current_iter = 0;
    diagnostic = beam.beammap_terminal_convergence_diagnostic();
    EXPECT_EQ(diagnostic["rows"][0]["metric_reason"].as<std::string>(), "no_previous_comparable_map");
    EXPECT_TRUE(diagnostic["previous_iteration"].IsNull());
    beam.current_iter = 2;
    beam.typed_config.beammap.phase_strategy.measurement_start_iter = 3;
    diagnostic = beam.beammap_terminal_convergence_diagnostic();
    EXPECT_EQ(diagnostic["assessed_count"].as<int>(), 0);
    beam.typed_config.beammap.phase_strategy.enabled = false;
    diagnostic = beam.beammap_terminal_convergence_diagnostic();
    EXPECT_EQ(diagnostic["assessed_count"].as<int>(), 3);
    EXPECT_EQ(diagnostic["completed_phase"].as<std::string>(), "legacy");
    beam.typed_config.beammap.phase_strategy.enabled = true;
    beam.typed_config.beammap.phase_strategy.measurement_start_iter = 2;
    diagnostic = beam.beammap_terminal_convergence_diagnostic();
    EXPECT_EQ(diagnostic["assessed_count"].as<int>(), 3);
    EXPECT_FALSE(diagnostic["consecutive_measurement_pair"].as<bool>());
}

TEST_F(BeammapTerminalDiagnostic, MetricPreservesSupportAndNearZeroRules) {
    using Detail = citlali::engine_detail::beammap::ConvergenceMetricDiagnostic;
    Detail detail;
    EXPECT_DOUBLE_EQ(beam.calc_beammap_convergence_delta(0, &detail), 0.);
    EXPECT_EQ(detail.valid_pixels, 25);
    beam.omb_copy.signal[0].setZero();
    EXPECT_TRUE(std::isinf(beam.calc_beammap_convergence_delta(0, &detail)));
    EXPECT_STREQ(detail.reason, "near_zero_previous_power");
    beam.omb.signal[0].setZero();
    EXPECT_DOUBLE_EQ(beam.calc_beammap_convergence_delta(0, &detail), 0.);
    EXPECT_STREQ(detail.reason, "both_near_zero");
    beam.omb.signal[0].setConstant(std::numeric_limits<double>::quiet_NaN());
    EXPECT_TRUE(std::isnan(beam.calc_beammap_convergence_delta(0, &detail)));
    EXPECT_STREQ(detail.reason, "no_common_support");
    beam.omb.signal[0].setOnes();
    beam.omb_copy.signal[0].setOnes();
    beam.omb.weight[0].setZero();
    beam.omb.weight[0](2, 2) = 1.;
    EXPECT_TRUE(std::isnan(beam.calc_beammap_convergence_delta(0, &detail)));
    EXPECT_EQ(detail.valid_pixels, 1);
    EXPECT_STREQ(detail.reason, "insufficient_support");
    beam.omb.weight[0].setConstant(100.); // weights select, not weight sums
    beam.omb.signal[0].setConstant(1.02);
    EXPECT_NEAR(beam.calc_beammap_convergence_delta(0), 0.02, 1e-14);
    beam.params(0, 1) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_NEAR(beam.calc_beammap_convergence_delta(0, &detail), 0.02, 1e-14);
    EXPECT_STREQ(detail.center_source, "previous_fit");
    beam.omb_copy.signal.clear();
    EXPECT_TRUE(std::isnan(beam.calc_beammap_convergence_delta(0, &detail)));
    EXPECT_STREQ(detail.reason, "missing_map");
}

TEST_F(BeammapTerminalDiagnostic, OutputFailurePropagatesBeforeCounterChanges) {
    beam.output_paths.obsnum_dir_name = (directory.path / "absent").string();
    EXPECT_THROW(beam.advance_beammap_iteration_state(profile), std::ios_base::failure);
    EXPECT_EQ(beam.current_iter, 2);
    EXPECT_FALSE(beam.converged.any());
}

}  // namespace
// Focused native-row and exclusion regression for the commissioning bridge.
#include <citlali/core/timestream/beam_readout.h>
#include <unistd.h>

namespace {
TEST(IndependentBeamInputs, RejectsWrongAcquisitionAndKeepsNativeGaps) {
    using namespace independent_beam;
    auto temporary = std::filesystem::temp_directory_path() / ("beam-inputs-" + std::to_string(::getpid()));
    ASSERT_TRUE(std::filesystem::create_directory(temporary));
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() { std::error_code ec; std::filesystem::remove_all(path,ec); }
    } cleanup{temporary};
    auto folder = temporary/"nw0";
    std::filesystem::create_directory(folder);
    std::vector<double> x{1,-2, 3,-4, 5,-6, 7,-8};
    std::vector<unsigned char> good{1,1, 0,1, 1,1, 1,1};
    std::ofstream(folder/"0.xs.f64",std::ios::binary).write(
        reinterpret_cast<const char*>(x.data()), x.size()*sizeof(double));
    std::ofstream(folder/"0.ok.u8",std::ios::binary).write(
        reinterpret_cast<const char*>(good.data()), good.size());
    Inputs packet{temporary,{},{}};
    packet.networks[0] = Network{{{93,0,0,1,1,0},{12,0,1,1,1,1}},2};
    packet.sites[93] = {0,0,0,true,0.0,0.0};
    packet.sites[12] = {0,0,1,false,19.0,-36.0};
    struct Cal {
        Eigen::Index n_dets=2;
        std::map<std::string,Eigen::VectorXd> apt;
        std::map<int,std::pair<Eigen::Index,Eigen::Index>> nw_limits{{0,{0,2}}};
    } cal;
    auto pair=[](double first,double second) {
        Eigen::VectorXd result(2); result<<first,second; return result;
    };
    cal.apt={{"uid",pair(93,12)},{"nw",pair(0,0)},{"array",pair(0,0)},
             {"kids_tone",pair(0,1)},{"tone_freq",pair(100.,110.)},
             {"flag",pair(0,0)},{"duplicate_tone",pair(1,1)}};
    struct Alignment { std::vector<Eigen::VectorXd> network_times; Eigen::VectorXd common_time; } a;
    Eigen::VectorXd times(4); times << 0.,1.,2.,3.;
    a.network_times.push_back(times);
    a.common_time=times;
    auto wrong=cal;
    wrong.apt["uid"](0)=94;
    EXPECT_THROW(bind(wrong,a,packet,20.,{0}),std::runtime_error);
    bind(cal,a,packet,20.,{0});
    EXPECT_EQ(cal.apt["flag"](0),1.);
    EXPECT_EQ(cal.apt[center_az](1),19.);
    EXPECT_EQ(cal.apt["duplicate_tone"](1),0.);
    struct Chunk {
        struct {Eigen::MatrixXd data;} scans;
        struct {Eigen::Matrix<bool,Eigen::Dynamic,Eigen::Dynamic> data;} flags;
        struct {Eigen::VectorXi data;} scan_indices;
    } chunk;
    chunk.scans.data=Eigen::MatrixXd::Zero(3,2);
    chunk.flags.data.setConstant(3,2,false);
    chunk.flags.data(1,1)=true;
    chunk.scan_indices.data.resize(4);
    chunk.scan_indices.data << 1,3,1,3;
    consume(chunk,a,cal,packet,1.,{0});
    EXPECT_TRUE(chunk.flags.data.col(0).all());
    EXPECT_FALSE(chunk.flags.data(0,1));
    EXPECT_DOUBLE_EQ(chunk.scans.data(0,1),-4.);
    EXPECT_TRUE(chunk.flags.data(1,1));
    EXPECT_DOUBLE_EQ(chunk.scans.data(2,1),-8.);
    // A native-invalid sample remains excluded even on a populated eligible row.
    good[3]=0;
    std::ofstream(folder/"0.ok.u8",std::ios::binary).write(
        reinterpret_cast<const char*>(good.data()),good.size());
    chunk.flags.data.setConstant(false);
    consume(chunk,a,cal,packet,1.,{0});
    EXPECT_TRUE(chunk.flags.data(0,1));
}
}

// Append to tests/test_science_map_fits_products.cpp in the qualification build.
#include <citlali/core/pipeline/beammap_map_population.h>
#include <citlali/core/pipeline/map_buffer_allocation.h>
#include <citlali/core/pipeline/timestream_alignment_helpers.h>
#include <citlali/core/pipeline/timestream_scan_context.h>
#include <citlali/core/timestream/beam_readout.h>
#include <unistd.h>

namespace {
namespace beam_time_test {

constexpr double epoch = 1700000000.0;
constexpr double pixel_rad = 0.1 * ASEC_TO_RAD;
constexpr int middle_column = 20;

Eigen::VectorXd unix_times(std::initializer_list<double> offsets) {
    Eigen::VectorXd times(offsets.size());
    Eigen::Index i = 0;
    for (double offset : offsets) times(i++) = epoch + offset;
    return times;
}

template <class T>
void write_native(const std::filesystem::path &path, const std::vector<T> &values) {
    std::ofstream stream(path, std::ios::binary);
    stream.write(reinterpret_cast<const char *>(values.data()),
                 static_cast<std::streamsize>(sizeof(T) * values.size()));
    stream.close();
    ASSERT_TRUE(stream) << path;
}

void set_raw_trajectory(engine::Telescope &telescope, int direction, double rate_hz) {
    telescope.logger = science_map_test_logger();
    telescope.pixel_axes = "altaz";
    telescope.sim_obs = true;
    telescope.fsmp = telescope.d_fsmp = rate_hz;
    auto &raw = telescope.tel_data;
    raw["TelTime"] = unix_times({-0.03, 0.04});
    raw["SourceAz"] = Eigen::Vector2d::Constant(1.0);
    raw["SourceEl"] = Eigen::Vector2d::Constant(0.8);
    raw["TelElAct"] = raw.at("SourceEl");
    // Projected tangent-plane speed is exactly +/-100 arcsec per second.
    raw["TelAzAct"] = raw.at("SourceAz").array() +
        (raw.at("TelTime").array() - epoch) * (direction * 100.0 * ASEC_TO_RAD / std::cos(0.8));
    for (const auto *key : {"TelElCor", "TelAzCor", "TelRa", "TelDec"})
        raw[key] = Eigen::Vector2d::Zero();
    telescope.tel_header["Header.Source.Ra"] = Eigen::VectorXd::Zero(1);
    telescope.tel_header["Header.Source.Dec"] = Eigen::VectorXd::Zero(1);
}

void exercise(int direction, bool equal_clocks, double rate_hz, int second_nw0_displacement,
              double lookup_sec = 0., int first_nw0_displacement = -2, int first_nw1_displacement = 3,
              bool sparse = false, int epoch_shift = 0, bool compare_workers = false) {
    SCOPED_TRACE(::testing::Message() << "slew=" << direction << " equal_clocks=" << equal_clocks
                                     << " sample_rate_hz=" << rate_hz);
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto folder = std::filesystem::temp_directory_path() /
        ("beam-native-map-" + std::to_string(::getpid()) + "-" + std::to_string(nonce));
    ASSERT_TRUE(std::filesystem::create_directory(folder));
    struct Cleanup {
        std::filesystem::path path;
        ~Cleanup() { std::error_code error; std::filesystem::remove_all(path, error); }
    } cleanup{folder};

    Beammap beam;
    auto &cal = beam.calib;
    auto &alignment = beam.alignment;
    auto &telescope = beam.telescope;
    const int lo = sparse ? 9 : 0;
    const int hi = sparse ? 12 : 1;
    const std::vector<Eigen::Index> clock_ids = sparse ? std::vector<Eigen::Index>{hi,lo}
                                                       : std::vector<Eigen::Index>{lo,hi};
    cal.n_dets = cal.n_nws = 2;
    cal.n_arrays = 1;
    cal.run_hwpr = false;
    cal.nw_limits = {{lo, {0, 1}}, {hi, {1, 2}}};
    cal.array_limits = {{0, {0, 2}}};
    cal.apt["nw"] = Eigen::Vector2d(lo, hi);
    cal.apt["uid"] = Eigen::Vector2d(31, 85);
    cal.apt["tone_freq"] = Eigen::Vector2d(600e6, 700e6);
    for (const auto *key : {"array", "flag", "x_t", "y_t", "kids_tone", "duplicate_tone"})
        cal.apt[key] = Eigen::Vector2d::Zero();
    const double period = 1.0 / rate_hz;
    alignment.common_time = unix_times({-period, 0, period, 2.0 * period});
    const double earlier = equal_clocks ? 0 : -0.002;
    const double later = equal_clocks ? 0 : 0.003;
    alignment.network_times = {
        unix_times({-period + earlier, earlier, period + earlier, 2.0 * period + earlier}),
        unix_times({-period + later, later, 2.0 * period + later})};
    if (sparse) std::swap(alignment.network_times[0],alignment.network_times[1]);
    if (epoch_shift) {
        // Include an extra witness at ingress. Project just the two selected
        // networks, with the gapped network first in the packet clock list.
        ASSERT_TRUE(sparse);
        citlali::pipeline::NativeClockInputs clocks;
        for (const int nw : {hi, lo, 7}) {
            const auto &tail = alignment.network_times[nw == hi ? 0 : 1];
            Eigen::VectorXd axis(5 + tail.size());
            axis.head(5) = unix_times({-5., -4., -3., -2., -1.});
            axis.tail(tail.size()) = tail;
            Eigen::MatrixXi ts = Eigen::MatrixXi::Zero(axis.size(), 6);
            std::vector<double> arrival;
            for (Eigen::Index j = 0; j < axis.size(); ++j) {
                arrival.push_back(axis[j] + .003);
                if (nw == hi) axis[j] -= epoch_shift;
                ts(j, 1) = 100 + static_cast<int>(std::floor(axis[j] - epoch));
            }
            clocks.evidence.push_back(citlali::pipeline::screen_native_epoch(nw, axis, ts, arrival));
            clocks.axes.push_back(std::move(axis));
        }
        clocks.finish(false);
        ASSERT_EQ(clocks.evidence[0].applied_sec, epoch_shift);
        ASSERT_EQ(clocks.evidence[1].applied_sec, 0);
        for (int j : {0,1}) alignment.network_times[j] = clocks.axes[j].tail(clocks.axes[j].size()-5);
    }
    // NW1 really lacks its third packet. No masked placeholder in the native files.
    independent_beam::Inputs packet{folder, {}, {}};
    packet.networks[lo] = independent_beam::Network{{{31,lo,0,1,0,0}},1};
    packet.networks[hi] = independent_beam::Network{{{85,hi,0,1,0,0}},1};
    const std::vector<std::vector<double>> signal{{900, 11, -15, 901}, {902, 21, 903}};
    for (int net = 0; net < 2; ++net) {
        const auto dir = folder / ("nw" + std::to_string(net == 0 ? lo : hi));
        ASSERT_TRUE(std::filesystem::create_directory(dir));
        write_native(dir / "0.xs.f64", signal[net]);
        write_native(dir / "0.ok.u8", std::vector<unsigned char>(signal[net].size(), 1));
    }
    independent_beam::bind(cal, alignment, packet, 0.0, clock_ids);
    set_raw_trajectory(telescope, direction, rate_hz);
    citlali::pipeline::NativePointingOffsetsArcsec origin;
    for (const auto *axis : {"az", "alt"}) origin[axis] = Eigen::VectorXd::Zero(1);
    independent_beam::BeamObservationTiming timing{
        137758, citlali::pipeline::RawTelescopeTrajectory{telescope.tel_data},
        citlali::pipeline::NativePointingOffsetModel{origin, unix_times({-0.03, 0.04})},
        clock_ids, 0, 2, lookup_sec};
    citlali::pipeline::interpolate_telescope_data_to_common_time(
        telescope.tel_data, alignment.common_time, true);
    telescope.calc_tan_pointing();

    std::map<std::string, Eigen::VectorXd> offsets;
    for (const auto *axis : {"az", "alt"}) offsets[axis] = Eigen::VectorXd::Zero(4);
    TCData<TCDataKind::RTC, Eigen::MatrixXd> rtc;
    rtc.index.data = 0;
    rtc.scan_indices.data.resize(4);
    rtc.scan_indices.data << 1, 2, 0, 3;
    rtc.scans.data.setZero(4, 2);
    citlali::pipeline::copy_rtc_scan_context(rtc, telescope, offsets);
    citlali::pipeline::initialize_rtc_flags(rtc);
    independent_beam::consume(rtc, alignment, cal, packet, telescope.fsmp, timing);

    auto &proc = beam.rtcproc;
    proc.logger = science_map_test_logger();
    proc.run_timestream = true;
    proc.run_pointing = proc.run_fruit_loops = proc.run_tod_output = false;
    proc.run_polarization = proc.run_kernel = proc.run_despike = false;
    proc.run_tod_filter = proc.run_tod_notch = proc.run_tod_iir_highpass = false;
    proc.run_downsample = proc.run_calibrate = proc.run_extinction = false;
    proc.filter_edge_guard.enabled = false;
    proc.line_audit.enabled = false;
    proc.altaz_destripe.enabled = false;
    proc.network_step_mask.enabled = proc.impulsive_coincidence.enabled = false;
    proc.coherent_iq_mode_observer_enabled = false;
    beam.ptcs.resize(1);
    auto &ptc = beam.ptcs.front();
    ptc.map_indices.data = proc.run(rtc, ptc, cal, telescope, pixel_rad, "detector");
    ASSERT_EQ(ptc.scans.data.rows(), 2);
    ASSERT_FALSE(ptc.flags.data(0, 0));
    ASSERT_FALSE(ptc.flags.data(0, 1));
    ASSERT_FALSE(ptc.flags.data(1, 0));
    ASSERT_TRUE(ptc.flags.data(1, 1));
    ASSERT_DOUBLE_EQ(ptc.scans.data(0, 0), 11.0);
    ASSERT_DOUBLE_EQ(ptc.scans.data(1, 0), -15.0);
    ASSERT_DOUBLE_EQ(ptc.scans.data(0, 1), 21.0);
    ASSERT_TRUE(ptc.beam_native_support);
    EXPECT_EQ(ptc.beam_native_support->obsnum(), 137758);
    EXPECT_EQ(ptc.beam_native_support->scope().subobservation, 0);
    EXPECT_EQ(ptc.beam_native_support->scope().scan, 2);
    for (const auto [net, row, physical] :
         {std::tuple{0, 0, 1}, std::tuple{0, 1, 2}, std::tuple{1, 0, 1}}) {
        const auto &support = ptc.beam_native_support->sample(net == 0 ? lo : hi, row);
        EXPECT_EQ(support.native_row, physical);
        EXPECT_DOUBLE_EQ(support.unix_sec, alignment.network_times[sparse ? 1-net : net](physical));
        EXPECT_DOUBLE_EQ(support.residual_sec, support.unix_sec - alignment.common_time(row + 1));
    }
    const auto &missing = ptc.beam_native_support->sample(hi, 1);
    EXPECT_EQ(missing.native_row, -1);
    EXPECT_FALSE(std::isfinite(missing.unix_sec));
    ptc.weights.data = Eigen::Vector2d(2.0, 3.0);

    beam.calib_scans = {cal};
    beam.naive_mm.logger = science_map_test_logger();
    beam.naive_mm.run_polarization = false;
    auto &map = beam.omb;
    map.map_grouping = "detector";
    map.parallel_policy = "seq";
    map.n_rows = 3;
    const int origin_column = lookup_sec == 0. ? middle_column : 2 * middle_column;
    map.n_cols = 2 * origin_column + 1;
    map.pixel_size_rad = pixel_rad;
    citlali::pipeline::allocate_map_matrices(map, 2, false, false, false, false);
    std::vector<int> scan_in{0}, scan_out(1);
    int visited = 0;
    ::mapmaking::BeamMapWork *work = nullptr;
    const Eigen::Matrix<bool, Eigen::Dynamic, 1> *active = nullptr;
    const auto accumulate = [&] {
        citlali::pipeline::populate_beammap_maps_production(
            citlali::config::MapGrouping::detector, citlali::config::MapMethod::naive,
            "seq", beam.jinc_mm, beam.naive_mm, map, beam.cmb, beam.ptcs,
            beam.calib_scans, scan_in, scan_out, telescope, cal.apt.at("array"),
            false, active, beam.naive_mm.logger, [&] { ++visited; }, work);
    };
    accumulate();
    ASSERT_EQ(visited, 1);
    // Independent analytic pixel oracle including the gap, sign and RTC trim.
    const int first0 = origin_column + direction * (equal_clocks ? 0 : first_nw0_displacement);
    const int second0 = origin_column + direction * second_nw0_displacement;
    const int first1 = origin_column + direction * (equal_clocks ? 0 : first_nw1_displacement);
    auto weights0 = Eigen::MatrixXd::Zero(map.n_rows, map.n_cols).eval();
    auto weights1 = weights0;
    auto numerator0 = weights0;
    auto numerator1 = weights0;
    weights0(1, first0) = weights0(1, second0) = 2.0;
    weights1(1, first1) = 3.0;
    numerator0(1, first0) = 22.0;
    numerator0(1, second0) = -30.0;
    numerator1(1, first1) = 63.0;
    EXPECT_EQ(map.weight.at(0), weights0);
    EXPECT_EQ(map.weight.at(1), weights1);
    EXPECT_EQ(map.signal.at(0), numerator0);
    EXPECT_EQ(map.signal.at(1), numerator1);
    if (compare_workers) {
        ::mapmaking::BeamMapWork parallel{2};
        work = &parallel;
        map.parallel_policy = "omp";
        ptc.kernel.data = ptc.scans.data;
        const auto clear = [&] {
            citlali::pipeline::clear_map_matrix_products(map);
            citlali::pipeline::allocate_map_matrices(map, 2, false, true, true, false);
        };
        // Compare two successive additions with repeated pixels, including
        // the missing occurrence. Detector index is deliberately not map ID.
        ptc.map_indices.data << 1, 0;
        const auto compare = [&](bool disjoint) {
            work = nullptr;
            clear();
            accumulate();
            accumulate();
            const auto signal_ref = map.signal, weight_ref = map.weight;
            const auto kernel_ref = map.kernel, coverage_ref = map.coverage;
            work = &parallel;
            const auto before = parallel.parallel_scans;
            clear();
            accumulate();
            accumulate();
            EXPECT_EQ(parallel.parallel_scans - before, disjoint ? 2U : 0U);
            for (int i : {0, 1}) {
                EXPECT_EQ(map.signal.at(i), signal_ref.at(i));
                EXPECT_EQ(map.weight.at(i), weight_ref.at(i));
                EXPECT_EQ(map.kernel.at(i), kernel_ref.at(i));
                EXPECT_EQ(map.coverage.at(i), coverage_ref.at(i));
            }
        };
        compare(true);
        EXPECT_EQ(map.signal.at(0), 2. * numerator1);
        EXPECT_EQ(map.signal.at(1), 2. * numerator0);
        EXPECT_EQ(map.kernel.at(0), map.signal.at(0));
        EXPECT_GT(map.coverage.at(0).sum(), 0.);
        Eigen::Matrix<bool, Eigen::Dynamic, 1> live(2);
        live << false, true;
        active = &live;
        compare(true);
        EXPECT_TRUE(map.weight.at(0).isZero());
        EXPECT_EQ(map.signal.at(1), 2. * numerator0);
        active = nullptr;
        ptc.map_indices.data << 0, 0;
        compare(false);
        EXPECT_TRUE(map.weight.at(1).isZero());
        ptc.map_indices.data << 0, 1;
        clear();
        const auto completed = visited;
        const auto largest = std::numeric_limits<double>::max();
        ptc.scans.data(0, 1) = largest;
        EXPECT_THROW(accumulate(), std::runtime_error);
        EXPECT_TRUE(map.weight.at(0).isZero());
        // Finite sparse delta, overflow only against the second destination.
        ptc.scans.data(0, 1) = largest / 4.;
        map.signal.at(1)(1, first1) = largest;
        EXPECT_THROW(accumulate(), std::runtime_error);
        EXPECT_EQ(visited, completed);
        EXPECT_TRUE(map.signal.at(0).isZero());
        EXPECT_TRUE(map.kernel.at(0).isZero());
        EXPECT_TRUE(map.coverage.at(0).isZero());
        EXPECT_TRUE(map.weight.at(0).isZero());
        EXPECT_EQ(map.signal.at(1)(1, first1), largest);
        EXPECT_EQ(parallel.scans, 6U);
    }
    if (equal_clocks) {
        // Equal clock phases could hide accidental fallback in a numerical comparison.
        ptc.beam_native_support.reset();
        EXPECT_THROW(accumulate(), std::logic_error);
        EXPECT_EQ(visited, 1);
        EXPECT_EQ(map.weight.at(0), weights0);
        EXPECT_EQ(map.weight.at(1), weights1);
    }
}

TEST(BeamNativeTime, ForwardSlewUsesNativePhaseAndPreservesGap) { exercise(1, false, 100., 8); }
TEST(BeamNativeTime, ReverseSlewUsesNativePhaseAndPreservesGap) { exercise(-1, false, 100., 8); }
TEST(BeamNativeTime, CoincidentClocksReproduceTickPixels) { exercise(1, true, 100., 10); }
TEST(BeamNativeTime, ParallelMapsMatchBothSlewsAndCommitAtomically) {
    for (int direction : {-1, 1})
        exercise(direction, false, 122.0703125, 23, .016384, 14, 19, true, 1, true);
}
TEST(BeamNativeTime, ParallelMapBudgetRequiresExplicitConcurrentRuntime) {
    using Work = ::mapmaking::BeamMapWork;
    EXPECT_EQ(Work::runtime_budget(nullptr, "omp", 16), 16U);
    EXPECT_EQ(Work::runtime_budget(nullptr, "omp", 6), 6U);
    EXPECT_EQ(Work::runtime_budget(nullptr, "omp", 1), 1U);
    EXPECT_EQ(Work::runtime_budget(nullptr, "seq", 16), 1U);
    EXPECT_EQ(Work::runtime_budget("serial", "omp", 16), 1U);
    EXPECT_EQ(Work::runtime_budget("parallel", "omp", 16), 16U);
    EXPECT_THROW(Work::runtime_budget("parallel", "seq", 16), std::invalid_argument);
    EXPECT_THROW(Work::runtime_budget("", "omp", 16), std::invalid_argument);
    EXPECT_EQ(Work::resolve("serial", "omp", 16), 1U);
    EXPECT_EQ(Work::resolve("parallel", "omp", 16), 16U);
    EXPECT_THROW(Work::resolve("parallel", "seq", 16), std::invalid_argument);
    EXPECT_THROW(Work::resolve("parallel", "omp", 1), std::invalid_argument);
    EXPECT_THROW(Work::resolve("paralell", "omp", 16), std::invalid_argument);
}
TEST(BeamNativeTime, Neptune137758Cadence) {
    // (8.192 - 2) ms at +100 arcsec/s puts the second NW0 sample at +0.6192 arcsec.
    exercise(1, false, 122.0703125, 6);
}

TEST(BeamSparseNetwork, ShiftedForwardSparseReorderedClocksAndGap) {
    exercise(+1, false, 122.0703125, 23, .016384, 14, 19, true);
}
TEST(BeamSparseNetwork, ShiftedReverseSparseReorderedClocksAndGap) {
    exercise(-1, false, 122.0703125, 23, .016384, 14, 19, true);
}
TEST(BeamSparseNetwork, CorrectedEpochThenLookupReachesPixelsOnBothSlews) {
    for (const int correction : {-1, 1})
        for (const int slew : {-1, 1})
            exercise(slew, false, 122.0703125, 23, .016384, 14, 19, true, correction);
}
TEST(BeamSparseNetwork, RejectsMissingAndDuplicateClockIds) {
    EXPECT_THROW(independent_beam::beam_clock_slot({9,12}, 10), std::invalid_argument);
    EXPECT_THROW(independent_beam::beam_clock_slot({9,9}, 9), std::invalid_argument);
}

}  // namespace beam_time_test
}  // namespace

#include "beam_processing_fixture.inc"
#include "beam_processing_rtc.inc"
#include "beam_processing_ptc.inc"
#include "beam_processing_fruit.inc"
#include "beam_processing_cycle.inc"
#include "beam_processing_selection.inc"
#include "beam_processing_export.inc"
#include "beam_offset_fixture.inc"

#include "apt_crossing_fixture.inc"

// The owner-run 137758 diagnostic keeps the statistical fit weights
// unchanged and normalizes only the geometric signal coefficients.
TEST(BeamInterpolation, SupportedCornersUseGeometryAndKeepRealZeros) {
    using namespace beammap_empirical_template_utils;
    Eigen::MatrixXd x(2,2), w(2,2);
    x << 0., 8., 8., 8.;
    w << 0., 100., 1., 1.;
    EXPECT_DOUBLE_EQ(bilinear_sample(x, .5, .25), 5.);
    EXPECT_DOUBLE_EQ(supported_signal(x, w, .5, .25), 8.);
    w(0,0) = 1.;
    EXPECT_DOUBLE_EQ(supported_signal(x, w, .5, .25), 5.);
    EXPECT_DOUBLE_EQ(supported_signal(x, w, 0., 0.), 0.);
    x(1,0) = std::numeric_limits<double>::quiet_NaN();
    w(1,1) = -1.;
    EXPECT_DOUBLE_EQ(supported_signal(x, w, .5, .25), 2.);
    w(0,0) = 0.;
    EXPECT_TRUE(std::isnan(supported_signal(x, w, 0., 0.)));
    w(0,1) = std::numeric_limits<double>::infinity();
    EXPECT_TRUE(std::isnan(supported_signal(x, w, .5, .25)));
    w.setOnes();
    EXPECT_TRUE(std::isnan(supported_signal(x, w, -.1, .1)));
    EXPECT_TRUE(std::isnan(supported_signal(x, w, .2, 1.)));
    EXPECT_TRUE(std::isnan(supported_signal(x, w, x(1,0), 0.)));
    w.resize(1,2);
    EXPECT_THROW(supported_signal(x, w, 0., 0.), std::invalid_argument);
}

TEST(BeamInterpolation, SparseRowsKeepBackgroundPeakAndDetectorAmplitude) {
    Beammap beam;
    beam.calib.n_dets = beam.map_indices.n_maps = 1;
    beam.params = Eigen::MatrixXd::Zero(1,6);
    beam.params.row(0).head(3) << 8., 50., 50.25;
    beam.reset_empirical_template_calibration_columns();
    beam.omb.signal.assign(1, Eigen::MatrixXd::Zero(101,101));
    beam.omb.weight.assign(1, Eigen::MatrixXd::Zero(101,101));
    auto &z = beam.omb.signal[0];
    auto &w = beam.omb.weight[0];
    for (int r = 0; r <= 100; r += 2) {
        z.row(r).setConstant(3.);
        w.row(r).setConstant(4.);
        if (std::abs(r - 50) <= 4) {
            z.row(r).segment(46,9).setConstant(7.);
            z(r,50) = 11.;
        }
    }
    const auto g = beam.make_empirical_template_geometry(1.);
    Eigen::MatrixXd cut;
    double peak = 0.;
    ASSERT_TRUE(beam.extract_empirical_template_normalized_cut(0, g, cut, peak));
    EXPECT_DOUBLE_EQ(peak, 8.);
    EXPECT_DOUBLE_EQ(cut(g.center - 1, g.center), 1.);
    EXPECT_DOUBLE_EQ(cut(g.center, g.center + 1), .5);
    EXPECT_DOUBLE_EQ(cut(g.center, g.center + 8), 0.);
    // 5 populated rows, each used twice, each with 9 nonzero pixels.
    // Statistical coefficients retain the .25/.75 fractional coverage.
    const auto samples = beam.collect_empirical_template_fit_samples(0, cut, 50.25, 50., 3., g);
    ASSERT_EQ(samples.w.size(), 90u);
    EXPECT_DOUBLE_EQ(samples.w.front(), 1.);
    EXPECT_DOUBLE_EQ(samples.w.back(), 3.);
    Beammap::BeammapTemplateFitResult fit;
    ASSERT_TRUE(beam.solve_empirical_template(0, cut, g, fit));
    EXPECT_NEAR(fit.amp, 8., 1e-12);
    EXPECT_NEAR(fit.offset, 0., 1e-12);
    EXPECT_DOUBLE_EQ(beam.calib.apt["map_peak_amp"](0), 8.);
    w.setZero();
    EXPECT_FALSE(beam.solve_empirical_template(0, cut, g, fit));
    EXPECT_FALSE(beam.extract_empirical_template_normalized_cut(0, g, cut, peak));
}

#include "native_prior_test.inc"
