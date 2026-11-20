#include <citlali/core/engine/kidsproc.h>

#include <gtest/gtest.h>
#include <spdlog/sinks/stdout_color_sinks.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>

namespace {

constexpr auto fixture_relative_path =
    "data_lmt/toltec/ics/toltec0/"
    "toltec0_018230_111_0000_2024_05_20_13_40_08_timestream.nc";

[[nodiscard]] auto fixture_path() -> std::filesystem::path
{
    return std::filesystem::path{std::getenv("TOLTECA_TEST_DATA_ROOT")} /
           fixture_relative_path;
}

void ensure_citlali_logger()
{
    if (!spdlog::get("citlali_logger")) {
        static_cast<void>(spdlog::stdout_color_mt("citlali_logger"));
    }
}

TEST(KidsDataProc, PreservesReaderSliceAndRejectsMissingNormalization)
{
    if (std::getenv("TOLTECA_TEST_DATA_ROOT") == nullptr) {
        GTEST_SKIP()
            << "set TOLTECA_TEST_DATA_ROOT to run the real-file test";
    }
    ensure_citlali_logger();
    const auto path = fixture_path();
    ASSERT_TRUE(std::filesystem::is_regular_file(path)) << path;

    const auto item = RawObs::DataItem::from_config(
        tula::config::YamlConfig::from_str(
            fmt::format(
                "meta:\n  interface: toltec0\nfilepath: '{}'\n",
                path.string())));
    auto processor = KidsDataProc::from_config(
        tula::config::YamlConfig::from_str(
            fmt::format(
                "solver:\n"
                "  fitreportdir: '{}'\n"
                "  parallel_policy: seq\n"
                "  extra_output: false\n",
                path.parent_path().string())));
    const tula::container_utils::Slice<int> slice{0, 3, 1};

    const auto adapted = processor.load_data_item(item, slice);
    const auto direct = kids::toltec::read_raw_timestream_slice(
        path, kids::toltec::SampleSlice{0, 3, 1});
    auto expected_meta = direct.meta;
    expected_meta.set("citlali_network", 0);
    expected_meta.set("model_params_file", std::string{});
    expected_meta.set("model_params_nc", path.string());
    expected_meta.set("model_stubs", std::string{"[]"});
    EXPECT_EQ(adapted.meta.pformat(), expected_meta.pformat());
    EXPECT_TRUE(adapted.is.data.isApprox(direct.is.data));
    EXPECT_TRUE(adapted.qs.data.isApprox(direct.qs.data));
    EXPECT_TRUE(
        adapted.wcs.time_axis.data.isApprox(direct.wcs.time_axis.data));
    EXPECT_TRUE(
        adapted.wcs.tone_axis.data.isApprox(direct.wcs.tone_axis.data));
    EXPECT_EQ(
        adapted.wcs.tone_axis.row_labels.labels(),
        direct.wcs.tone_axis.row_labels.labels());

    // This historical fixture has no calibration accumulation length. Both
    // entry points must reject it, rather than assume a normalization divisor.
    auto check_normalization = [](auto solve) {
        try {
            solve();
            FAIL() << "Missing calibration normalization was accepted";
        } catch (const kids::reduce::Error &error) {
            EXPECT_EQ(error.code(), kids::reduce::ErrorCode::normalization);
        }
    };
    check_normalization([&] { processor.reduce_data_item(item, slice); });
    check_normalization([&] {
        processor.solver()(direct, KidsDataProc::Solver::Config{{"model_params_nc", path.string()}});
    });
}

} // namespace
