#include <gtest/gtest.h>

#include <citlali/core/utils/utils.h>

#include <cstdlib>
#include <ctime>

namespace {

// Formats the time with TZ set to the zone, then restores TZ.
std::string unix_to_utc_in(const char *zone, double t) {
    const char *tz = std::getenv("TZ");
    const std::string tz_saved = tz ? tz : "";
    setenv("TZ", zone, 1);
    tzset();
    const auto value = engine_utils::unix_to_utc(t);
    if (tz) {
        setenv("TZ", tz_saved.c_str(), 1);
    } else {
        unsetenv("TZ");
    }
    tzset();
    return value;
}

} // namespace

// 152389's observation date as Unity's redu09 recorded it (DATEOBS0).
TEST(unix_to_utc, IndependentOfTimeZone)
{
    const double t = 1771482887.0;
    EXPECT_EQ(unix_to_utc_in("UTC", t), "2026-02-19.06:34:47");
    EXPECT_EQ(unix_to_utc_in("Europe/Madrid", t), "2026-02-19.06:34:47");
    EXPECT_EQ(unix_to_utc_in("America/New_York", t), "2026-02-19.06:34:47");
}
