// Serial, read-only comparison driver. Does not publish science products.
#include "citlali/core/point/final_measurement.h"
#include <fitsio.h>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <memory>
#include <limits>
#include <stdexcept>
using namespace citlali::point;

namespace {
void check(int s) {
    if (!s)
        return;
    char message[FLEN_STATUS]{};
    fits_get_errstatus(s, message);
    throw std::runtime_error(message);
}
void require(bool ok, const char *why) {
    if (!ok)
        throw std::runtime_error(why);
}
void close_file(fitsfile *f) {
    int s = 0;
    fits_close_file(f, &s);
}
struct Reader {
    std::unique_ptr<fitsfile, decltype(&close_file)> file{nullptr, close_file};
    explicit Reader(const char *path) {
        fitsfile *f = nullptr;
        int s = 0;
        fits_open_diskfile(&f, path, READONLY, &s);
        check(s);
        file.reset(f);
    }
    double number(const char *key) {
        double value = 0;
        int s = 0;
        fits_read_key(file.get(), TDOUBLE, key, &value, nullptr, &s);
        check(s);
        return value;
    }
    std::string label(const char *key) {
        char value[FLEN_VALUE]{};
        int s = 0;
        fits_read_key(file.get(), TSTRING, key, value, nullptr, &s);
        check(s);
        return value;
    }
    std::vector<double> plane(Map &m, const char *name = nullptr) {
        int s = 0, dim = 0, data = 0, hdu = 0, missing = 0;
        long axes[2]{};
        auto *f = file.get();
        if (name)
            fits_movnam_hdu(f, IMAGE_HDU, const_cast<char *>(name), 0, &s);
        fits_get_img_dim(f, &dim, &s);
        fits_get_img_size(f, 2, axes, &s);
        fits_verify_chksum(f, &data, &hdu, &s);
        check(s);
        require(dim == 2 && data == 1 && hdu == 1, "bad image or checksum");
        require(axes[0] > 0 && axes[1] > 0 && axes[0] <= std::numeric_limits<int>::max() / axes[1],
                "bad shape");
        if (!name) {
            m.cols = int(axes[0]);
            m.rows = int(axes[1]);
        }
        require(m.cols == axes[0] && m.rows == axes[1], "plane dimensions differ");
        std::vector<double> out(size_t(m.cols) * m.rows);
        double fill = std::numeric_limits<double>::quiet_NaN();
        fits_read_img(f, TDOUBLE, 1, out.size(), &fill, out.data(), &missing, &s);
        check(s);
        return out;
    }
    Map load() {
        require(label("ASTFRAME") == "delta-source-AltAz" && label("CTYPE1") == "AZOFFSET" &&
                    label("CTYPE2") == "ELOFFSET" && label("CUNIT1") == "arcsec" &&
                    label("CUNIT2") == "arcsec" && label("BUNIT") == "mJy/beam" &&
                    number("CRVAL1") == 0 && number("CRVAL2") == 0,
                "unexpected frame or units");
        Map m;
        m.ref_x = number("CRPIX1");
        m.ref_y = number("CRPIX2");
        m.step_x = number("CDELT1");
        m.step_y = number("CDELT2");
        m.beam = number("NOMBFWHM");
        m.signal = plane(m);
        m.normalization = plane(m, "NORMALIZATION");
        for (double x : plane(m, "SCI_SUPPORT")) {
            require(x == 0 || x == 1, "nonbinary support");
            m.support.push_back(static_cast<std::uint8_t>(x));
        }
        return m;
    }
};
} // namespace
int main(int argc, char **argv) {
    if (argc < 2) {
        std::cerr << "usage: point_saved_fit MAP.fits [...]\n";
        return 2;
    }
    std::cout << std::setprecision(17);
    for (int i = 1; i < argc; ++i)
        try {
            Reader reader(argv[i]);
            auto band = reader.label("ARRAY");
            auto fit = measure_final(reader.load());
            std::string status = fit.status == FitStatus::failed ? "failed/" : "unavailable/";
            std::cout << band << ' ' << (fit.accepted() ? "accepted" : status + fit.reason) << ' '
                      << fit.fit_pixels << ' ' << fit.core << ' ' << fit.rank << ' '
                      << fit.evaluations;
            for (int n : fit.nominal)
                std::cout << ' ' << n;
            for (int n : fit.quadrants)
                std::cout << ' ' << n;
            for (auto &a : {fit.seed, fit.fitted})
                for (int k = 0; k < 7; ++k)
                    std::cout << ' ' << (a ? (*a)[k] : NAN);
            std::cout << ' ' << fit.sigma_amplitude.value_or(NAN) << ' ' << fit.snr.value_or(NAN);
            auto row = measured_row(fit);
            if (row)
                std::cout << ' ' << row->amplitude << ' ' << row->az_arcsec << ' '
                          << row->el_arcsec;
            std::cout << '\n';
        } catch (const std::exception &e) {
            std::cerr << argv[i] << ": " << e.what() << '\n';
            return 1;
        }
}
