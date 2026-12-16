#include "map_reader.h"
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
