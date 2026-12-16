// Test-only transport for the existing live POINT child. The C++ owner
// runs M0 through the terminal pass, without a Python callback per pass.
#include "point_native.h"
#include "citlali/core/utils/sha256.h"
#include <iostream>
#include <stdexcept>

int main(int argc, char **argv) try {
    if (argc != 5)
        throw std::invalid_argument("usage: loop WORK OBSERVATION BUDGET WORKERS");
    auto send = [](int, const auto &, const auto &output, const auto &) {
        auto descriptor = output.parent_path() / "development.yaml";
        auto sha = citlali::utils::sha256_file(descriptor);
        std::cout << sha << std::endl;
        std::string reply;
        if (!std::getline(std::cin, reply) || reply != sha ||
            citlali::utils::sha256_file(descriptor) != sha)
            throw std::runtime_error("native map pass did not acknowledge descriptor");
    };
    citlali::cli::native_point::drive(std::filesystem::absolute(argv[1]), argv[2],
                                     std::stoi(argv[3]), std::stoi(argv[4]), send);
} catch (const std::exception &e) {
    std::cerr << "POINT native feedback: " << e.what() << "\n";
    return 1;
}
