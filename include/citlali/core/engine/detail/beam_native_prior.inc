// Same nearest-pixel projection as the detector naive map. Index geometry once per pass.
void Beammap::index_native_prior_samples() {
    native_prior_pixels.clear();
    if (ptcs.empty() || ptcs.size() != calib_scans.size() ||
        !(omb.pixel_size_rad > 0.) || omb.n_rows <= 0 || omb.n_cols <= 0)
        throw std::logic_error("Incomplete native BEAM prior geometry");
    if (!ptcs.front().beam_native_support) throw std::logic_error("First BEAM prior scan lacks a native clock");
    const auto &scope = ptcs.front().beam_native_support->scope();
    for (const auto &[nw, limits] : calib.nw_limits) {
        auto &pixels = native_prior_pixels[nw];
        pixels.resize(omb.n_rows * omb.n_cols);
        for (std::size_t scan = 0; scan < ptcs.size(); ++scan) {
            const auto &chunk = ptcs[scan];
            if (!chunk.beam_native_support || chunk.beam_native_support->scope() != scope ||
                chunk.index.data != static_cast<Eigen::Index>(scan) ||
                chunk.flags.data.cols() != calib.n_dets || chunk.weights.data.size() != calib.n_dets)
                throw std::logic_error("Missing native scan identity or detector mask for BEAM prior");
            const auto &samples = chunk.beam_native_support->network_samples(nw);
            if (samples.size() != static_cast<std::size_t>(chunk.flags.data.rows()))
                throw std::logic_error("Native BEAM prior samples and mask lengths differ");
            for (std::size_t i = 0; i < samples.size(); ++i) {
                const auto &s = samples[i];
                if (s.association != independent_beam::BeamAssociation::pointed) continue;
                const double row = s.el_rad / omb.pixel_size_rad + (omb.n_rows-1)/2.;
                const double col = s.az_rad / omb.pixel_size_rad + (omb.n_cols-1)/2.;
                if (!(row > -.5 && row < omb.n_rows-.5 && col > -.5 && col < omb.n_cols-.5)) continue;
                pixels[std::llround(row)*omb.n_cols + std::llround(col)].emplace_back(scan,i);
            }
        }
    }
}

// Take the closest contributing occurrence to the candidate center within its pixel.
// Stable scan/row order breaks ties. A pixel with no eligible occurrence has no frame.
double Beammap::native_prior_elevation(Eigen::Index det, double row, double col) const {
    double elevation = std::numeric_limits<double>::quiet_NaN();
    if (!(row > -.5 && row < omb.n_rows-.5 && col > -.5 && col < omb.n_cols-.5)) return elevation;
    const int nw = static_cast<int>(calib.apt.at("nw")(det));
    const auto &hits = native_prior_pixels.at(nw).at(std::llround(row)*omb.n_cols + std::llround(col));
    const double x = (col-(omb.n_cols-1)/2.) * omb.pixel_size_rad;
    const double y = (row-(omb.n_rows-1)/2.) * omb.pixel_size_rad;
    double best = std::numeric_limits<double>::infinity();
    for (const auto &[scan,i] : hits) {
        const auto &chunk = ptcs[scan];
        const auto &apt = calib_scans[scan].apt;
        if (apt.at("nw")(det) != nw || chunk.map_indices.data(det) != det)
            throw std::logic_error("BEAM prior detector differs from native map identity");
        if (chunk.flags.data(i,det) || apt.at("flag")(det) != 0. ||
            !(chunk.weights.data(det) > 0.) || !std::isfinite(chunk.weights.data(det))) continue;
        const auto &s = chunk.beam_native_support->network_samples(nw).at(i);
        const double dx = x-s.az_rad, dy = y-s.el_rad;
        const double d2 = dx*dx + dy*dy;
        if (d2 < best) {
            best = d2;
            elevation = s.actual_el_rad;
        }
    }
    return elevation;
}
