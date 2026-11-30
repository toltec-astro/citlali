// Definition follows Beammap. Coordinates refer to the detector map before
// reference subtraction and derotation. The elevation used by the APT is the
// corrected physical elevation (raw TelElAct - TelElCor) in radians at the
// pointing time, matching the telescope stream after calc_tan_pointing().
#include <fstream>
#include <iomanip>

void Beammap::record_native_apt_crossings() {
    using independent_beam::AptCrossing;
    using independent_beam::AptTrackBounds;
    using independent_beam::BeamAssociation;
    if (ptcs.empty() || calib_scans.size() != ptcs.size() ||
        converged.size() != calib.n_dets || good_fits.size() != calib.n_dets ||
        params.rows() != calib.n_dets || params.cols() < 3 ||
        omb.pixel_size_rad <= 0. || !std::isfinite(omb.pixel_size_rad) ||
        omb.n_rows <= 0 || omb.n_cols <= 0) {
        throw std::logic_error("Incomplete native BEAM APT map or scan domain");
    }
    if (current_iter == 0) native_apt_crossings.assign(calib.n_dets, {});
    if (native_apt_crossings.size() != static_cast<std::size_t>(calib.n_dets))
        throw std::logic_error("Missing native APT crossing history");
    if (!ptcs.front().beam_native_support)
        throw std::logic_error("First APT scan lacks native timing");
    const auto &scope = ptcs.front().beam_native_support->scope();

    // Same nearest-pixel support as the naive mapper (half-away-from-zero).
    const auto in_map = [&](double x, double y) {
        const double col = x / omb.pixel_size_rad + (omb.n_cols-1)/2.;
        const double row = y / omb.pixel_size_rad + (omb.n_rows-1)/2.;
        return col > -0.5 && col < omb.n_cols-0.5 &&
               row > -0.5 && row < omb.n_rows-0.5;
    };
    std::map<int, std::vector<AptTrackBounds>> bounds;
    for (const auto &entry : calib.nw_limits) {
        const auto nw = entry.first;
        auto &tracks = bounds[nw];
        tracks.resize(ptcs.size());
        for (std::size_t scan = 0; scan < ptcs.size(); ++scan) {
            const auto &chunk = ptcs[scan];
            if (!chunk.beam_native_support || chunk.beam_native_support->scope() != scope ||
                chunk.index.data != static_cast<Eigen::Index>(scan) ||
                chunk.flags.data.cols() != calib.n_dets ||
                chunk.weights.data.size() != calib.n_dets ||
                chunk.map_indices.data.size() != calib.n_dets ||
                calib_scans[scan].apt.at("flag").size() != calib.n_dets)
                throw std::logic_error("Incomplete native APT scan identity or mask");
            const auto &samples = chunk.beam_native_support->network_samples(nw);
            if (samples.size() != static_cast<std::size_t>(chunk.flags.data.rows()))
                throw std::logic_error("APT crossing samples and PTC masks differ in length");
            for (const auto &s : samples)
                if (s.association == BeamAssociation::pointed && in_map(s.az_rad, s.el_rad))
                    tracks[scan].add(s);
        }
    }
    for (Eigen::Index det = 0; det < calib.n_dets; ++det) {
        auto &crossing = native_apt_crossings.at(det);
        // Frozen detector maps and fits retain the crossing from their own pass.
        if (converged(det)) continue;
        crossing = AptCrossing{};
        crossing.map_iteration = current_iter;
        if (!good_fits(det)) continue;
        const double x = (params(det,1) - (omb.n_cols-1)/2.) * omb.pixel_size_rad;
        const double y = (params(det,2) - (omb.n_rows-1)/2.) * omb.pixel_size_rad;
        if (!in_map(x, y)) continue;

        const int network = static_cast<int>(calib.apt.at("nw")(det));
        std::vector<std::pair<double,std::size_t>> order;
        const auto &tracks = bounds.at(network);
        order.reserve(tracks.size());
        for (std::size_t scan = 0; scan < tracks.size(); ++scan) {
            const auto &chunk = ptcs[scan];
            const double weight = chunk.weights.data(det);
            if (!std::isfinite(weight) || weight <= 0. ||
                calib_scans[scan].apt.at("flag")(det) != 0.) continue;
            const double d2 = tracks[scan].minimum_distance2(x, y);
            if (std::isfinite(d2)) order.emplace_back(d2, scan);
        }
        std::sort(order.begin(), order.end());
        double best2 = std::numeric_limits<double>::infinity();
        for (const auto &[bound2, scan] : order) {
            if (bound2 > best2) break;
            const auto &chunk = ptcs[scan];
            const auto &support = *chunk.beam_native_support;
            const auto flags = chunk.flags.data.col(det);
            if (chunk.map_indices.data(det) != det ||
                support.detector_network(calib_scans[scan].apt, det, flags) != network ||
                support.detector_network(calib.apt, det, flags) != network)
                throw std::logic_error("APT detector identity differs from the detector map");
            const auto &samples = support.network_samples(network);
            for (Eigen::Index i = 0; i < flags.size(); ++i) {
                if (flags(i)) continue;
                const auto &s = samples[i];
                if (s.association != BeamAssociation::pointed)
                    throw std::logic_error("Unflagged APT crossing lacks native pointing");
                if (!in_map(s.az_rad, s.el_rad)) continue;
                const double dx = s.az_rad-x, dy = s.el_rad-y;
                const double d2 = dx*dx + dy*dy;
                const auto scan_number = chunk.index.data+1;
                if (d2 < best2 || (d2 == best2 && scan_number < crossing.scan)) {
                    best2 = d2;
                    crossing.scan = scan_number;
                    crossing.sample = s;
                    crossing.separation_arcsec = std::sqrt(d2)*RAD_TO_ASEC;
                    crossing.pointing_lookup_offset_sec = support.pointing_lookup_offset_sec();
                }
            }
        }
    }
}

void Beammap::write_native_apt_crossings() const {
    const auto path = std::filesystem::path(output_paths.obsnum_dir_name) /
                      "raw" / "beammap_native_apt_crossings.csv";
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(path);
    out << "obsnum,subobsnum,acquisition_scan,uid,network,channel,map_iteration,"
           "telescope_scan,native_occurrence,native_unix_sec,residual_sec,"
           "pointing_lookup_offset_sec,az_arcsec,el_arcsec,separation_arcsec,"
           "derot_elev_rad\n" << std::setprecision(17);
    const auto &scope = ptcs.front().beam_native_support->scope();
    for (Eigen::Index d = 0; d < calib.n_dets; ++d) {
        const auto &c = native_apt_crossings.at(d);
        const auto &s = c.sample;
        out << scope.observation << ',' << scope.subobservation << ',' << scope.scan
            << ',' << calib.apt.at("uid")(d) << ',' << calib.apt.at("nw")(d)
            << ',' << calib.apt.at("kids_tone")(d) << ',' << c.map_iteration
            << ',' << c.scan << ',' << s.native_row << ',' << s.unix_sec << ','
            << s.residual_sec << ',' << c.pointing_lookup_offset_sec
            << ',' << s.az_rad*RAD_TO_ASEC << ',' << s.el_rad*RAD_TO_ASEC
            << ',' << c.separation_arcsec << ',' << s.actual_el_rad << '\n';
    }
    out.close();
}
