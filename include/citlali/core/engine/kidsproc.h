#pragma once

#include <kids/timestream/solver.h>
#include <kids/io/toltec.h>
#include <kids/toltec/timestream.h>

#include <tula/datatable.h>
#include <tula/filename.h>

#include <citlali/core/utils/fits_io.h>
#include <citlali/core/engine/io.h>
#include <citlali/core/engine/kids_readout.h>

/**
 * @brief The KIDs data solver struct
 * This wraps around the kids config
 */

struct KidsDataProc : ConfigMapper<KidsDataProc> {
    using Base = ConfigMapper<KidsDataProc>;
    using RawTimeStream = kids::toltec::RawTimeStream;
    using RawTimeStreamMeta = kids::toltec::RawTimeStreamMeta;
    using Solver = kids::TimeStreamSolver;

    // get logger
    std::shared_ptr<spdlog::logger> logger = spdlog::get("citlali_logger");

    KidsDataProc(config_t config)
        : Base{std::move(config)},
          m_solver{Solver::Config{
              {"exmode", this->config().get_str(std::tuple{"solver", "parallel_policy"})},
              {"extra_output", false},
          }} {
        const auto policy_key=std::tuple{"solver", "sample_acceptance"};
        if(this->config().has(policy_key)) sample_acceptance=this->config().get_str(policy_key);
        acceptance=kids::reduce::parse_sample_acceptance(sample_acceptance);
        m_solver.config.set("sample_acceptance", sample_acceptance);
        const auto key=std::tuple{"solver", "joint_state_step_max"};
        if (this->config().has(key))
            m_solver.config.set("joint_state_step_max", this->config().get_typed<double>(key));
    }

    static auto check_config(const config_t &config)
        -> std::optional<std::string> {
        // get logger
        std::shared_ptr<spdlog::logger> logger = spdlog::get("citlali_logger");

        std::vector<std::string> missing_keys;
        logger->debug("check kids data proc config\n{}", config);
        if (!config.has("solver")) {
            missing_keys.push_back("solver");
        }
        if (missing_keys.empty()) {
            return std::nullopt;
        }
        return fmt::format("invalid or missing keys={}", missing_keys);
    }

    // get data item meta data
    auto get_data_item_meta(const RawObs::DataItem &);

    // get meta data from rawobs
    std::vector<RawTimeStreamMeta> get_rawobs_meta(const RawObs &);

    // populate rtc meta data
    auto populate_rtc_meta(const RawObs &);

    // reduce data item
    auto reduce_data_item(const RawObs::DataItem &,
                          const tula::container_utils::Slice<int> &);
    // reduce rawobs
    auto reduce_rawobs(const RawObs &rawobs,
                       const tula::container_utils::Slice<int> &);
    // load data item
    auto load_data_item(const RawObs::DataItem &,
                        const tula::container_utils::Slice<int> &);
    // load kids fit report
    auto load_fit_report(const RawObs &);

    // load rawobs
    template <typename Derived>
    auto load_rawobs(const RawObs &, const Eigen::Index,
                     Eigen::DenseBase<Derived> &,
                     std::vector<Eigen::Index> &,
                     std::vector<Eigen::Index> &);

    // populate rtc
    template <typename loaded_t, typename RTC>
    auto populate_rtc(loaded_t &, const int, const int,
                      const std::string, const engine::Calib &, RTC &);

    // load rawobs with gaps
    template <typename DerivedA, typename DerivedB, typename DerivedC>
    auto load_rawobs_gaps(const RawObs &, const Eigen::Index,
                          Eigen::DenseBase<DerivedA>&,
                          std::vector<Eigen::Index>&,
                          Eigen::DenseBase<DerivedB>&,
                          std::vector<DerivedC>&,
                          const double);

    // populate rtc with gaps
    template <typename LoadedType, typename DerivedA, typename DerivedB, typename DerivedC, typename DerivedD, typename RTC>
    auto populate_rtc_gaps(LoadedType &, Eigen::DenseBase<DerivedA>&,
                          std::vector<DerivedB>&,
                          std::vector<DerivedC>&,
                          const int, const double,
                          Eigen::DenseBase<DerivedD>&,
                          const int, const int, const std::string, const engine::Calib &, RTC &);

    Solver &solver() { return m_solver; }

    const Solver &solver() const { return m_solver; }

    template <typename OStream>
    friend OStream &operator<<(OStream &os, const KidsDataProc &kidsproc) {
        return os << fmt::format("KidsDataProc(solver={})",
                                 kidsproc.solver().config.pformat());
    }

private:
    static Solver::Config model_config(const RawTimeStream &data) {
        const auto path = data.meta.get_typed<std::string>("model_params_file");
        if (!path.empty()) return {{"fitreportfile", path}};
        return {{"model_params_nc", data.meta.get_typed<std::string>("model_params_nc")},
                {"stubs", data.meta.get_typed<std::string>("model_stubs")}};
    }
    std::string sample_acceptance="physical";
    kids::reduce::SampleAcceptance acceptance=kids::reduce::SampleAcceptance::physical;
    Solver m_solver;
};

auto KidsDataProc::get_data_item_meta(const RawObs::DataItem &data_item) {
    return kids::toltec::get_raw_timestream_meta(data_item.filepath());
}

std::vector<KidsDataProc::RawTimeStreamMeta>
KidsDataProc::get_rawobs_meta(const RawObs &rawobs) {
    std::vector<RawTimeStreamMeta> result;
    for (const auto &data_item : rawobs.kidsdata()) {
        result.push_back(get_data_item_meta(data_item));
    }
    return result;
}

auto KidsDataProc::populate_rtc_meta(const RawObs &rawobs) {
    std::vector<RawTimeStreamMeta> result;
    for (const auto &data_item : rawobs.kidsdata()) {
        result.push_back(get_data_item_meta(data_item));
    }
    return result;
}

auto KidsDataProc::reduce_data_item(const RawObs::DataItem &data_item,
                                    const tula::container_utils::Slice<int> &slice) {
    logger->debug("kids reduce data_item {}", data_item);
    // read data
    auto source = data_item.filepath();
    auto rts = kids::toltec::read_raw_timestream_slice(
        source, {std::get<0>(slice), std::get<1>(slice), std::get<2>(slice)});
    const auto report = data_item.model_params_filepath();
    auto config = report.empty()
        ? Solver::Config{{"model_params_nc", source}, {"stubs", data_item.stubs_yaml()}}
        : Solver::Config{{"fitreportfile", report}};
    auto result = this->solver()(rts, config);
    return result;
}

auto KidsDataProc::reduce_rawobs(const RawObs &rawobs,
                                 const tula::container_utils::Slice<int> &slice) {
    logger->debug("kids reduce rawobs {}", rawobs);
    std::vector<kids::TimeStreamSolverResult> result;
    for (const auto &data_item : rawobs.kidsdata()) {
        result.push_back(reduce_data_item(data_item, slice));
    }
    return result;
}

auto KidsDataProc::load_data_item(const RawObs::DataItem &data_item,
                                  const tula::container_utils::Slice<int> &slice) {
    logger->debug("kids reduce data_item {}", data_item);
    // read data
    auto source = data_item.filepath();
    auto result = kids::toltec::read_raw_timestream_slice(
        source,
        {std::get<0>(slice), std::get<1>(slice), std::get<2>(slice)});
    result.meta.set("citlali_network", std::stoi(data_item.interface().substr(6)));
    result.meta.set("model_params_file", data_item.model_params_filepath());
    result.meta.set("model_params_nc", data_item.filepath());
    result.meta.set("model_stubs", data_item.stubs_yaml());
    return result;
}

auto KidsDataProc::load_fit_report(const RawObs &rawobs) {
    std::vector<Eigen::MatrixXd> tables;
    std::vector<std::string> header;
    for (const auto &item : rawobs.kidsdata()) {
        const auto model = item.get().model_params();
        std::vector<std::string> names{"f_out", "f_in", "flag"};
        for (const auto &parameter : model.model.parameters) names.push_back(parameter.name);
        if (!header.empty() && header != names)
            throw std::runtime_error("KIDs model schemas differ within an observation");
        header = std::move(names);
        Eigen::MatrixXd table(model.channels.size(), header.size());
        table.col(0) = model.f_out_hz.size() ? model.f_out_hz : model.f_in_hz;
        table.col(1) = model.f_in_hz;
        for (std::size_t row = 0; row < model.channels.size(); ++row) {
            if (model.channels[row] != static_cast<kids::reduce::Index>(row))
                throw std::runtime_error("Citlali requires complete models in acquired channel order");
            table(row, 2) = model.fit_flags.empty() ? 0 : model.fit_flags[row];
        }
        table.rightCols(model.parameters.cols()) = model.parameters;
        tables.push_back(std::move(table));
    }
    return std::tuple{std::move(tables), std::move(header)};
}

template <typename Derived>
auto KidsDataProc::load_rawobs(const RawObs &rawobs, const Eigen::Index scan,
                               Eigen::DenseBase<Derived> &scan_indices,
                               std::vector<Eigen::Index> &start_indices,
                               std::vector<Eigen::Index> &end_indices) {

    std::vector<RawTimeStream> result;
    Eigen::Index i = 0;
    for (const auto &data_item : rawobs.kidsdata()) {
        // get slice of data for current scan
        auto slice = tula::container_utils::Slice<int>{scan_indices(2,scan) + start_indices[i],
                                                       scan_indices(3,scan) + 1 + start_indices[i],
                                                       std::nullopt};
        result.push_back(load_data_item(data_item, slice));

        i++;
    }

    return result;
}

template <typename loaded_t, typename RTC>
auto KidsDataProc::populate_rtc(loaded_t &loaded, const int n_pts, const int n_det,
                                const std::string data_type, const engine::Calib &calib, RTC &rtc) {
    Eigen::MatrixXd data = Eigen::MatrixXd::Zero(n_pts, n_det);
    rtc.flags.data.setOnes(n_pts, n_det);
    rtc.kids.allocate(n_pts, n_det);
    rtc.kids.metadata["schema"]="kids.map_readout/1";
    rtc.kids.metadata["sample_acceptance"]=sample_acceptance;
    rtc.kids.metadata["map_exclusion_mask"]=kids::reduce::sample_exclusion_mask(acceptance);
    for (auto &raw : loaded) {
        int nw=raw.meta.template get_typed<int>("citlali_network");
        auto options = model_config(raw);
        options.set("joint_output", engine::readout_network(calib, nw).IsMap());
        auto result = this->solver()(raw, options);
        auto projected=engine::project_kids(result,raw,calib,nw,data_type,acceptance);
        auto [start,end]=calib.nw_limits.at(nw);
        if (projected.data.rows()!=n_pts) throw std::runtime_error("KIDs sample count differs from RTC");
        data.middleCols(start,end-start)=projected.data;
        rtc.flags.data.middleCols(start,end-start)=projected.mask;
        for (const auto &[name,values]:projected.diagnostics.samples)
            rtc.kids.samples.at(name).middleCols(start,end-start)=values;
        rtc.kids.metadata["networks"].push_back(projected.diagnostics.metadata);
        auto input=rtc.kids.metadata["input_slices"][std::to_string(nw)];
        for (const auto *key:{"start","stop","step","size"})
            input[key]=raw.meta.template get_typed<int>(std::string("sample_slice_")+key);

    }
    return data;
}

template <typename DerivedA, typename DerivedB, typename DerivedC>
auto KidsDataProc::load_rawobs_gaps(const RawObs &rawobs, const Eigen::Index scan,
                                    Eigen::DenseBase<DerivedA>& scan_indices,
                                    std::vector<Eigen::Index>& start_indices,
                                    Eigen::DenseBase<DerivedB>& t_common,
                                    std::vector<DerivedC>& times,
                                    const double tol) {

    std::vector<RawTimeStream> result;

    double t0 = t_common(scan_indices(2, scan));
    double t1 = t_common(scan_indices(3, scan));

    int i = 0;
    for (const auto &data_item : rawobs.kidsdata()) {
        Eigen::Index i_start = 0;
        while (i_start < times[i].size()) {
            double t = times[i](i_start);
            if (t >= t0 - tol) {
                if (t > t0 + tol) {
                    i_start--;
                }
                break;
            }
            ++i_start;
        }

        Eigen::Index i_end = i_start;
        while (i_end < times[i].size()) {
            double t = times[i](i_end);
            if (t >= t1 - tol) {
                if (t > t1 + tol) {
                    i_end--;
                }
                break;
            }
            ++i_end;
        }

        // get slice of data for current scan
        auto slice = tula::container_utils::Slice<int>{i_start, i_end + 1,
                                                       std::nullopt};
        result.push_back(load_data_item(data_item, slice));

        ++i;
    }

    return result;
}

template <typename LoadedType, typename DerivedA, typename DerivedB, typename DerivedC, typename DerivedD, typename RTC>
auto KidsDataProc::populate_rtc_gaps(LoadedType &loaded, Eigen::DenseBase<DerivedA>& t_common,
                                     std::vector<DerivedB>& times,
                                     std::vector<DerivedC>& masks,
                                     const int scan, const double tol,
                                     Eigen::DenseBase<DerivedD>& scan_indices,
                                     const int n_pts, const int n_det, const std::string data_type,
                                     const engine::Calib &calib, RTC &rtc) {
    Eigen::MatrixXd data = Eigen::MatrixXd::Zero(n_pts,n_det);
    rtc.flags.data.setOnes(n_pts,n_det);
    rtc.kids.allocate(n_pts,n_det);
    rtc.kids.metadata["schema"]="kids.map_readout/1";
    rtc.kids.metadata["sample_acceptance"]=sample_acceptance;
    rtc.kids.metadata["map_exclusion_mask"]=kids::reduce::sample_exclusion_mask(acceptance);
    rtc.kids.metadata["time_alignment"]="linear data interpolation; endpoint flag union, minimum rank, maximum condition and residual";
    const double t0=t_common(scan_indices(2,scan)), t1=t_common(scan_indices(3,scan));
    Eigen::Index j=0;
    for (auto &raw:loaded) {
        int nw=raw.meta.template get_typed<int>("citlali_network");
        auto options = model_config(raw);
        options.set("joint_output", engine::readout_network(calib, nw).IsMap());
        auto result=this->solver()(raw,options);
        auto projected=engine::project_kids(result,raw,calib,nw,data_type,acceptance);
        const auto [start,end]=calib.nw_limits.at(nw);
        Eigen::Index first=0;
        while (first<times[j].size()) {
            double t=times[j](first);
            if (t>=t0-tol) { if (t>t0+tol) --first; break; } ++first;
        }
        Eigen::Index last=first;
        while (last<times[j].size()) {
            double t=times[j](last);
            if (t>=t1-tol) { if (t>t1+tol) --last; break; } ++last;
        }
        if (first<0 || last>=times[j].size() || last-first+1!=projected.data.rows())
            throw std::runtime_error("KIDs interpolation sample bounds differ from loaded data");
        auto time=times[j].segment(first,last-first+1);
        auto common=t_common.segment(scan_indices(2,scan),n_pts);
        auto mask=masks[j].segment(scan_indices(2,scan),n_pts);
        data.middleCols(start,end-start)=engine_utils::interp_data(common,mask,time,projected.data);
        Eigen::Index hi=0;
        for (Eigen::Index s=0;s<n_pts;++s) {
            while (hi<time.size()-1 && time(hi)<common(s)) ++hi;
            Eigen::Index lo=(time(hi)==common(s) || hi==0)?hi:hi-1;
            for (Eigen::Index c=0;c<end-start;++c) {
                for (auto &[name,values]:rtc.kids.samples) {
                    const auto &v=projected.diagnostics.samples.at(name);
                    values(s,start+c)=name=="kids_sample_flag" ?
                        (static_cast<int>(v(lo,c)) | static_cast<int>(v(hi,c)) | (mask(s)?0:1)) :
                        name=="kids_rank"?std::min(v(lo,c),v(hi,c)):std::max(v(lo,c),v(hi,c));
                }
                rtc.flags.data(s,start+c)=!mask(s) || projected.mask(lo,c) || projected.mask(hi,c);
                if (rtc.flags.data(s,start+c)) data(s,start+c)=0.;
            }
        }
        rtc.kids.metadata["networks"].push_back(projected.diagnostics.metadata);
        auto input=rtc.kids.metadata["input_slices"][std::to_string(nw)];
        for (const auto *key:{"start","stop","step","size"})
            input[key]=raw.meta.template get_typed<int>(std::string("sample_slice_")+key);

        ++j;
    }
    return data;
}
