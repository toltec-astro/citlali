"""Generate privately from the immutable exporter. Only native readout is included."""
from pathlib import Path
import shutil
import patch_joint  # adds the reference flag stream and continuation checkpoint

for name in ("fast.h","plan.h"):
    shutil.copyfile(Path(__file__).with_name(name),name)
p=Path("v3_qa_pair_packets.cpp")
s=p.read_text()
def edit(before,after):
    global s
    if s.count(before)!=1:
        raise ValueError(f"Unexpected {before} in pinned source")
    s=s.replace(before,after)

edit('#include "v3_checked_binding.h"','#include "v3_checked_binding.h"\n#include "plan.h"')
edit('    I cursor = first;',r'''    I cursor = first;
    const auto arm=request["arm"].as<std::string>();
    const bool optimized=arm=="guarded" || arm=="full_opt";
    require(optimized || arm=="reference","Unknown arm");
    require(!request["speed_trial"].as<bool>() && first==0 && stop==info.samples &&
            chunk_rows==1024 && fixture_row<0, "Expected full native timeline");
    for (std::size_t j=0;j<windows.size();++j) {
        const auto &w=windows[j];
        require(w.scan==static_cast<int>(j) && w.begin==static_cast<I>(j)*chunk_rows &&
                w.end==std::min(w.begin+chunk_rows,stop),"Native chunk boundaries");
    }
    std::unique_ptr<kr::trial::Plan> plan;
    if (optimized) {
        const auto prefix=request["network"].as<int>()==8 ? 11264u : 4096u;
        plan=std::make_unique<kr::trial::Plan>(solver,groups,prefix);
    }
    auto metrics=table(outdir / "performance.tsv",
        "group seconds limit shortcuts local_bad large_step large_residual mandatory exhaustive first_svd_hits svds trials turns iterations reused_local extended first_guard cause clean");
    metrics << std::setprecision(17);
    auto layout=table(outdir / "layout.tsv","row\tgroup");''')
edit('        auto results = kr::solve_joint_timestream', '''        auto results = optimized
            ? plan->run(raw.i,raw.q,norm,reset,arm=="guarded",metrics)
            : kr::solve_joint_timestream''')
edit('            samples.write(',r'''            layout << cursor << '\t' << id << '\n';
            samples.write(''')
edit('    samples.close();','    metrics.close(); layout.close(); samples.close();')
# Requests must tile one contiguous observation. Keep two files per task
# rather than two per block. The scalar exporter retains its legacy layout.
edit('const auto name = std::to_string(w.scan);','const std::string name = "all";')
p.write_text(s)
