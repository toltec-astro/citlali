"""Generate a private, two-arm exporter from the pinned array-tracking sources."""
from pathlib import Path
import hashlib

def change(path, expected, edits):
    p=Path(path)
    if hashlib.sha256(p.read_bytes()).hexdigest()!=expected:
        raise ValueError(f"Different source {p}")
    s=p.read_text()
    for old,new in edits:
        if s.count(old)!=1:
            raise ValueError(f"Unexpected anchor {old} in {path}")
        s=s.replace(old,new)
    p.write_text(s)

change("kidscpp/include/kids/reduce/timestream.h","ecd108823dee839aa9b46172f28040311ce43a09051e7c41280b01e60773e149",[
    ("struct JointSolveCheckpoint {\n  Eigen::VectorXd state;",
     """struct JointSolveCheckpoint {
  Eigen::VectorXd state;
  bool pilot=false;
  bool previous_clean=false;
  unsigned long long occurrence=0;""")])
pilot=Path(__file__).with_name("pilot.inc").read_text()
change("kidscpp/include/kids/model/joint.h","b808f6af439b448c3e31651acb7994d0cdb9d7fb9c55e24a6070b458e6c1c5af",[
    ("#include <Eigen/SVD>","#include <Eigen/SVD>\n#include <iostream>"),
    ("  /// Compare full solutions at every sample.",pilot+"\n  /// Compare full solutions at every sample."),
    ("  JointSolveResult solve(Samples i, Samples q, double normalization=1.,\n                         JointSolveCheckpoint *checkpoint=nullptr,\n                         const std::vector<bool> &reset={}) const {\n    const auto n=model_.fr.size();",
     """  JointSolveResult solve_reference(Samples i, Samples q, double normalization,
                         JointSolveCheckpoint *checkpoint,
                         const std::vector<bool> &reset) const {
    const auto n=model_.fr.size();""")])
change("v3_qa_pair_packets.cpp","3859c1009dfb58adc780c35c47ea9770e467f470770aaab5f5c072d9a5a9536a",[
    ("    I cursor = first;", """    I cursor = first;
    const bool pilot = request["speed_trial"].as<bool>();
    std::ofstream samples;
    samples.exceptions(std::ios::failbit | std::ios::badbit);
    samples.open(outdir / "flags.u16",std::ios::binary);"""),
    ("        auto results = kr::solve_joint_timestream", """        for (const auto &id : groups) checkpoints[id].pilot=pilot;
        auto results = kr::solve_joint_timestream"""),
    ("            const auto &input_columns = raw_columns.at(id);",
     """            samples.write(reinterpret_cast<const char *>(g.flags.data()),count*sizeof(std::uint16_t));
            const auto &input_columns = raw_columns.at(id);"""),
    ("    events.close();","    samples.close();\n    events.close();")])
