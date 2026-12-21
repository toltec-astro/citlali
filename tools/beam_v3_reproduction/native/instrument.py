"""Owner-run generation of a timed copy of the exact Neptune V3 exporter."""

import argparse
import hashlib
from pathlib import Path


BASE_SHA256 = "f250250696fd359ddfe5489dd9627b627c489d167ced7493951831b98ea743b4"


def insert_before(source, anchor, addition):
    if source.count(anchor) != 1:
        raise ValueError(f"Expected one pinned exporter location for {anchor!r}")
    return source.replace(anchor, addition + anchor)


def instrument(source):
    source = insert_before(source, "#include <cmath>\n", "#include <chrono>\n#include <iomanip>\n")
    source = insert_before(source, '    const auto raw_path=req["raw"].as<std::string>();\n',
                           "    using Clock = std::chrono::steady_clock;\n"
                           "    const auto setup_start = Clock::now();\n")
    source = insert_before(source, '    for (const auto &scan:req["scans"]) {\n', r'''
    const auto setup_end = Clock::now();
    const auto seconds = [](Clock::time_point begin, Clock::time_point end) {
        return std::chrono::duration<double>(end - begin).count();
    };
    std::ofstream setup;
    setup.exceptions(std::ios::failbit | std::ios::badbit);
    setup.open(folder / "setup.tsv.partial");
    setup << "setup_s\n" << std::setprecision(17) << seconds(setup_start, setup_end) << '\n';
    setup.close();
    fs::rename(folder / "setup.tsv.partial", folder / "setup.tsv");
    std::ofstream timing;
    timing.exceptions(std::ios::failbit | std::ios::badbit);
    timing.open(folder / "timing.tsv.partial");
    timing << std::setprecision(17)
           << "scan\tfirst\tlast\trows\tread_s\tindividual_s\tjoint_s\tpack_s\twrite_s\n";
''')
    # Each sample stays in the original full padded scan and takes the same
    # solver path. The phase clocks are taken outside the numerical kernels.
    checkpoints = [
        ("        const auto raw=acq.read(", "read_start"),
        ("        const I n=raw.i.rows();", "read_end"),
        ("        std::vector<kr::JointTimeStreamResult> joint;", "individual_end"),
        ("        std::map<std::string,const kr::JointTimeStreamResult*> by_group;", "joint_end"),
        ('        binary(prefix.string()+".ok.u8",good);', "pack_end"),
    ]
    for anchor, label in checkpoints:
        source = insert_before(source, anchor, f"        const auto {label} = Clock::now();\n")
    anchor = '        binary(prefix.string()+".xs.f64",values);\n    }\n'
    if source.count(anchor) != 1:
        raise ValueError("Missing end of the pinned exporter's scan loop")
    return source.replace(anchor, r'''        binary(prefix.string()+".xs.f64",values);
        const auto write_end = Clock::now();
        timing << scan["scan"].as<int>() << '\t' << lo << '\t' << hi << '\t' << n
               << '\t' << seconds(read_start, read_end)
               << '\t' << seconds(read_end, individual_end)
               << '\t' << seconds(individual_end, joint_end)
               << '\t' << seconds(joint_end, pack_end)
               << '\t' << seconds(pack_end, write_end) << '\n';
    }
    timing.close();
    fs::rename(folder / "timing.tsv.partial", folder / "timing.tsv");
''')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=Path("v3_qa_pair_packets.cpp"))
    parser.add_argument("destination", nargs="?", type=Path)
    args = parser.parse_args()
    original = args.source.read_bytes()
    if hashlib.sha256(original).hexdigest() != BASE_SHA256:
        raise ValueError("Expected the unmodified exporter submitted for V3 job 2228086")
    destination = args.destination or args.source
    timed = instrument(original.decode("utf-8"))
    staging = destination.with_name(destination.name + ".timed-partial")
    with staging.open("x", encoding="utf-8") as stream:
        stream.write(timed)
    staging.replace(destination)


if __name__ == "__main__":
    main()
