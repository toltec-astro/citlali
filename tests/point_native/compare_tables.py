"""Independent readback of the locally generated three-band ECSV and decision."""
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
from astropy.table import Table
from compare_saved import digest, read, require, LIMITS


def main(binary, survey, output):
    reviews = sorted(p.parent for p in survey.glob("attempts/*/*/review/point-product-a1100.json"))
    require(len(reviews) == 66, "expected 66 survey tables")
    subprocess.run([binary.resolve(), output, *reviews], check=True)
    worst_position = worst_amplitude = 0.
    for review in reviews:
        old = read(review / "point-table.json")
        folder = output / str(old["observation"])
        new = read(folder / "point-table.json")
        for decision, directory in [(old, review), (new, folder)]:
            require(decision.pop("sha256") == digest(directory / decision["table"]), directory)
        require(old == new, (folder, "decision fields differ"))
        a = Table.read(review / old["table"], format="ascii.ecsv")
        b = Table.read(folder / new["table"], format="ascii.ecsv")
        require(a.colnames == b.colnames and a.meta == b.meta, (folder, "metadata"))
        for name in a.colnames:
            require(a[name].unit == b[name].unit and a[name].dtype == b[name].dtype, name)
        require(len(b) == 3 and np.array_equal(a["array"], b["array"]), folder)
        for name in ("amp_err", "x_t_err", "y_t_err"):
            require(np.isnan(a[name]).all() and np.isnan(b[name]).all(), name)
        for r, s in zip(a, b, strict=True):
            d = math.hypot(r["x_t"]-s["x_t"], r["y_t"]-s["y_t"])
            e = abs(s["amp"]/r["amp"]-1)
            require(d <= LIMITS["position_arcsec"] and e <= LIMITS["relative_amplitude"], folder)
            worst_position, worst_amplitude = max(d, worst_position), max(e, worst_amplitude)
    print(len(reviews), "tables matched", worst_position, worst_amplitude)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
