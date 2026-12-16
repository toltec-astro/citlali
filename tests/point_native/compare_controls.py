"""Compare decisions on generated maps using the frozen POINT reference."""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits


def run(binary, reference, scratch):
    sys.path.insert(0, str(reference / "tools/timestream_successor"))
    from point_reference import measure_forward

    cases = {
        "ordinary": ("accepted", ""),
        "two_edge_pixels": ("accepted", ""),
        "empty": ("failed/insufficient_fit_support", "insufficient coverage in the 40"),
        "no_core": ("failed/missing_core", "within half a nominal"),
        "one_sided": ("failed/missing_quadrant", "in a quadrant"),
        "too_narrow": ("failed/width_floor", "sigma does not strictly"),
        "weak": ("failed/low_snr", "S/N does not strictly"),
        "outside": ("failed/outside_search", "centroid outside"),
        "invalid": ("unavailable/invalid_supported_pixel", "nonfinite signal"),
        "no_background": ("unavailable/unavailable_covariance", "covariance unavailable"),
        "truncated": ("unavailable/truncated_stamp", "truncated"),
    }
    yy, xx = np.indices((111, 111))
    x, y = -2.*(xx-55), 2.*(yy-55)
    for name, (expected, fragment) in cases.items():
        dx, dy = (x-23, y-23) if name == "outside" else (x-8, y+16)
        sy = 1 if name == "too_narrow" else 4
        signal = 3+100*np.exp(-.5*((dx/3)**2+(dy/sy)**2))+.01*np.sin(37*xx+14*yy)
        normalization = np.ones_like(x)
        support = np.ones_like(x, dtype="uint8")
        if name == "empty":
            support[:] = 0
        elif name == "two_edge_pixels":
            support[55, [35, 75]] = 0
            signal[55, 35] = np.nan
        elif name == "no_core":
            support[np.hypot(dx, dy) < 5] = 0
        elif name == "one_sided":
            support[(dx > 0) & (dy > 0) & (np.hypot(dx, dy) <= 9)] = 0
        elif name == "weak":
            signal += (np.hypot(x, y) > 45) * 200*np.cos(1.1*xx+.3*yy)
        elif name == "invalid":
            signal[55, 35] = np.nan
        elif name == "no_background":
            normalization[:] = 0
        image = fits.PrimaryHDU(signal)
        image.header.update(ASTFRAME="delta-source-AltAz", CTYPE1="AZOFFSET", CTYPE2="ELOFFSET",
                            CUNIT1="arcsec", CUNIT2="arcsec", BUNIT="mJy/beam", ARRAY="a1400",
                            CRVAL1=0., CRVAL2=0., CDELT1=-2., CDELT2=2., NOMBFWHM=8.,
                            CRPIX1=2. if name == "truncated" else 56., CRPIX2=56.)
        path = scratch / (name + ".fits")
        fits.HDUList([image, fits.ImageHDU(normalization, name="NORMALIZATION"),
                      fits.ImageHDU(support, name="SCI_SUPPORT")]).writeto(path, checksum=True)
        guard = measure_forward(path)
        row = subprocess.check_output([binary, path], text=True).split()
        print(name, row[1], guard["status"], guard["cause"])
        if (row[1] != expected or guard["status"] != expected.split("/")[0]
                or fragment not in (guard["cause"] or "")
                or len(row) != (33 if guard["accepted"] else 30)):
            raise ValueError(name)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(temp))
