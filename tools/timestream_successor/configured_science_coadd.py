"""MAP's equal-observation M0 product on a common FK5/J2000 TAN grid."""

from dataclasses import dataclass
import hashlib
import io
import math

import numpy as np
from astropy.io import fits

from configured_map_frames import grid_keys, validate_frame
from configured_point_config import BRACKET_OBSERVATIONS
from configured_point_products import EMPIRICAL_FAMILY, EMPIRICAL_INTERPRETATION
from inspect_forward_map import digest, require

COEFFICIENT = "SCI-MAP:uniform_observation_coadd_coefficient@1"


@dataclass
class ArraySum:
    total: np.ndarray
    count: np.ndarray
    header: fits.Header
    parents: list


class ObservationMean:
    """Accumulate authenticated individual signal only on its published scientific support."""

    def __init__(self, request):
        self.request = request
        self.sums = {}
        self.observations = []
        self.wcs = None
        grid = request.effective_config["successor"]["map"]["target_grid"]
        self.shape = (grid["rows"], grid["columns"])
        self.center = tuple(math.degrees(grid[k]) for k in ("center_ra_rad", "center_dec_rad"))

    def add(self, observation, raw, run):
        index = len(self.observations)
        require(
            index < len(BRACKET_OBSERVATIONS)
            and observation == BRACKET_OBSERVATIONS[index]
            and run["status"] == "completed"
            and run["inputs"]["observation"] == observation
            and run["inputs"]["pointing_metadata"]["meta"]["source"] == "NGC4449"
            and run["final_cycle"] == 0
            and run["feedback"]["applied_feedback_applications"] == 0,
            "unexpected SCIENCE coadd member or iteration",
        )
        products = run["products"]
        arrays = self.request.arrays
        require(
            len(products) == len(arrays) and {p["array"] for p in products} == set(arrays),
            "SCIENCE coadd requires each array exactly once per observation",
        )
        updated = {}
        wcs = self.wcs if self.wcs is not None else products[0]["WCS"]
        for product in products:
            updated[product["array"]] = self._add_array(raw, observation, product, wcs)
        # A late incompatible array or numerical overflow rejects this whole member.
        self.sums = updated
        self.wcs = wcs
        self.observations.append(observation)

    def _add_array(self, raw, observation, product, common_wcs):
        array = product["array"]
        filename = f"toltec_science_{observation:06d}_{array}_successor.fits"
        require(
            product["map"] == filename
            and product["observation"] == observation
            and product["coadd"] is False
            and product["native_cycle_index"] == 0
            and product["coefficient_family"] == EMPIRICAL_FAMILY
            and product["coefficient_interpretation"] == EMPIRICAL_INTERPRETATION
            and product["signal_units"] == "mJy/nominal beam",
            "incompatible individual M0 signal",
        )
        data = (raw / filename).read_bytes()
        require(hashlib.sha256(data).hexdigest() == product["sha256"], "coadd parent FITS changed")
        # The individual publisher checked every HDU. Consume the very same authenticated bytes.
        with fits.open(io.BytesIO(data), memmap=False) as hdus:
            head = hdus[0].header
            validate_frame(head, celestial=True)
            wcs = product["WCS"]
            require(
                head["ARRAY"] == array
                and head["BUNIT"] == "mJy/beam"
                and hdus[0].data.shape == self.shape
                and wcs == common_wcs
                and all(head[k] == wcs[k] for k in grid_keys(head) if k != "NOMBFWHM")
                and head["NOMBFWHM"] == product["nominal_beam_fwhm_arcsec"],
                "coadd WCS, shape, unit, array or nominal beam differs",
            )
            # FITS serialization can round the last digit of a converted degree value.
            for axis, size, center, sign in zip((1, 2), self.shape[::-1], self.center, (-1, 1)):
                require(
                    head[f"CRPIX{axis}"] == (size + 1) // 2
                    and math.isclose(head[f"CRVAL{axis}"], center, abs_tol=1e-12, rel_tol=0)
                    and math.isclose(
                        head[f"CDELT{axis}"],
                        sign * self.request.pixel_size_arcsec / 3600,
                        rel_tol=1e-14,
                    ),
                    "member FITS does not realize the requested coadd grid",
                )
            previous = self.sums.get(array)
            if previous is None:
                state = ArraySum(
                    np.zeros(self.shape, dtype=np.float64),
                    np.zeros(self.shape, dtype=np.int64),
                    fits.Header([head.cards[k] for k in (*wcs, "ARRAY", "NOMBFWHM")]),
                    [],
                )
            else:
                state = ArraySum(
                    previous.total.copy(),
                    previous.count.copy(),
                    previous.header,
                    previous.parents.copy(),
                )
            require(state.header["NOMBFWHM"] == head["NOMBFWHM"], "member nominal beams differ")
            valid = hdus["SCI_SUPPORT"].data.astype(bool)
            with np.errstate(over="raise", invalid="raise"):
                np.add(state.total, hdus[0].data, out=state.total, where=valid)
            state.count += valid
        state.parents.append(
            dict(
                observation=observation,
                filename=filename,
                sha256=product["sha256"],
                native_product_identity=product["native_product_identity"],
            )
        )
        return state

    def publish(self, directory):
        require(tuple(self.observations) == BRACKET_OBSERVATIONS, "incomplete coadd membership")
        products = []
        for array, state in self.sums.items():
            valid = state.count > 0
            require((state.count == 2).any(), f"no common observed pixels for {array}")
            # With two observations and the admitted cut of 0.15 all positive counts qualify.
            signal = np.full(self.shape, np.nan)
            np.divide(state.total, state.count, where=valid, out=signal)
            header = state.header.copy()
            header.update(
                OBJECT="NGC4449",
                COADD=True,
                ENGONLY=True,
                NCOMBINE=len(self.observations),
                OBSNUM0=self.observations[0],
                OBSNUM1=self.observations[1],
                MAPPASS="M0",
                PTCRANK=self.request.ranks[array],
                COADDMTH="UNIFORM",
                COVCUT=self.request.coverage_cut,
                SHIFTX=0.0,
                SHIFTY=0.0,
                PARSHA0=state.parents[0]["sha256"],
                PARSHA1=state.parents[1]["sha256"],
            )
            name = f"toltec_science_152390_152392_{array}_m0_coadd.fits"
            path = directory / name
            with fits.HDUList(
                [
                    fits.PrimaryHDU(signal, header=header.copy()),
                    fits.ImageHDU(state.count, header=header.copy(), name="OBS_COUNT"),
                    fits.ImageHDU(valid.astype(np.uint8), header=header.copy(), name="SCI_SUPPORT"),
                ]
            ) as hdus:
                for hdu, unit in zip(hdus, ("mJy/beam", "count", "1"), strict=True):
                    hdu.header["BUNIT"] = unit
                hdus.writeto(path, checksum=True)
            products.append(
                dict(
                    array=array,
                    filename=name,
                    sha256=digest(path),
                    shape=list(self.shape),
                    WCS=self.wcs,
                    parents=state.parents,
                    nominal_beam_fwhm_arcsec=header["NOMBFWHM"],
                    rank=self.request.ranks[array],
                    signal_units="mJy/nominal beam",
                    coefficient=COEFFICIENT,
                    coverage_cut=self.request.coverage_cut,
                )
            )
        return products
