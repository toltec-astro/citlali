"""Configured POINT fit support, using the historical measurement as a full-disk control."""
from types import SimpleNamespace
import json

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table

import configured_point_products as products
import point_expected as expected
from inspect_point_source import gaussian
from point_empirical import coordinates
from review_point_support_maps import strip_control_passed
from test_configured_point_products import refresh_bundle
from test_configured_point_table import metadata
from test_configured_point_weighted import weighted_map


@pytest.fixture
def scene():
    header = dict(CRPIX1=21., CRPIX2=21., CDELT1=-2/3600, CDELT2=2/3600)
    fixed = SimpleNamespace(header=header, beam=7.5)
    az, el = coordinates((41, 41), header)
    parameters = [500., 8.5, -15.3, 4.5, 3.2, .3, 12.]
    # Unit correlation at lag zero, 0.2 for two horizontal nearest neighbours.
    frequency = np.fft.fftfreq(100)
    psd = np.broadcast_to(1 + .4 * np.cos(2*np.pi*frequency), (100, 100)).copy()
    return SimpleNamespace(az=az, el=el, fixed=fixed, p=parameters,
                           signal=gaussian(parameters, az, el),
                           disk=np.hypot(az, el) <= 40,
                           scale=1 + .003 * (el+40), psd=psd)


def measure(scene, support, *, bootstrap=False):
    signal = np.where(support, scene.signal, np.nan)
    scale = np.where(support, scene.scale, np.nan)
    if bootstrap:
        return expected.measure_expected(signal, support, scene.fixed, None, None,
                initialize_covariance=lambda params: (scale, scene.psd), masked_support=True)
    return expected.measure_expected(signal, support, scene.fixed, scale, scene.psd,
                                     masked_support=True)


def test_complete_disk_reproduces_historical_guard(scene):
    support = np.ones_like(scene.disk)
    old = expected.measure_expected(scene.signal, support, scene.fixed, scene.scale, scene.psd)
    current = measure(scene, support)
    assert old['accepted'] and current['accepted']
    assert old['method'] != current['method'] == expected.MASKED_METHOD
    for key in ('optimizer_calls', 'accepted_parameters', 'sigma_A', 'SNR_A'):
        assert current[key] == old[key]


@pytest.mark.parametrize('holes', [((6, -16), (4, -18)), ((30, 20), (-30, 20))],
                         ids=['near-source', 'near-edge'])
def test_two_holes_preserve_centroid_and_use_only_supported_noise(scene, holes):
    support = np.ones_like(scene.disk)
    for az, el in holes:
        support &= ~(np.isclose(scene.az, az) & np.isclose(scene.el, el))
    use = support & scene.disk
    guard = measure(scene, support)
    assert guard == measure(scene, support, bootstrap=True)
    assert guard['accepted'] and guard['SNR_A'] > 10
    assert guard['support_check']['supported_pixels'] == 1255
    assert guard['accepted_centroid_tangent_arcsec'] == pytest.approx(scene.p[1:3], abs=1e-6)
    # Use a separate pseudo-inverse and contract the three nonzero spatial
    # lags explicitly. Holes have zero estimator sensitivity.
    jac = expected.jacobian(guard['accepted_parameters'], scene.az[use], scene.el[use])
    scaled = np.zeros(use.shape)
    scaled[use] = np.linalg.pinv(jac)[0] * scene.scale[use]
    variance = np.sum(scaled**2) + .4 * np.sum(scaled[:, 1:] * scaled[:, :-1])
    assert guard['sigma_A']**2 == pytest.approx(variance, rel=1e-11)
    assert guard['SNR_A'] == pytest.approx(scene.p[0] / np.sqrt(variance), rel=1e-9)
    old = expected.measure_expected(np.where(support, scene.signal, np.nan), support,
                                    scene.fixed, scene.scale, scene.psd)
    assert old['status'] == 'unavailable' and old['optimizer_calls'] == 0


def test_eighty_percent_disk_boundary_is_inclusive(scene):
    # The disk on this grid has 145 pixel centers. Keep the inner 116.
    fixed = SimpleNamespace(header={**scene.fixed.header, 'CDELT1': -5.95/3600,
                                    'CDELT2': 5.95/3600}, beam=12.)
    az, el = coordinates(scene.disk.shape, fixed.header)
    radius = np.hypot(az, el)
    disk = radius <= 40
    assert disk.sum() == 145
    order = np.argsort(radius.ravel())
    support = np.zeros_like(disk)
    support.flat[order[:116]] = True
    signal = gaussian([500., 2., -3., 6.2, 5.1, .3, 12.], az, el)
    def fit():
        return expected.measure_expected(np.where(support, signal, np.nan), support, fixed,
                                         scene.scale, scene.psd, masked_support=True)
    at_limit = fit()
    assert at_limit['accepted'] and at_limit['optimizer_calls'] == 1
    support.flat[order[115]] = False
    below = fit()
    assert below['status'] == 'failed' and below['complete'] and below['optimizer_calls'] == 0
    assert below['cause'].startswith('insufficient coverage')


def test_half_of_each_quadrant_is_inclusive(scene):
    # A centroid halfway between adjacent rows/columns gives 8 points per
    # quadrant inside this beam radius, independent of numerical round-off.
    scene.fixed.beam = 6.5
    scene.p[1:3] = [1., -1.]
    scene.signal = gaussian(scene.p, scene.az, scene.el)
    dx, dy = scene.az-1., scene.el+1.
    southwest = (dx < 0) & (dy < 0) & (np.hypot(dx, dy) <= 6.5)
    pixels = np.flatnonzero(southwest)
    assert pixels.size == 8
    support = np.ones_like(scene.disk)
    support.flat[pixels[:4]] = False
    at_limit = measure(scene, support)
    assert at_limit['accepted']
    assert at_limit['support_check']['quadrant_pixels'][0] == 8
    assert at_limit['support_check']['quadrant_supported'][0] == 4
    support.flat[pixels[4]] = False
    below = measure(scene, support)
    assert below['status'] == 'failed' and below['complete'] and below['optimizer_calls'] == 1
    assert below['cause'].startswith('insufficient coverage')
    assert below['support_check']['quadrant_supported'][0] == 3


@pytest.mark.parametrize('gap', ['core', 'one-side', 'scan-strip'])
def test_local_gap_blocks_bright_fit_even_with_high_global_coverage(scene, gap):
    dx, dy = scene.az-scene.p[1], scene.el-scene.p[2]
    r = np.hypot(dx, dy)
    if gap == 'one-side':
        missing = (r <= scene.fixed.beam) & (dx < 0)
    elif gap == 'scan-strip':
        missing = abs(dy) <= .65 * scene.fixed.beam
    else:
        missing = r <= scene.fixed.beam / 2
    support = ~missing
    assert (support & scene.disk).sum() > .8 * scene.disk.sum()
    result = measure(scene, support)
    assert result['complete'] and not result['accepted'] and result['optimizer_calls'] == 1
    assert result['cause'].startswith('insufficient coverage')
    assert result['accepted_parameters'] is None and result['SNR_A'] is None
    if gap == 'scan-strip':
        planted_core = (r <= scene.fixed.beam / 2) & scene.disk & support
        assert strip_control_passed(result, np.count_nonzero(planted_core))


@pytest.fixture
def displaced_strip_guard():
    return dict(status='failed', accepted=False, complete=True, optimizer_calls=1,
                cause='centroid outside expected-source 20 arcsec disk',
                accepted_parameters=None, accepted_centroid_tangent_arcsec=None,
                pointing_correction=None, sigma_A=None, SNR_A=None,
                support_check=dict(disk_pixels=1257, supported_pixels=1117),
                diagnostic=dict(finite=True, converged=True, centroid_radius_arcsec=21.))


def test_displaced_strip_requires_missing_reference_core(displaced_strip_guard):
    assert strip_control_passed(displaced_strip_guard, 0)
    assert not strip_control_passed(displaced_strip_guard, 1)


@pytest.mark.parametrize('radius', [19., 20., np.nan, np.inf])
def test_strip_rejection_requires_verified_out_of_disk_fit(displaced_strip_guard, radius):
    displaced_strip_guard['diagnostic']['centroid_radius_arcsec'] = radius
    assert not strip_control_passed(displaced_strip_guard, 0)


@pytest.mark.parametrize('field,value', [
    ('accepted', True), ('status', 'unavailable'), ('complete', False),
    ('optimizer_calls', 0), ('SNR_A', 15.), ('pointing_correction', [5., 3.]),
    ('accepted_centroid_tangent_arcsec', [5., 3.]),
    ('cause', 'missing or invalid frozen covariance amplitude'),
    ('cause', 'sigma does not strictly exceed 1.5 arcsec or lower width bound is active'),
])
def test_other_fit_outcomes_do_not_pass_strip_control(displaced_strip_guard, field, value):
    displaced_strip_guard[field] = value
    assert not strip_control_passed(displaced_strip_guard, 0)


@pytest.mark.parametrize('field', ['finite', 'converged'])
def test_strip_requires_completed_numerical_solution(displaced_strip_guard, field):
    displaced_strip_guard['diagnostic'][field] = False
    assert not strip_control_passed(displaced_strip_guard, 0)


@pytest.mark.parametrize('bad_plane', ['signal', 'covariance'])
def test_invalid_retained_data_is_unavailable(scene, bad_plane):
    support = np.ones_like(scene.disk)
    if bad_plane == 'signal':
        scene.signal[20, 20] = np.nan
    else:
        scene.scale[20, 20] = np.nan
    result = measure(scene, support)
    assert result['status'] == 'unavailable' and not result['complete']
    assert result['accepted_centroid_tangent_arcsec'] is None


def test_masked_blank_map_cannot_supply_a_pointing(scene):
    scene.signal.fill(12.)
    support = np.ones_like(scene.disk)
    support[19, 20] = False
    result = measure(scene, support)
    assert result['complete'] and not result['accepted']
    assert result['accepted_centroid_tangent_arcsec'] is None


def test_final_saved_fits_with_holes_publish_three_band_table(tmp_path):
    native, dest = tmp_path/'native', tmp_path/'products'
    for band in products.ARRAYS:
        weighted_map(native/band, band)
    # Two adjacent pixels by the synthetic source; preserve their measured
    # normalization/hits and the production NaN convention outside SCI_SUPPORT.
    middle = native/'a1400/map.fits'
    with fits.open(middle, mode='update') as hdus:
        hdus['SCI_SUPPORT'].data[60, 59:61] = 0
        hdus[0].data[60, 59:61] = np.nan
    refresh_bundle(middle)
    products.publish_maps(native, dest, 152389, products.ARRAYS,
                          fit_diagnostics=True, verbose=False, pointing_metadata=metadata())
    guard = json.loads((dest/'point-fit-a1400.json').read_text())['guard']
    receipt = json.loads((dest/'point-table.json').read_text())
    assert guard['method'] == expected.MASKED_METHOD
    assert guard['accepted'] and guard['SNR_A'] > 10
    assert guard['support_check']['supported_pixels'] == 1255
    assert receipt['pointing_eligible'] and receipt['status'] == 'published'
    table = Table.read(dest/receipt['table'], format='ascii.ecsv')
    assert list(table['array']) == [0, 1, 2]
    assert [table['x_t'][1], table['y_t'][1]] == pytest.approx(
        guard['accepted_centroid_tangent_arcsec'])


def test_shared_celestial_science_guard_keeps_its_original_support_rule(tmp_path):
    import configured_point_feedback as feedback
    from test_configured_science import celestial_map

    root = tmp_path/'science'
    celestial_map(root, 'a1400')
    path = root/'map.fits'
    with fits.open(path, mode='update') as hdus:
        hdus['SCI_SUPPORT'].data[60, 60] = 0
        hdus[0].data[60, 60] = np.nan
    refresh_bundle(path)
    context, result = feedback.initialize(path, tmp_path/'initial')
    assert context is None and result['status'] == 'stopped'
    guard = result['guard']
    assert guard['method'] == expected.METHOD
    assert guard['status'] == 'unavailable' and guard['optimizer_calls'] == 0


@pytest.mark.parametrize("xy, accepted", [((16., -22.), True), ((-24., 8.), True),
                                         ((22., 22.), False)])
def test_horizontal_point_search_radius(scene, xy, accepted):
    from configured_point_feedback import _expected_policy
    from configured_map_frames import POINT_FRAME
    parameters = [500., *xy, 3.5, 2.8, .3, 12.]
    signal = gaussian(parameters, scene.az, scene.el)
    guard = expected.measure_expected(signal, np.ones_like(scene.disk), scene.fixed,
                                      scene.scale, scene.psd, **_expected_policy(POINT_FRAME))
    assert guard["search_radius_arcsec"] == 30.
    assert guard["accepted"] is accepted
    if accepted:
        np.testing.assert_allclose(guard["diagnostic"]["initial"][1:3], xy, atol=1e-7)
        np.testing.assert_allclose(guard["accepted_centroid_tangent_arcsec"], xy, atol=1e-5)
    else:
        assert guard["cause"] == "centroid outside expected-source 30 arcsec disk"
