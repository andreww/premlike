"""
Test cases for tabulation

We use PREM for ease, and check we can make "tabulated"
results (needed to build TauPy models or for input to
mineos).
"""
import numpy as np
import numpy.testing as npt
import pytest

from premlike import PREM, tabulate_model

def test_tabulate_inwards():
    """
    Starting from the surface and going inwards. Needed
    for TauPy.
    """
    # First 7 expected entries for 20 km spacing. Note that
    # some of these sit on discontinuities.
    expect_depth = np.array([ 0.0, 15.0, 15.0, 24.4, 24.4, 44.4, 64.4])
    expect_radius = np.array([6371.0, 6356.0, 6356.0, 6346.6, 6346.6, 6326.6, 6306.6])
    expect_density = np.array([2600.0, 2600.0, 2900.0, 2900.0, 3380.74820907, 3378.57460995, 3376.40101083])
    expect_vp = np.array([5.8, 5.8, 6.8, 6.8, 8.11061727, 8.09825437, 8.08589148])
    expect_vs = np.array([3.2, 3.2, 3.9, 3.9, 4.49100712, 4.48363591, 4.47626469])
    expect_qkappa = np.array([57823.0, 57823.0, 57823.0, 57823.0, 57823.0, 57823.0, 57823.0])
    expect_qshear = np.array([600.0, 600.0, 600.0, 600.0, 600.0, 600.0, 600.0])

    table = tabulate_model(PREM, 20.0, outwards=False)
    npt.assert_allclose(table.depth[0:7], expect_depth)
    npt.assert_allclose(table.radius[0:7], expect_radius)
    npt.assert_allclose(table.density[0:7], expect_density)
    npt.assert_allclose(table.vp[0:7], expect_vp)
    npt.assert_allclose(table.vs[0:7], expect_vs)
    npt.assert_allclose(table.qkappa[0:7], expect_qkappa)
    npt.assert_allclose(table.qshear[0:7], expect_qshear)


def test_tabulate_outwards():
    """
    Ending at the surface and going outwards. Needed
    for Mineos.
    """
    # Last 9 expected entries for 20 km spacing. Note that
    # some of these sit on discontinuities.
    expect_depth = np.array([100.0, 80.0, 60.0, 40.0, 24.4,  24.4, 15.0, 15.0, 0.0])
    expect_radius = np.array([6271.0, 6291.0, 6311.0, 6331.0, 6346.6, 6346.6, 6356.0, 6356.0, 6371.0])
    expect_density = np.array([3372.53200439, 3374.70560352, 3376.87920264, 3379.05280176, 3380.74820907, 2900.0, 2900.0, 2600.0, 2600.0])
    expect_vp = np.array([8.06388553, 8.07624842, 8.08861132, 8.10097421, 8.11061727, 6.8, 6.8, 5.8, 5.8])
    expect_vs = np.array([4.46314393, 4.47051515, 4.47788636, 4.48525757, 4.49100712, 3.9, 3.9, 3.2, 3.2])
    expect_qkappa = np.array([57823.0, 57823.0, 57823.0, 57823.0, 57823.0, 57823.0, 57823.0, 57823.0, 57823.0])
    expect_qshear = np.array([80.0, 600.0, 600.0, 600.0, 600.0, 600.0, 600.0, 600.0, 600.0])

    table = tabulate_model(PREM, 20.0, outwards=True)
    npt.assert_allclose(table.depth[-9:], expect_depth)
    npt.assert_allclose(table.radius[-9:], expect_radius)
    npt.assert_allclose(table.density[-9:], expect_density)
    npt.assert_allclose(table.vp[-9:], expect_vp)
    npt.assert_allclose(table.vs[-9:], expect_vs)
    npt.assert_allclose(table.qkappa[-9:], expect_qkappa)
    npt.assert_allclose(table.qshear[-9:], expect_qshear)

def test_tabulate_default():
    # Check default is outwards
    table = tabulate_model(PREM, 20.0, outwards=True)
    table2 = tabulate_model(PREM, 20.0)
    npt.assert_allclose(table.depth, table2.depth)
    npt.assert_allclose(table.radius, table2.radius)


# The fractional steps divide the outermost or innermost layer exactly
# in real arithmetic but may put an extra sample at or past the endpoint.
@pytest.mark.parametrize("outwards", [True, False])
@pytest.mark.parametrize(
    "step", [20.0, 15.0, 7000.0, 15.0 / 13, 1221.5 / 53, 1221.5 / 151]
)
def test_endpoints(outwards, step):
    """Include both ends once, even if the final step lands on a boundary."""
    table = tabulate_model(PREM, step, outwards=outwards)
    if not outwards:
        table = table[::-1]

    npt.assert_array_equal(table.radius[[0, -1]], [0.0, 6371.0])
    npt.assert_array_equal(table.depth[[0, -1]], [6371.0, 0.0])
    assert np.all(np.diff(table.radius) >= 0)
    assert np.count_nonzero(np.isclose(table.radius, 0.0, rtol=0, atol=1e-9)) == 1
    assert np.count_nonzero(np.isclose(table.radius, 6371.0, rtol=0, atol=1e-9)) == 1
    npt.assert_allclose(table.vp[[0, -1]], [11.2622, 5.8])
    npt.assert_allclose(table.vs[[0, -1]], [3.6678, 3.2])
    npt.assert_allclose(table.density[table.radius == 6356.0], [2900.0, 2600.0])
