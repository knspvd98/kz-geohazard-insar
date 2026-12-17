import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sardoba_stage4 import SECTION, Elastic, Seepage


def section():
    return Seepage(6, 0.03, 1, section=SECTION, upstream_limit=160, toe=286)


def test_equilibrium_and_modulus_scaling():
    m = section()
    head = np.full_like(m.z, 12.0)
    u, s, p, e = Elastic(m).solve(head, 12)
    v, t, _, _ = Elastic(m, E=100000).solve(head, 12)
    assert e < 1e-7 and p.max() > 0
    np.testing.assert_allclose(u, 2 * v, atol=1e-10)
    np.testing.assert_allclose(s, t, atol=1e-7)
    assert not u[m.z == -32].any()
    assert u[m.z == 32, 1].mean() < 0


def test_rain_balance():
    m = section()
    old = np.zeros_like(m.z)
    dry, _ = m.step(old, 0, 5)
    wet, (_, storage, supply, drain, err) = m.step(old, 0, 5, recharge=0.002)
    assert abs(storage - supply - drain) <= err + 1e-10
    assert storage > 0 and (wet - dry).max() > 0
