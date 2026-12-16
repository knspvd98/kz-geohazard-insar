import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sardoba_scan import BANK, BREACH_LONLAT, PROJECT, contrasts, scan


def test_support_requires_all_six_strips():
    along = np.arange(-145, 151, 10)
    values = np.where(along < 0, -8., -3.)[None, :]
    valid, delta = contrasts(values, along, np.array([0, 100]))
    assert valid.tolist() == [True, False]
    np.testing.assert_allclose(delta, [[5.]])
    use = (along < 50) | (along >= 100)
    valid, _ = contrasts(values[:, use], along[use], np.array([0]))
    assert not valid.any()


def test_scan_real_bank_synthetic_displacements(tmp_path):
    bank = pd.read_csv(BANK)
    x0, y0 = PROJECT(*BREACH_LONLAT)
    x = x0 + np.arange(-350, 350, 16)
    y = y0 + np.arange(800, -800, -12)
    dates = pd.date_range('2015-06-01', '2020-07-01', freq='60D')
    years = ((dates-dates[0]).days.to_numpy()/365.25)
    up = years[:, None, None]*np.where(y[:, None] < y0, -12., -2.) + np.zeros(len(x))
    up[dates >= '2020-05-01'] = 1e6
    ds = xr.Dataset(dict(disp_up_mm=(('date','y','x'), up),
                         trend_resolved=('date', np.arange(len(dates)) % 3 != 0),
                         coh_asc=(('y','x'), np.ones_like(up[0])),
                         coh_desc=(('y','x'), np.full_like(up[0], .45))),
                    coords=dict(date=dates, x=x, y=y),
                    attrs=dict(site="sardoba_breach_2020", epsg=32642, inversion="finite-connected-v1"))
    ranks, profiles = scan(ds, bank)
    assert len(ranks) == 60
    assert (ranks[ranks.coherence == .5].status == 'insufficient_support').all()
    main = ranks[(ranks.coherence == .4) & (ranks.cutoff == '2020-04-30')]
    assert (main.status == 'ok').all()
    assert main.trend_mmyr.between(8, 10.01).all()
    assert main.rank_trend.max() <= 2
    assert main.last_date.max() < '2020-05-01'
    assert main.n_dates.nunique() == 2
    assert profiles.loc[~profiles.supported, "change_mm"].isna().all()
