import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from sardoba_stage3 import components, fixed_comparison, overlap_links, temporal_paths


def test_cycles_and_unsupported_gap():
    dates = np.datetime64('2020-01-01')+np.array([0,12,24,36,72])*np.timedelta64(1,'D')
    phase = np.array([0.,2.,4.,6.,8.])[:,None]
    # Alternate edge wraps across the half-cycle, exposing the ambiguous integer.
    series,flag = temporal_paths(np.angle(np.exp(1j*phase)),dates)
    assert series[1,0]==2.
    assert flag[2,0]==2
    assert np.isnan(series[-1,0])
    series,flag = temporal_paths(np.angle(np.exp(1j*phase*.5)),dates)
    np.testing.assert_allclose(series[:4,0],[0,1,2,3])
    assert flag[2,0]==0


def test_burst_tie_is_one_to_one():
    a,b = overlap_links(np.array([[0,0],[.25,0],[1,0]]),np.array([[0,0],[1,0]]),.5)
    np.testing.assert_array_equal(a,[0,2])
    np.testing.assert_array_equal(b,[0,1])


def test_vertical_sign_dates_and_fixed_output(tmp_path):
    dates = pd.date_range('2020-04-05',periods=4,freq='12D')
    frames = []
    for orbit,east,track_dates in [('ASC',-.55,dates),('DESC',.55,dates[:3])]:
        for section,multiplier in [('south',2),('north',1),('center',1),('left',1),('right',1)]:
            for band in ['primary','near','far']:
                frames.append(pd.DataFrame(dict(orbit=orbit,date=track_dates,geometry='waterline',
                    target='G2',section=section,band=band,offset_m=0,quality='all_connected',
                    los_mm=-np.arange(len(track_dates))*multiplier*.8,vertical=.8,east=east,
                    chain_m=5110.,inland_m=0,n=10)))
    fixed = pd.concat(frames,ignore_index=True)
    fixed['previous_date'] = fixed['date'] - pd.Timedelta(days=12)
    combo=components(fixed[(fixed.orbit=='ASC')&(fixed.section=='south')&(fixed.band=='primary')],
                     fixed[(fixed.orbit=='DESC')&(fixed.section=='south')&(fixed.band=='primary')])
    np.testing.assert_allclose(combo.settlement_mm,[0,2,4])
    assert combo.date.max()==dates[2]
    fixed_comparison(fixed,tmp_path,'2020-04-30')
    result=pd.read_csv(tmp_path/'fixed_contrasts_2020-04-30.csv')
    np.testing.assert_allclose(result.south_minus_north_mm,[0,1,2])


def test_installed_engine_complex_fit_and_wavelength():
    import pytest
    xr = pytest.importorskip('xarray')
    pytest.importorskip('rioxarray')
    pytest.importorskip('insardev')
    from sardoba_stage3 import fit_tile

    n = 35
    dates = np.datetime64('2018-01-01') + np.arange(n)*np.timedelta64(12,'D')
    wavelength, expected = .0555, -24.
    phase = np.arange(n)*12/365.25*expected/1000*(-4*np.pi/wavelength)
    vv = np.broadcast_to(np.exp(-1j*phase)[:,None,None],(n,4,4)).astype('complex64')
    vv[9,1,1] = np.nan + 1j*np.nan
    ds = xr.Dataset({'VV':(('date','y','x'),vv),'BPR':('date',np.linspace(-50,50,n)),
                     'stage3_incidence':(('y','x'),np.full((4,4),.65)),
                     'stage3_look':(('y','x'),np.full((4,4),90.))},
                    coords={'date':dates,'x':450000+np.arange(4)*4,'y':4460000+np.arange(4)*12})
    ds = ds.rio.write_crs(32642)
    scalars = dict(near_range=800000.,rng_samp_rate=64e6,earth_radius=6371000.,
                   SC_height_start=693000.,SC_height_end=693000.,num_lines=1500,
                   num_rng_bins=21000,radar_wavelength=wavelength,ref_height=0.,
                   geometry='POLYGON ((68 40, 68.5 40, 68.5 40.2, 68 40.2, 68 40))')
    for k,v in scalars.items():
        ds[k] = ('date',np.repeat(v,n))
    qc = {}
    result = fit_tile(ds,'synthetic',np.ones((4,4),bool),qc)
    assert qc['stable_with_all_finite_dates'] == 15
    assert qc['accepted'] == 16
    assert np.isnan(result['phase'][9,5])
    np.testing.assert_allclose(result['speed'],expected,atol=.2)
    recovered,_ = temporal_paths(result['phase'],dates)
    np.testing.assert_allclose(recovered[:,0]*result['scale'],phase*(-wavelength*1000/(4*np.pi)),atol=.1)


def test_native_zarr_loader_owns_client(tmp_path):
    import pytest
    xr = pytest.importorskip('xarray')
    pytest.importorskip('insardev')
    pytest.importorskip('distributed')
    pytest.importorskip('rioxarray')
    from sardoba_stage3 import load_stacks

    coords = {'x': 450000 + np.arange(4)*4, 'y': 4460000 + np.arange(4)*12}
    points = np.arange(16, dtype='float32').reshape(4, 4)
    transform = xr.Dataset({'ele': (('y', 'x'), points)}, coords=coords)
    transform.attrs['spatial_ref'] = 'EPSG:32642'
    scene = xr.Dataset({'re': (('y', 'x'), points), 'im': (('y', 'x'), points+1)}, coords=coords)
    scene.attrs.update(startTime='2020-04-17T00:00:00', polarization='VV',
                       burst='fixture_VV', BPR=0, spatial_ref='EPSG:32642')
    store = tmp_path/'fixture.zarr'
    tree = xr.DataTree.from_dict({'/fixture/transform': transform, '/fixture/frame': scene})
    tree.to_zarr(store, zarr_format=3, consolidated=True)

    stack = load_stacks({'ASC': store})['ASC']
    # Reading after the context exits checks that its lazy graph survived.
    np.testing.assert_allclose(stack['fixture'].VV.values[0], points + 1j*(points+1))


def test_selection_diagnostics_distinguish_missing_and_unstable_samples():
    import pytest
    xr = pytest.importorskip('xarray')
    pytest.importorskip('insardev')
    from sardoba_stage3 import fit_tile

    vv = np.zeros((20,1,2),dtype='complex64')
    vv[:,0,1] = np.tile([1.,10.],10)
    ds = xr.Dataset({'VV':(('date','y','x'),vv)})
    qc = {}
    assert fit_tile(ds,'empty',np.ones((1,2),bool),qc) is None
    assert qc['in_corridor']==2
    assert qc['with_signal']==1
    assert qc['sufficient_dates']==1
    assert qc['stable_amplitude']==0
    assert qc['accepted']==0


def test_empty_bursts_preserve_no_support_results(tmp_path):
    from sardoba_stage3 import (
        BANK_FRAME, TARGETS, aggregate, comparison, empty_burst, fixed_points,
    )

    dates = pd.date_range('2020-04-05', periods=3, freq='12D').to_numpy()
    empty = empty_burst(dates)
    profiles = [fixed_points(empty,dates,BANK_FRAME,TARGETS,'waterline').assign(orbit=o)
                for o in ('ASC','DESC')]
    fixed_comparison(pd.concat(profiles,ignore_index=True),tmp_path,'2020-04-30')
    assert pd.read_csv(tmp_path/'G2_last_native_2020-04-30.csv').contrast_mm.isna().all()
    cells = aggregate(empty['xy'],dates,empty['los'],empty['incidence'],empty['look'],4)
    reference = pd.DataFrame(dict(date=dates, chain_m=25.,inland_m=45.,offset_m=0.,
                                  los_mm=0., n=10,vertical=.8,east=.5,orbit='ASC'))
    assert comparison(cells.assign(orbit='ASC'),reference,tmp_path,'2020-04-30') is None
