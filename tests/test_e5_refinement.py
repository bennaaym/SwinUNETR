"""CPU-only checks for calibration and paired comparison logic."""
import copy
import tempfile
from pathlib import Path

import numpy as np

from calibrate_e5 import GRID, _case_metrics, choose_threshold, patient_split
from compare_e5_refinement import paired_intervals
from experiments import read_config
from shared_evaluation import region_metrics


def test_low_supcon_config_is_single_parameter_change():
    original=read_config('configs/e5_fold2.yaml')
    low=read_config('configs/e5_low_supcon_fold2.yaml')
    expected=copy.deepcopy(original)
    expected['experiment']['name']='E5-LowSupCon'
    expected['output']['directory']='runs/e5_low_supcon_100ep_fold2'
    expected['supcon']['weight']=0.01
    assert low == expected


def test_patient_split_and_threshold_selection():
    cases=['BraTS-GLI-1-100','BraTS-GLI-1-101','BraTS-GLI-2-100','BraTS-GLI-3-100']
    split=patient_split(cases,seed=12)
    assert set(split['calibration']).isdisjoint(split['heldout'])
    assert not ({x.rsplit('-',1)[0] for x in split['calibration']} & {x.rsplit('-',1)[0] for x in split['heldout']})
    rows=[{'subset':'calibration','et_threshold':.5,'tc_threshold':.5,'et_tc_mean_scan_dice':.4},
          {'subset':'calibration','et_threshold':.4,'tc_threshold':.5,'et_tc_mean_scan_dice':.4},
          {'subset':'heldout','et_threshold':.7,'tc_threshold':.7,'et_tc_mean_scan_dice':.9}]
    assert choose_threshold(rows)['et_threshold'] == .5


def test_cluster_bootstrap_preserves_patient_pairing():
    def row(case,dice):
        metric={'dice':dice,'reference_voxels':10,'predicted_voxels':10,'tp':8,'fp':2,'fn':2,
                'precision':.8,'recall':.8,'volume_ratio':1.,'zero_overlap':False,
                'prediction_on_negative':None}
        return {'case_id':case,**{region:{**metric,'dice':dice} for region in ('ET','TC','WT')}}
    cases=['P1-100','P1-101','P2-100','P2-101']
    rows={'specialist':[row(c,.4) for c in cases],
          'E5':[row(c,.5) for c in cases],
          'E5-LowSupCon':[row(c,.6) for c in cases]}
    result=paired_intervals(rows,replicates=25)
    assert len(result)==8
    assert all(x['patients']==2 for x in result)
    assert all(abs(x['difference_vs_specialist']-(.1 if x['model']=='E5' else .2))<1e-10 for x in result)


def test_probability_histogram_matches_direct_thresholding():
    rng=np.random.default_rng(42)
    probabilities=rng.choice(np.r_[GRID,.123,.999],size=(3,5,6,7)).astype(np.float32)
    target=rng.random((3,5,6,7))>.7
    with tempfile.TemporaryDirectory() as folder:
        np.savez(Path(folder)/'case.npz',probabilities=probabilities,target=target)
        result=_case_metrics(folder,['case'])['case']
    for region,channel in (('ET',2),('TC',0),('WT',1)):
        for threshold,metric in result[region].items():
            assert metric==region_metrics(probabilities[channel]>=threshold,target[channel])
