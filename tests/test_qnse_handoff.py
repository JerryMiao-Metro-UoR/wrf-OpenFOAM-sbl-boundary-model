import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'modules'))
import qnse_pipeline as q
f = q.frozen_tools


class TestQNSEHandoff(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.path = self.root / 'frozen_parameters.json'
        self.coeff = replace(q.base.ORIGINAL_COEFFICIENTS, c1_shear=1.37,
                             c2_buoyancy=.31, c3_tke_transport=.47,
                             c4_destruction=1.86, c_epsilon_transport=.23)
        self.data = dict(
            primary_final_candidate=asdict(self.coeff), score_target='QNSE',
            score_version=q.SCORE_VERSION, forcing_identity=q.FORCING_IDENTITY,
            run_id='synthetic_new_run', source_hashes=q.file_hashes(), quick_run=False,
            reference_layer_metric='highest-active-TKE-level',
            category_balanced_revision=dict(score_version=q.SCORE_VERSION,
                policy='reference-qc', reference_k_floor_fraction_threshold=.5,
                reference_pblh_dz_threshold=2., output_group_fraction=.85,
                process_group_fraction=.15))
        self.write()

    def write(self):
        self.path.write_text(json.dumps(self.data))

    def tearDown(self):
        self.temp.cleanup()

    def settings(self):
        return dict(frozen_parameters_file=str(self.path), run_id='synthetic_new_run')

    def test_new_vector_loaded_without_old_optimum_constraint(self):
        _, actual, _ = q.load_frozen(self.settings(), self.root)
        for key in q.legacy.PARAM_FIELDS:
            self.assertEqual(getattr(actual,key), getattr(self.coeff,key))

    def test_proxy_export_rejected_and_no_coefficient_fallback(self):
        q.load_frozen(self.settings(), self.root)
        self.data.pop('forcing_identity')
        self.write()
        with self.assertRaises(ValueError):
            f.load_and_validate_calibration_metadata(str(self.path))
        with self.assertRaises(RuntimeError):
            f.coefficient_object()

    def test_wrong_run_id_rejected(self):
        settings = dict(self.settings(), run_id='another_run')
        with self.assertRaisesRegex(ValueError,'run_id'):
            q.load_frozen(settings, self.root)

    def test_source_change_rejected(self):
        self.data['source_hashes']['wrf_pressure_gradient.py'] = 'changed'
        self.write()
        with self.assertRaisesRegex(ValueError,'sources differ'):
            q.load_frozen(self.settings(),self.root)

    def test_score_protocol_not_silently_changed(self):
        cfg=q.make_config({},self.root)
        self.assertEqual(cfg.c3_bounds,(.2,1.55))
        self.assertEqual(cfg.ceps_bounds,(.1,1.05))
        with self.assertRaises(ValueError):
            q.make_config({'score_tail_minutes':0},self.root)

    def test_shared_preparation_must_have_every_slice(self):
        cfg=replace(q.legacy.WF,first_hour_utc=17,final_hour_utc=18)
        with patch.object(q,'_PREPARE_ALL_CASES',return_value={(17,1):object()}):
            with self.assertRaisesRegex(RuntimeError,'failed preparation'):
                q.prepare_all_slices(cfg)

    def test_hx_keeps_all_five_even_when_reference_and_meteorology_exclude(self):
        cfg=replace(q.legacy.WF,first_hour_utc=17,final_hour_utc=18)
        basecfg=q.base.PhysicalNumericalConfig()
        prepared={}
        for sid in range(1,6):
            prepared[17,sid]=SimpleNamespace(segment_id=sid,lon_min=sid,lon_max=sid+.9,config=basecfg,rc=q.real.REAL_CASE,
                real_input=SimpleNamespace(actual_lat_mean_deg=20.,actual_lon_min_deg=sid,
                                           actual_lon_max_deg=sid+.9), stable_gate=(sid<4))
        output={'z_primary':np.array([.1,9.375,15.625]),'z_secondary':np.array([6.25,12.5,18.75])}
        comparison=SimpleNamespace(wrf=SimpleNamespace(epsilon_source='proxy',km_source='missing'))
        args=argparse.Namespace(date='2024-01-01',first_hour=17,final_hour=18,hx_hours='all',skip_hx=False)
        with patch.object(q.balanced,'calibration_weight',return_value=(0.,{})), \
             patch.object(q.real,'run_kepsilon_real',return_value=output), \
             patch.object(q.real,'run_qnse_real',return_value=output), \
             patch.object(f,'validate_hx_outputs'),patch.object(f,'build_final_comparison',return_value=comparison), \
             patch.object(f,'plot_hx_comparison') as plotting, patch.object(f,'save_hx_data'), \
             patch.object(f,'case_audit',return_value={}),patch.object(f,'validate_hx_aggregation'), \
             patch.object(f,'aggregate_final_comparisons',return_value=comparison):
            manifest=f.generate_hx_outputs(args,prepared,cfg,self.coeff,self.root)
        slices=[row for row in manifest['artifacts'] if row['scope']=='segment']
        self.assertEqual([row['segment_ids'][0] for row in slices],[1,2,3,4,5])
        self.assertEqual(plotting.call_count,6) # five slices and complete spatial mean

    def test_hx_profiles_use_exact_endpoint(self):
        output={key:np.array([[1.,2.],[20.,30.]])
                for key in ('U','theta','wtheta','momentum_flux','k','epsilon','Km')}
        output.update(time_h=np.array([17.,18.]),ustar=np.array([.1,.2]),
                      z_primary=np.array([.1,9.375]),z_secondary=np.array([6.25,12.5]))
        with patch.object(f,'extract_wrf_final_reference',return_value=object()):
            comparison=f.build_final_comparison({'somrath':output},q.real.REAL_CASE)
        np.testing.assert_array_equal(comparison.model_profiles['somrath']['U'],[20.,30.])


if __name__=='__main__':
    unittest.main()
