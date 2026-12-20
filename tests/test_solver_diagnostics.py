from pathlib import Path
import sys, json, tempfile, unittest, ast
from dataclasses import replace, asdict
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'modules'))
import momentum_core as core
import momentum_stage as stage
BASE, REAL=core.load_models(ROOT/'modules')
def artificial_real_input(config):
    grid = BASE.build_grid(config)
    u, v, theta, k, epsilon, surface_theta = BASE.initial_conditions(config, grid)
    u[1:] = 4 + 0.012 * grid.z_primary[1:]
    v[1:] = 1 - 0.003 * grid.z_primary[1:]
    dates = np.array(["2024-01-02T21:00:00", "2024-01-02T21:00:21"],
                     dtype="datetime64[s]")
    pair = lambda x: np.array([x, x], dtype=float)
    return REAL.RealCaseInput(
        forcing_time_s=np.array([0., config.total_time_s]), forcing_time_utc=dates,
        surface_theta_k=np.array([surface_theta, surface_theta - .03]),
        z0_m=np.array([.1, .12]), z0_moda_reference_m=.1,
        ug_proxy_m_s=np.array([7., 7.2]), vg_proxy_m_s=np.array([.4, .2]),
        wrf_u10_m_s=pair(4.), wrf_v10_m_s=pair(1.), wrf_hfx_w_m2=pair(-10.),
        wrf_pblh_m=pair(80.), wrf_tsk_k=pair(surface_theta),
        wrf_t2_k=pair(surface_theta + .3), wrf_theta2_k=pair(surface_theta + .3),
        initial_u=u, initial_v=v, initial_theta=theta, initial_k=k,
        initial_epsilon=epsilon, initial_theta_surface=surface_theta,
        actual_lat_mean_deg=20., actual_lat_min_deg=19.9, actual_lat_max_deg=20.1,
        actual_lon_min_deg=47.2, actual_lon_max_deg=47.4, selected_cell_count=5,
        initial_native_height_m=grid.z_primary.copy(),
        initial_native_u_m_s=u.copy(), initial_native_v_m_s=v.copy(),
        initial_native_theta_k=theta.copy(), initial_native_tke_m2_s2=k.copy(),
        initial_native_el_m=np.full(grid.m, 10.), metadata={"synthetic_test": True},
    )

class Test(unittest.TestCase):
 def test_means_and_bitwise(self):
  cfg=replace(BASE.CONFIG,total_time_s=21.,dt_s=.2,save_interval_s=.2,profile_times_h=(),f_cor=5e-5)
  inp=artificial_real_input(cfg)
  rc=replace(REAL.REAL_CASE,time_varying_large_scale_wind=True,time_varying_surface_theta=True,time_varying_roughness=True)
  coeff=replace(BASE.ORIGINAL_COEFFICIENTS,c1_shear=1.45,c2_buoyancy=.3)
  plain=REAL.run_kepsilon_real(cfg,coeff,inp,rc)
  before=BASE.compute_fluxes
  out,rec,profile=stage._observed_replay(core,BASE,REAL,cfg,coeff,inp,rc)
  self.assertIs(before,BASE.compute_fluxes)
  arrays=0
  for key,value in out.items():
   if isinstance(value,np.ndarray):
    self.assertEqual(value.tobytes(),plain[key].tobytes(),key);arrays+=1
  for i,key in enumerate(('u','v','U','theta')):
   np.testing.assert_allclose(rec.primary_sums[i]/rec.duration,np.mean(out[key][:-1],axis=0),rtol=1e-14,atol=1e-12)
  for i,key in enumerate(('k','epsilon','Km','Kh')):
   np.testing.assert_allclose(rec.secondary_sums[i]/rec.duration,np.mean(out[key][:-1],axis=0),rtol=1e-14,atol=1e-12)
  self.assertLess(rec.step_residual_max,1e-12)
  self.assertAlmostEqual(rec.ustar_integral/rec.duration,float(out['ustar'][:-1].mean()),places=12)
  primary,secondary=stage._profile_frames({'route':'synthetic'},out,rec)
  self.assertIn('v_final',primary)
  self.assertIn('Km_time_mean',secondary)
  self.assertEqual(primary.prescribed_surface_boundary.sum(),1)
  self.assertEqual(secondary.boundary_level.sum(),2)
  print('bitwise arrays:',arrays,'closure:',rec.step_residual_max)
 def test_artifact_identity(self):
  with tempfile.TemporaryDirectory() as td:
   path=Path(td)/'new.json'
   data={'run_id':'fresh-test','forcing_identity':{'method':stage.FORCING_METHOD,'height_independent':True,'reference_height_agl_m':400.},'primary_final_candidate':asdict(replace(BASE.ORIGINAL_COEFFICIENTS,c1_shear=1.54321))}
   path.write_text(json.dumps(data))
   settings={'qnse_parameters_file':path,'direct_parameters_file':path,'run_id':'fresh-test'}
   coeff,meta=stage.load_fitted_coefficients(settings,BASE)
   self.assertEqual(coeff['qnse_fit'].c1_shear,1.54321)
   self.assertEqual(len(coeff),2)
   for field,value in [('run_id','old-run'),('forcing_identity',{'method':'400m_wind_proxy'}),('primary_final_candidate',{})]:
    with self.subTest(field=field):
     bad={**data,field:value};path.write_text(json.dumps(bad))
     with self.assertRaises(ValueError):stage.load_fitted_coefficients(settings,BASE)
   path.write_text(json.dumps(data))
   other=Path(td)/'other.json';other.write_text(json.dumps({**data,'run_id':'different'}))
   with self.assertRaises(ValueError):stage.load_fitted_coefficients({**settings,'direct_parameters_file':other},BASE)
if __name__=='__main__':unittest.main()
