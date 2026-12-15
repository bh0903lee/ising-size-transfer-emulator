"""Scientific and information-contract regression tests; CPU only."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import torch

HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
os.environ['H2H_DEVICE']='cpu'
from b3_deps import proto
from b3_model import DEFAULT,Phi6Kernel,coefficients,energy,gradient,mala,restrict
from b3_fit import adequacy,evaluate,stationary
from b3_score import compare,holdout_gate,EXPECTED_PROTOCOLS
from b3 import fit_input_paths,write_json,lock_outputs,verify,validate_smoke_config

torch.set_num_threads(1)
torch.manual_seed(20261026)


class Physics(unittest.TestCase):
    def test_stationary_scalar_statistics_and_chain_series_are_distinct(self):
        cfg=json.loads((HERE/'cfg_smoke.json').read_text())['fit']
        r=stationary(DEFAULT,8,2.3,cfg,'schema-test')
        self.assertIsInstance(r['ec'],float)
        self.assertEqual(r['ec_series'].shape,(cfg['records'],cfg['chains']))
        self.assertAlmostEqual(r['ec'],float(r['ec_series'].mean()),6)
        self.assertAlmostEqual(r['q2'],float(r['q_series'].mean()),6)

    def test_force_is_energy_gradient_at_both_meshes(self):
        for q in (1,2):
            x=torch.randn(3,8,8,dtype=torch.float64,requires_grad=True)
            T=torch.tensor([2.1,2.27,2.5],dtype=torch.float64)
            actual=torch.autograd.grad(energy(x,DEFAULT,T,2.269,q).sum(),x)[0]
            expected=gradient(x,*coefficients(DEFAULT,T,2.269,q))
            torch.testing.assert_close(actual,expected,rtol=1e-12,atol=1e-12)

    def test_z2_and_projection(self):
        x=torch.randn(6,8,8,dtype=torch.float64);T=torch.full((6,),2.2,dtype=torch.float64)
        torch.testing.assert_close(energy(x,DEFAULT,T,2.269),energy(-x,DEFAULT,T,2.269))
        torch.testing.assert_close(restrict(x,2).mean((1,2)),x.mean((1,2)))

    def test_mala_gaussian_invariant_variance(self):
        # Independent analytic harmonic target with kappa=0; finite h must not
        # inflate equilibrium variance as unadjusted Euler would.
        x=torch.zeros(96,4,4);g=torch.Generator().manual_seed(902)
        a=torch.ones(96,1,1);k=torch.zeros_like(a);h=torch.full_like(a,.7)
        values=[]
        for i in range(160):
            x,acc=mala(x,a,0.,0.,k,h,g)
            if i>=40: values.append(float((x*x).mean()))
        self.assertLess(abs(np.mean(values)-1),.06)

    def test_reproducibility_and_invalid_geometry(self):
        x=torch.randn(6,4,4);T=torch.full((6,),2.3)
        a=Phi6Kernel(DEFAULT,2.269).step(x[:,None],T,torch.Generator().manual_seed(4))
        b=Phi6Kernel(DEFAULT,2.269).step(x[:,None],T,torch.Generator().manual_seed(4))
        self.assertTrue(torch.equal(a,b))
        with self.assertRaises(ValueError):
            Phi6Kernel(DEFAULT,2.269).step(torch.zeros(6,1,5,5),T,torch.Generator().manual_seed(4))

    def test_represents_size_limited_domains(self):
        # Equal local domain scale on two boxes -> unresolved domains suppress
        # global m2. Capacity test, not measured Allen-Cahn exponent evidence.
        m2=[]
        for L in (8,48):
            g=torch.Generator().manual_seed(777+L)
            x=(torch.randint(0,2,(192,L//2,L//2),generator=g)*2-1).float()
            model=Phi6Kernel(DEFAULT,2.269,h=.04);T=torch.full((192,),2.1)
            for _ in range(12): x=model.step(x[:,None],T,g)
            m2.append(float((x.mean((1,2))**2).mean()))
        self.assertLess(m2[1]/m2[0],.2)


class Gates(unittest.TestCase):
    def test_missing_tau_or_bad_static_is_not_hidden(self):
        r={k:[.1] for k in ('lm2','U4','ec','q2','quench','tau','drive')}
        support={L:dict(eligible=5,closed=5) for L in (8,16)}
        self.assertTrue(adequacy(r,support)['passed'])
        r['ec']=[5.]
        self.assertFalse(adequacy(r,support)['passed'])
        r['ec']=[.1];support[16]['eligible']=0
        self.assertFalse(adequacy(r,support)['passed'])

    def test_L24_rejected_even_static(self):
        with self.assertRaises(ValueError):
            evaluate(DEFAULT,dict(eq=[dict(L=24)],quench=[]),[],{},'test')

    def test_strict_holdout_noninferiority_and_missing_units(self):
        r=dict(paired_E_phi6_minus_emu={f'emu_s{i}':dict(ci95=[-.03,.04]) for i in (1,2,3)},periodic_required=True,
               paired_area_emu_minus_phi6={f'emu_s{i}':dict(ci95=[-.09,.08]) for i in (1,2,3)})
        full={name:json.loads(json.dumps(r)) for name in EXPECTED_PROTOCOLS}
        self.assertTrue(holdout_gate(full)['passed'])
        self.assertFalse(holdout_gate({'hyst':r})['passed'])
        r['paired_area_emu_minus_phi6']['emu_s2']={'status':'not available'}
        self.assertFalse(holdout_gate({'hyst':r})['passed'])
        self.assertFalse(holdout_gate({})['passed'])


class Scorer(unittest.TestCase):
    def test_matches_frozen_metric_and_handles_nonstationary_units(self):
        p=dict(name='test',kind='periodic',period=16,n_periods=5,T_mid=2.27,amp=.25,rec_every=1,window_start=1)
        Tk,rec,t=proto.schedule(p)
        phase=2*np.pi*t/16
        m2=.4+.12*np.sin(phase-.4);ec=-.8+.15*np.sin(phase-.2)
        signs=np.tile([1,-1,1],4)
        ref=dict(t=t,T=Tk[rec],m=np.sqrt(m2)[:,None]*signs[None,:],ec=np.tile(ec[:,None],(1,12)))
        pred=dict(ref,m=ref['m']*.98)
        pcfg=dict(min_cycles=3,delta_cycle=.05,delta_window=.10,delta_phase=.15,area_floor=.005,nb=12)
        r=compare(p,ref,dict(phi6=pred,emu_s1=ref,emu_s2=ref,emu_s3=ref),2.269,pcfg,nb=12)
        self.assertAlmostEqual(r['summary']['phi6']['E_m2']['point'],abs(2*np.log(.98)),12)
        self.assertAlmostEqual(r['cycles']['methods']['phi6']['rel_A_m'],.98**2-1,10)
        self.assertEqual(r['cycles']['quasi_static_control_area']['status'].split(':')[0],'not evaluated')
        bad=dict(pred,T=pred['T']+.01)
        with self.assertRaises(ValueError): compare(p,ref,dict(phi6=bad,emu_s1=ref),2.269,pcfg,12)


class Provenance(unittest.TestCase):
    def test_fit_paths_exclude_L24_and_other_runs(self):
        cfg=json.loads((HERE/'cfg_smoke.json').read_text())
        paths=fit_input_paths(cfg)
        self.assertFalse(any('L24' in str(p) or '/pred/' in str(p) for p in paths))
        cfg['contract']='studies/protocol_baseline2/MAIN_OUT'
        with self.assertRaises(ValueError):fit_input_paths(cfg)

    def test_smoke_budget_cannot_be_promoted(self):
        cfg=json.loads((HERE/'cfg_smoke.json').read_text())
        validate_smoke_config(cfg)
        cfg['fit']['chains']=1320
        with self.assertRaises(ValueError):validate_smoke_config(cfg)

    def test_guard_blocks_symlink_score_and_unlisted_L24(self):
        with tempfile.TemporaryDirectory(dir=HERE,prefix='test_guard_') as tmp, tempfile.TemporaryDirectory(dir=HERE,prefix='test_forbidden_') as other:
            out=Path(tmp);forbidden=Path(other)/'eq_wide_L24.pt'
            forbidden.write_text('synthetic forbidden payload')
            (Path(other)/'score.json').write_text('{}')
            (out/'alias.pt').symlink_to(forbidden)
            script='''
import sys
from pathlib import Path
from b3_guard import install
out=Path(sys.argv[1]); install(out,'test',[],[])
for p in [out/'alias.pt',Path(sys.argv[2])/'score.json']:
 try: p.read_bytes()
 except PermissionError: pass
 else: raise AssertionError(str(p))
(out/'own.txt').write_text('allowed')
'''
            result=subprocess.run([sys.executable,'-B','-c',script,str(out),other],cwd=HERE,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            logs=[json.loads(x) for x in (out/'access_test.log').read_text().splitlines()]
            self.assertEqual(sum(not x['allowed'] for x in logs),2)

    def test_guard_external_extensions_mutations_and_input_symlinks(self):
        with tempfile.TemporaryDirectory(dir=HERE,prefix='test_guard_') as tmp, tempfile.TemporaryDirectory() as foreign:
            out=Path(tmp);other=Path(foreign)
            for name in ('secret.npy','secret.txt','secret.H5','no_extension'):
                (other/name).write_text('synthetic forbidden fixture')
            (out/'allow_alias.pt').symlink_to(other/'secret.npy')
            script='''
import sys,os
from pathlib import Path
from b3_guard import install
out,other=map(Path,sys.argv[1:])
try: install(out,'bad',[out/'allow_alias.pt'],[])
except ValueError: pass
else: raise AssertionError('symlink input accepted')
install(out,'test',[],[])
for p in other.iterdir():
 try: p.read_bytes()
 except PermissionError: pass
 else: raise AssertionError(str(p))
for op in [lambda:(other/'secret.txt').unlink(),lambda:os.rename(other/'secret.npy',out/'stolen'),lambda:os.system('true')]:
 try: op()
 except PermissionError: pass
 else: raise AssertionError('mutation/process allowed')
'''
            result=subprocess.run([sys.executable,'-B','-c',script,str(out),str(other)],cwd=HERE,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertTrue((other/'secret.txt').exists())

    def test_lock_tampering_is_detected(self):
        with tempfile.TemporaryDirectory(dir=HERE,prefix='test_lock_') as tmp:
            out=Path(tmp);write_json(out/'cfg_effective.json',{'scope':'test'});(out/'a.txt').write_text('a')
            lock_outputs(out,[],out/'cfg_effective.json');self.assertTrue(verify(out)['ok'])
            (out/'a.txt').write_text('b')
            with self.assertRaises(RuntimeError):verify(out)

    def test_output_addition_is_detected(self):
        with tempfile.TemporaryDirectory(dir=HERE,prefix='test_lock_') as tmp:
            out=Path(tmp);write_json(out/'cfg_effective.json',{'scope':'test'})
            lock_outputs(out,[],out/'cfg_effective.json');(out/'extra.txt').write_text('unexpected')
            with self.assertRaises(RuntimeError):verify(out)

if __name__=='__main__':unittest.main()
