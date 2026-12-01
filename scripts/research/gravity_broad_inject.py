"""Inject a signed synthetic coefficient perturbation before the original Fortran transform."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import sph_harm_y

from gravity_broad_fields import build, sha, synthesize, DEGREE
from gravity_broad_panel import R, xyz
from gravity_broad_score import measure


def coefficient_dipole(flanks, degree=DEGREE):
    """Two opposing Gaussian lobes, arbitrary strength (not a physical rupture model)."""
    out=[]
    for n in range(degree+1):
        for m in range(n+1):
            w=0j
            if n>=2:
                phi,lat=np.deg2rad(np.asarray(flanks).T)
                y=sph_harm_y(n,m,np.pi/2-lat,phi)
                # scipy's complex harmonic includes the Condon–Shortley phase;
                # the engine input is in the geodetic coefficient convention.
                w=(y[0]-y[1])*(-1)**m*np.sqrt(4*np.pi*(1 if m==0 else 2))
                w *= (1e-8/(2*n+1))*np.exp(-.5*n*(n+1)*(250/R)**2)
            out.append((n,m,w.real,w.imag))
    return np.array(out)


def row_with_coeff(out,label,key,data):
    p=out/'in'/f'{label}_{key}.txt'
    np.savetxt(p,data,fmt=['%d','%d','%.17e','%.17e'])
    return dict(source=label,window_id=key,coefficients_path=str(p),input_sha256=sha(p))


def scores(p,site):
    with np.load(p,allow_pickle=False) as f:
        return measure(f['lat'],f['lon'],f['horizontal'][0],[site])[0]*1000


def main(root,out):
    root,out=Path(root),Path(out).resolve()
    out.mkdir(parents=True,exist_ok=False)
    (out/'in').mkdir()
    sites=json.loads((root/'panel/stations.json').read_text())
    for p in (root/'global_fields/plan.json',root/'native_fields/plan.json'):
        assert p.is_file()
    all_global=[json.loads(l) for l in (root/'native_fields/complete.jsonl').read_text().splitlines()]
    use={'2020-01','2020-07','2021-01','2021-07'}
    archive=sorted([r for r in all_global if r['source'] in ('csr_fo','gfz_fo') and r['month'] in use],
                   key=lambda r:r['observed_end_exclusive'])
    chosen={(r['source'],r['month']):r for r in archive}
    if len(chosen)!=2*len(use):
        raise ValueError('Chosen native windows are incomplete')
    exe=build(out/'engine').resolve()
    case_sites={name:min(sites,key=lambda s:np.linalg.norm(xyz(lon,lat)-s['center_xyz']))
                for name,lon,lat in [('japan',143,39),('chile',-74,-34),('nz',178,-40)]}
    template={}
    for name,s in case_sites.items():
        dip=coefficient_dipole([[s['upper_lon'],s['upper_lat']],[s['lower_lon'],s['lower_lat']]])
        r=synthesize(out,exe,row_with_coeff(out,name,'injection_only',dip))
        with np.load(r['fields'],allow_pickle=False) as f:
            peak=np.argmax(np.linalg.norm(f['horizontal'][0],axis=1))
            point=xyz(f['lon'][peak],f['lat'][peak])
            offset=R*np.min(2*np.arcsin(np.clip(np.linalg.norm(np.array([s['upper_xyz'],s['lower_xyz']])-point,axis=1)/2,0,1)))
            if offset>900:
                raise ValueError(f'Synthetic peak misses intended geographic lobes: {name}, {offset:.1f} km')
        calibration=scores(r['fields'],s)[0]
        if abs(calibration)<1e-5:
            raise ValueError('Numerically indistinguishable injected template')
        template[name]=(dip,calibration,s)
    plan=[]
    for name,(dip,calibration,s) in template.items():
        for i,rec in enumerate(chosen.values()):
            f=Path(rec['coefficients_path'])
            if sha(f)!=rec['input_sha256']:
                raise ValueError('Background digest mismatch')
            original=np.loadtxt(f)
            base=scores(rec['fields'],s)[0]
            for tag,amp in [('plus',.043),('minus',-.043)]:
                values=original.copy(); values[:,2:]+=dip[:,2:]*(amp/calibration)
                row=row_with_coeff(out,name,f'{i}_{tag}',values)
                plan.append((row,s,dict(case=name,station=s['station'],source=rec['source'],month=rec['month'],
                                        baseline_input_sha256=rec['input_sha256'],baseline_field_sha256=rec['fields_sha256'],
                                        baseline_signed_mE=base,injected_signed_mE=amp)))
    def run(job):
        row,s,proof=job
        res=synthesize(out,exe,row)
        actual=scores(res['fields'],s)[0]-proof['baseline_signed_mE']
        return dict(proof,actual_signed_mE=actual,error_mE=actual-proof['injected_signed_mE'],
                    injected_field=res['fields'],injected_field_sha256=res['fields_sha256'])
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(run,plan))
    tab=pd.DataFrame(rows)
    tab.to_csv(out/'coefficient_injections.csv',index=False)
    max_error=float(abs(tab.error_mE).max())
    if max_error>1e-5:
        raise ValueError(f'Coefficient-to-score linear reconstruction error {max_error:g} mE')
    report=dict(trials=len(rows), max_abs_error_mE=max_error, signs_recovered=int((np.sign(tab.actual_signed_mE)==np.sign(tab.injected_signed_mE)).sum()),
                limitation='Planted lobes scaled to produce a fixed score in isolation; confirms synthesis and sign transport on real backgrounds, not an independent threshold/detection-rate estimate or a physical source-amplitude claim.')
    (out/'verification.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='data/eval/research/gravity_broad_v1')
    p.add_argument('--out',required=True)
    a=p.parse_args(); main(a.root,a.out)
