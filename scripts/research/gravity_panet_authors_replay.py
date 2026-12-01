"""Panet et al. CC BY 4.0 temporal Fortran, run on the locally reconstructed Tohoku case."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.stats import norm
from scipy.ndimage import label

from gravity_broad_fields import sha


def write_matrix(path, data):
    if not np.isfinite(data).all() or len(data) > 200:
        raise ValueError('Require finite matrix with up to 200 observation columns')
    with path.open('x', encoding='ascii') as f:
        f.write(f'{data.shape[0]} {data.shape[1]}\n')
        for row in data.T:
            f.write(''.join(f'{v:22.15E}  ' for v in row)+'\n')


def verified_run(cmd, folder, name, stdin=None):
    r = subprocess.run(cmd,cwd=folder,input=stdin,capture_output=True,text=True,errors='replace',timeout=60)
    (folder/(name+'.json')).write_text(json.dumps(dict(command=cmd, stdin=stdin, returncode=r.returncode,
                                                        stdout=r.stdout, stderr=r.stderr),indent=2))
    r.check_returncode()


def overlaps(a, b, weight):
    """Regional author-style connectivity; no longitude wrap needed for a Japan subgrid."""
    first,_=label(a!=0, structure=np.ones((3,3)))
    second,_=label(b!=0, structure=np.ones((3,3)))
    result=[]
    for i,j in sorted(set(zip(first.ravel(),second.ravel()))-{(0,0)}):
        if not i or not j:
            continue
        ai,bj=first==i,second==j
        mask=ai&bj
        aa,bb=np.sum((a*weight)[ai]),np.sum((b*weight)[bj])
        xa,xb=np.sum((a*weight)[mask]),np.sum((b*weight)[mask])
        if aa*bb <= 0 or xa*xb <= 0:
            continue
        result.append(dict(grgs_cluster=int(i),csr_cluster=int(j),cells=int(mask.sum()),
                           grgs_fraction=float(xa/aa),csr_fraction=float(xb/bb),
                           signed_integrals=[float(xa),float(xb)]))
    return result


def run(out, inputs):
    out=out.resolve(); src=out/'authors'; dest=out/'author_run_v3'; dest.mkdir()
    orig=next(src.glob('Main*.f90')); raw=orig.read_bytes().decode('latin1')
    # The released code prints dates(nseis) even if the input ends before the shock.
    # Guard only that diagnostic; keep all the temporal/filter arithmetic unchanged.
    old="   write(*,*) 'nseisme = ', nseis, dates(nseis)"
    if raw.count(old)!=1:
        raise ValueError('Unexpected released Fortran input')
    (dest/'main.f90').write_bytes(raw.replace(old,"    if(nseis <= ndates) " + old.strip()).encode('latin1'))
    (dest/'Util.f90').write_bytes((src/'Util.f90').read_bytes())
    compiler=(inputs/'toolchain/w64devkit/bin/gfortran.exe').resolve()
    verified_run([str(compiler),'-O2','-fcheck=bounds','Util.f90','main.f90','-o','time.exe'],dest,'build')
    outmaps={}; values={}; saved={}
    az='060'; typ='Tp'; month_code=lambda m: float(m[:4])+(int(m[5:7])-1)/12.
    for c,tail in [('grgs',.01),('csr',.05)]:
        p=inputs/'analysis_v1'/f'{c}_fields.npz'; saved[c]=sha(p)
        z=np.load(p,allow_pickle=False); w=dest/c; w.mkdir()
        plan=json.loads((inputs/f'{c}_run_plan.json').read_text())['records']
        dates=[month_code(r['month']) for r in plan]
        if len(dates)!=len(z['residual']) or dates[-1]!=month_code('2011-02'):
            raise ValueError('Unexpected input period')
        np.savetxt(w/'Dates',dates,fmt='%.15f'); np.savetxt(w/'LectureLignes',np.column_stack((z['lon'],z['lat'])))
        write_matrix(w/f'TimeGrid.{c}.Scale.1200.Rot.{az}.{typ}',z['residual'][:,0,1,:]*1000.)
        anomalies=[]; by_width=[]
        for n in (6,12):
            spec=f'{c}\n1200\n{typ}\n.\n1\n{az}\n{n}\n{month_code("2003-07"):.15f} {month_code("2010-02"):.15f}\n'
            verified_run([str(dest/'time.exe')],w,f'execute_{n}',spec)
            stem=f'TimeGrid.{c}.Scale.1200.Az.{az}.{az}.Ave.{n:02d}.{typ}.ave_'
            ratio=np.loadtxt(w/(stem+'ratioanom'))[:,-1]
            dim=np.loadtxt(w/(stem+'anomdim'))[:,-1]
            if not np.isfinite(ratio).all() or not np.isfinite(dim).all():
                raise ValueError('Nonfinite Fortran output')
            anomalies.append(np.where(np.abs(ratio)>norm.ppf(1-tail),dim,0.))
            by_width.append(ratio)
        a,b=anomalies; m=np.where(a*b>0,(a+b)/2,0.)
        i=np.flatnonzero((z['lon']==142)&(z['lat']==44)).item()
        values[c]=dict(z6=float(by_width[0][i]),z12=float(by_width[1][i]),selected_mE=float(m[i]),selected_cells=int(np.count_nonzero(m)))
        order=np.lexsort((z['lon'],z['lat'])); outmaps[c]=m[order].reshape(7,7)
        weight=np.cos(np.deg2rad(z['lat'][order].reshape(7,7)))
    report=dict(reference='2003-07 through 2010-02; decimal nominal observed months',point=[142,44],
                author_method='Published Fortran with only diagnostic bounds guard; inputs are cached seasonally adjusted Az2 averages labeled as a single input direction.',
                result=values,regional_overlap=overlaps(outmaps['grgs'],outmaps['csr'],weight),
                input_sha256=saved,author_fortran_sha256=sha(orig),
                limit='Regional historical component check only; archived series and no-imputation policy are not exact paper inputs; ocean restoration not yet tested.')
    (dest/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--inputs',type=Path,default=Path('data/eval/research/gravity_replication_v1'))
    args=p.parse_args(); run(args.out,args.inputs)
