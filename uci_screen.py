"""Reproduce Tables 4 and 5 from UCI and the derived, dimensionless lookup."""
import argparse, hashlib, io, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from analysis import SHA, DESC, DIMS, main_protocol, compare_pairs, scores, pair_scores, require

def evaluate(a, out):
    require(a.shape==(308,7), 'Expected the original UCI record order, 308 by 7')
    d=pd.DataFrame(a,columns=DESC+['Fn','Observed'])
    d['UCI_row']=np.arange(1,309)
    d['Model']=np.repeat(np.arange(1,23),14)
    require(np.array_equal(d.Fn.values,np.tile(np.arange(5,19)/40,22)), 'Grid or order changed')
    require(len(d[DESC].drop_duplicates())==22 and
            d.groupby('Model')[DESC].nunique().eq(1).all().all(),'Invalid blocks')
    m=pd.read_csv(Path(__file__).with_name('geometry_diagnostics.csv'))
    for k in DIMS:
        m[k]=m[k+'_scaled']
    require(m.groupby(DIMS).ngroup().add(1).equals(m.Design_group),'Bad group index')
    d=d.merge(m[['Model','Design_group']+DIMS],on='Model',validate='many_to_one',sort=False)
    require(np.max(abs(d.LWL/d.Bwl-d.L_B))<.025 and np.max(abs(d.Bwl/d.Tc-d.B_T))<.05,
            'Geometry mismatch')
    pred=main_protocol(d)
    pq=compare_pairs(d)
    results=pd.DataFrame([{'Method':key,**scores(v)} for key,v in pred.groupby('Method',sort=False)])
    order=pair_scores(pq).query('Fn_band=="All Fn"')
    require(np.isclose(results.set_index('Method').loc['3 dimensions','RMSE'],1.5032577862),'Unexpected RMSE')
    require(np.isclose(order.set_index(['Scope','Method']).loc[('All','3 dimensions + Cp + LCB'),'Correct_pct'],
                       100*2504/3185),'Unexpected score')
    out.mkdir(exist_ok=True,parents=True)
    for file,x in [('table4',results),('table5',order),('point_estimates',pred),('pair_estimates',pq)]:
        x.to_csv(out/(file+'.csv'),index=False)
    print(results.to_string(index=False))
    print(order.to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path,help='UCI archive or pinned project CSV')
    p.add_argument('output',type=Path)
    args=p.parse_args()
    sha=hashlib.sha256(args.input.read_bytes()).hexdigest()
    if sha==SHA['uci.zip']:
        with zipfile.ZipFile(args.input) as z:
            x=np.loadtxt(io.BytesIO(z.read('yacht_hydrodynamics.data')))
        print('Using official UCI archive')
    elif sha==SHA['yacht_hydro.csv']:
        x=pd.read_csv(args.input)[['LC','PC','L/D','B/Dr','L/B','Fr','Rr']].to_numpy()
        print('Using the seven corresponding project fields. This path does not verify UCI against the project.')
    else:
        p.error("Input does not match the cited UCI ZIP or project CSV")
    evaluate(x,args.output)
