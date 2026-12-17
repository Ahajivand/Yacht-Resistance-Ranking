"""Check internal consistency of published aggregates without raw data or fitting."""
from pathlib import Path
import csv, math, sys

root = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/'summary'
def rows(name):
    with (root/(name+'.csv')).open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))

def close(a,b,eps=1e-8):
    if not math.isclose(float(a),float(b),abs_tol=eps,rel_tol=0):
        raise ValueError(f'Disagreement: {a} vs {b}')

t=rows('matched_contrasts')
ds=[float(r[k]) for r in t for k in r if k.startswith('d_')]
close(len(ds),56)
close(math.sqrt(sum(d*d for d in ds)/616),0.50856479366)
close(sum(float(r[k])*float(r['Delft'])>0 for r in t for k in r if k.startswith('d_')),52)
for kind,n in [('UCI',3185),('4TU',3094)]:
    for method in ['Ridge','Kernel']:
        q=[r for r in rows('choice_partition') if r['Dataset']==kind and r['Learner']==method]
        close(sum(int(r['Cases']) for r in q),n)
        for mode in ['3','5']:
            obs=sum(float(r['Credit_'+mode]) for r in q)/n
            arm='Dimensions' if mode=='3' else 'Dimensions + Cp + LCB'
            z=[r for r in rows('observed_gap_sensitivity') if r['Dataset']==kind and
               r['Arm']==arm and r['Speed_band']=='All' and r['Learner']==method and
               float(r['Observed_min_relative_gap'])==0]
            close(len(z),1)
            close(obs,z[0]['Score'])
            if kind=='4TU':
                z=[r for r in rows('force_sensitivity') if r['Learner']==method and
                   float(r['Bound_per_hull_N'])==0]
                close(100*obs,z[0]['Score_'+mode+'_pct'])
for r in rows('selective_screening'):
    close(int(r['Accepted']),int(r['Scored'])+int(r['Accepted_with_observed_tie']))
    close(float(r['Coverage']),int(r['Accepted'])/int(r['Total']))
    if int(r['Scored']): close(r['Wrong_fraction'],int(r['Wrong'])/int(r['Scored']))
for method in ('3 dimensions','3 dimensions + Cp + LCB'):
    s=[r for r in rows('series_pair_scores_by_family') if r['Method']==method and r['Fn_band']=='All Fn']
    close(len(s),6)
    n=sum(int(r['N_pair_speed']) for r in s)
    close(n,3094)
    r=next(r for r in rows('series_pair_scores') if r['Method']==method and r['Fn_band']=='All Fn')
    for col in ['Correct_pct','Mean_regret']:
        close(r[col],sum(float(x[col])*int(x['N_pair_speed']) for x in s)/n)
print('Aggregate checks passed. No source files were loaded and no models were fitted.')
