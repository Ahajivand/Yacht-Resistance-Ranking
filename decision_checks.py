"""Additional descriptive checks for Tables 2, 5–7 and Supplementary Material S1."""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np

TOL = 1e-10
KEY = ['Model_A','Model_B','Fn']
def score(d,p):
    return np.where(abs(p)<=TOL, 0.5, (np.sign(d)==np.sign(p)).astype(float))

def diagnostic_tables(folder):
    q=pd.read_csv(folder/'screening_heldout_pairs.csv')
    partitions, force=[],[]
    for dataset,block in q.groupby('Dataset'):
        base,aug=[block[block.Arm==k].set_index(KEY).sort_index()
                  for k in ('Dimensions','Dimensions + Cp + LCB')]
        assert base.index.is_unique and base.index.equals(aug.index)
        d=base.Observed_delta
        assert np.allclose(d,aug.Observed_delta,atol=1e-12,rtol=0)
        valid=abs(d)>TOL
        for method in ('Ridge','Kernel'):
            first=base[method+'_delta']
            extra=aug[method+'_delta']
            before=score(d,first)
            after=score(d,extra)
            assert (abs(extra[valid])>TOL).all()
            ties=abs(first)<=TOL
            if dataset=='UCI':
                assert np.array_equal(ties,base.Group_A==base.Group_B)
            for label,ids in [('tie',ties),('strict',~ties)]:
                m=valid & ids
                partitions.append([dataset,method,label,int(m.sum()),before[m].sum(),after[m].sum(),
                                   100*before[m].mean(),100*after[m].mean(),
                                   100*(after[m]-before[m]).sum()/valid.sum()])
            if dataset=='4TU':
                for u in (0.,.01,.025,.05,.10):
                    m=abs(d)>2*u+TOL
                    force.append([method,u,2*u,int(m.sum()),100*before[m].mean(),100*after[m].mean(),
                            np.mean((1-before[m])*abs(d[m])),np.mean((1-after[m])*abs(d[m]))])
    res=pd.DataFrame(partitions,columns=['Dataset','Learner','Base_prediction','Cases',
           'Credit_3','Credit_5','Score_3_pct','Score_5_pct','Net_contribution_pp'])
    bounds=pd.DataFrame(force,columns=['Learner','Bound_per_hull_N','Strict_gap_N',
                    'Cases','Score_3_pct','Score_5_pct','Mean_regret_3_N','Mean_regret_5_N'])
    assert res.query("Dataset=='UCI' and Learner=='Ridge'").Cases.tolist()==[54,3131]
    assert bounds.query("Learner=='Ridge'").Cases.tolist()==[3094,2960,2778,2506,2054]
    res.to_csv(folder/'choice_partition.csv',index=False)
    bounds.to_csv(folder/'force_sensitivity.csv',index=False)
    mapped=pd.read_csv(folder/'crosswalk.csv')
    dims=mapped[['LWL','Bwl','Tc']]/10.
    assert not dims.isna().any().any() and len(dims.drop_duplicates())==18
    assert np.allclose((dims-dims.mean())/dims.std(ddof=0),
        (10*dims-(10*dims).mean())/(10*dims).std(ddof=0),atol=1e-12,rtol=0)
    out=mapped[['Model','Design_group']].join(dims.add_suffix('_scaled')).join(
        mapped.filter(regex='^abs_difference_'))
    out.to_csv(folder/'geometry_diagnostics.csv',index=False,float_format='%.10g')
    twin=pd.read_csv(folder/'pair_predictions.csv').query('Twins and Method=="3 dimensions"')
    contrasts=twin.pivot(index='Fn',columns=['Model_A','Model_B'],values='Observed_delta').sort_index(axis=1)
    assert list(contrasts.columns)==[(10,11),(12,13),(17,18),(19,20)]
    contrasts.columns=[f'd_{a}_{b}' for a,b in contrasts.columns]
    from jst_delft_context import A3,A4
    contrasts['Delft']=-5*np.array(A3)+25*np.array(A4)
    obs=contrasts.iloc[:,:4].to_numpy()
    assert int((obs*contrasts[['Delft']].to_numpy()>0).sum())==52
    assert np.isclose(np.sqrt((obs**2).sum()/616),.50856479366)
    contrasts.to_csv(folder/'matched_contrasts.csv',float_format='%.7g')
    print('Absolute mean gap at first and last five Fn:',abs(obs[:5]).mean(),abs(obs[-5:]).mean())
    print(res.to_string(index=False))
    print(bounds.to_string(index=False))

if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('folder',type=Path)
    diagnostic_tables(arg.parse_args().folder)
