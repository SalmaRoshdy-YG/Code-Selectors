"""Check detector-only changes and paired selection credits."""
from pathlib import Path
import numpy as np,pandas as pd,hashlib,json,os
from scipy.stats import rankdata
repo=Path(__file__).resolve().parents[3]
R=Path(__file__).resolve().parents[3]/'results/generated/sensitivity/ranking'
k=['benchmark','model','task_id','sol_idx']
def tab(t):return pd.read_csv(R/(t+'.csv'))
def main():
    d=tab('status_components')
    out=tab('detector_only')
    n=0
    for u in out.unit.unique():
        s=pd.read_csv(repo/f'data/predictions/{u}_predictions.csv')
        x=d.merge(s[k+['prior_model','prior_model_nc','crash']],on=k,validate='1:1')
        for method in ['prior_model_nc','crash']:
            rows=[]
            for b,a in x.groupby('benchmark'):
                a=a.sort_values(['task_id','model'])
                y=a.label.values.reshape(-1,3)
                def metrics(v):
                    pos=int(y.sum());neg=y.size-pos
                    auc=(rankdata(v)[y.ravel()==1].sum()-pos*(pos+1)/2)/(pos*neg)
                    m=v.reshape(y.shape)
                    pairs=(y[:,:,None]>y[:,None,:])
                    dif=m[:,:,None]-m[:,None,:]
                    pair=((dif[pairs]>0).sum()+.5*(dif[pairs]==0).sum())/pairs.sum()
                    pick=m==m.max(axis=1,keepdims=True)
                    top=((pick*y).sum(axis=1)/pick.sum(axis=1)).mean()
                    return np.array([auc,pair,top]),pick
                old,i=metrics(a[method].values)
                new,j=metrics((1-a.reconstructed.values)*(a.prior_model.values if method!='crash' else 1))
                rows.append((old,new))
                z=out.query('unit==@u and method==@method and benchmark==@b').set_index('metric').loc[['auc','macro_pair','top1']]
                assert (z.topsets_changed==(i!=j).any(axis=1).sum()).all()
                np.testing.assert_allclose(z[['recorded','detector_only','difference']].values.T,[old,new,new-old],atol=1e-12,rtol=0)
                n+=len(z)
            z=out.query("unit==@u and method==@method and benchmark=='MACRO'").set_index('metric').loc[['auc','macro_pair','top1']]
            np.testing.assert_allclose(z[['recorded','detector_only']].values.T,np.mean(rows,axis=0),atol=1e-12,rtol=0)
            n+=len(z)
    assert n==len(out)
    s=tab('selection').query("scale=='macro_rate'")
    e=tab('contrasts').query("benchmark=='MACRO' and analysis!='ICT' and metric=='top1'")
    cols=['unit','pool','cohort','analysis','baseline','method']
    x=s.merge(e,on=cols,validate='1:1')
    assert len(x)==len(s)==len(e)
    np.testing.assert_allclose(x.net,x.estimate,atol=1e-12,rtol=0)
    print(f'Checked {n} detector contrasts and {len(x)} net selection effects')
if __name__=='__main__':main()
