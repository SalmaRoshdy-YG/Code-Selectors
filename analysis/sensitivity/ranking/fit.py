from common import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from scipy.special import expit
def pairs(t):
    left=[];right=[];w=[]
    for _,g in t.groupby('task_id'):
        a=g.index[g.label_full==1]; b=g.index[g.label_full==0]
        for i in a:
            for j in b:
                left.append(i);right.append(j);w.append(1/(len(a)*len(b)))
    return np.array(left),np.array(right),np.array(w)
def fit(u):
    t,e,names=fitdata(u)
    l,r,w=pairs(t)
    assert np.isclose(w.sum(),t.loc[l,'task_id'].nunique())
    scores={}; rows=[]; lineage=[]
    # As for M3, use the frozen M2 probabilities after checking the independent refit.
    # This fixes the exact tie sets across different numerical libraries.
    keys=K+['unit','method']
    archive=read('data/augmentation/m2_probabilities.csv').query('unit==@u')
    regenerated=read('results/generated/sensitivity/candidate_level_augmentation_predictions.csv')
    regenerated=regenerated[(regenerated.unit==u)&~regenerated.method.str.contains('codescore')]
    orig=archive.merge(regenerated[keys+['M2_plus_score']],on=keys,validate='1:1',suffixes=('','_refit'))
    assert len(orig)==len(archive)==len(regenerated)
    np.testing.assert_allclose(orig.M2_plus_score,orig.M2_plus_score_refit,atol=1e-5,rtol=0)
    for parent in ['G','M2','M3','P1','P2']:
        cat=['model']+(['benchmark'] if parent in ('M2','M3') else [])
        enc=OneHotEncoder(sparse_output=False,handle_unknown='ignore')
        a=enc.fit_transform(t[cat]);b=enc.transform(e[cat]);cols=list(enc.get_feature_names_out())
        if parent in ('P2','M3'):
            a=np.c_[a,t.crashed];b=np.c_[b,e.crashed];cols+=['crashed']
        pair=parent.startswith('P')
        for m in ['']+names:
            label=parent+('+'+m if m else '')
            x=np.c_[a,score(t,m)] if m else a
            z=np.c_[b,score(e,'base_'+m)] if m else b
            model=LogisticRegression(C=1.,tol=1e-9,max_iter=1000,fit_intercept=not pair)
            if pair:
                delta=x[l]-x[r]
                model.fit(np.vstack([delta,-delta]),np.repeat([1,0],len(w)),sample_weight=np.tile(w/2,2))
                v=model.decision_function(z)
            else:
                model.fit(x,t.label_full)
                v=expit(model.decision_function(z))
            assert model.n_iter_[0]<1000 and np.isfinite(v).all()
            # Report original M2/M3 using frozen predictions after checking refit.
            ref=None
            if parent=='M3' or (parent=='M2' and not m) or label=='G':
                ref=e['M1' if label=='G' else label].to_numpy()
            elif parent=='M2':
                ref=e[K].merge(orig[orig.method==m],on=K,validate='1:1').M2_plus_score.to_numpy()
            err=np.nan
            if ref is not None:
                err=np.abs(ref-v).max()
                assert len(ref)==len(e) and err<1e-5,(label,err)
            scores[label]=ref if ref is not None else v
            coef=dict(zip(cols+(['score_logit'] if m else []),model.coef_[0]))
            rows.append(dict(unit=u,method=label,fit_candidates=len(t),fit_tasks=t.task_id.nunique(),mixed_tasks=int(w.sum()),
               discordant_pairs=len(w),oriented_training_rows=2*len(w) if pair else 0,eval_candidates=len(e),eval_tasks=e.task_id.nunique(),
               iterations=model.n_iter_[0],intercept=float(np.ravel(model.intercept_)[0]),refit_max_error=err,**coef))
    for c in e:
        if c.startswith(('M4','M5','M6')):scores[c]=e[c].to_numpy()
    for m,g in orig.groupby('method'):
        if 'seed_' in m and m not in names:
            scores['M2+'+m]=e[K].merge(g,on=K,validate='1:1').M2_plus_score.to_numpy()
    for m in names:
        a=t[m];b=e['base_'+m]
        assert np.isfinite(b).all() and b.min()>=0
        lineage.append(dict(unit=u,method=m,source='validation' if u=='fixed' else 'oof',fit_column=m,eval_column='base_'+m,
            fit_invalid=int((~np.isfinite(a)|(a<0)).sum()),eval_invalid=int((~np.isfinite(b)|(b<0)).sum()),
            fit_neutral=(a==.5).sum(),eval_neutral=(b==.5).sum(),fit_min=a.min(),fit_max=a.max(),eval_min=b.min(),eval_max=b.max()))
    save(pd.concat([e[K+['label_full','crashed']],pd.DataFrame(scores)],axis=1),'scores_'+u)
    save(rows,'fits_'+u);save(lineage,'lineage_'+u)
if __name__=='__main__':
    for u in units[1:]:fit(u)
