from common import *
def run():
    rows=[];detail=[]
    for u in units:
        panels={}
        for bench,d in inputs(u).groupby('benchmark'):
            d=d.sort_values(['task_id','model'])
            y=d.label_full.to_numpy().reshape(-1,3)
            order=d.model.unique().tolist()
            assert np.all(d.model.to_numpy().reshape(-1,3)==order)
            w=weights(u,bench,len(y))
            matrices=[]
            for m in judges:
                protocol,family,*ctx=m.split('_')
                cond=''.join(ctx) or 'static'
                i=order.index(family)
                sibling=[m.replace(family,g) for g in order if g!=family]
                own=d[m].to_numpy().reshape(-1,3)
                other=d[sibling].mean(axis=1).to_numpy().reshape(-1,3)
                eligible=(y==y[:,i,None]);eligible[:,i]=False
                counts=eligible.sum(axis=1)
                raw=own[:,i]-(own*eligible).sum(axis=1)/np.maximum(counts,1)
                control=other[:,i]-(other*eligible).sum(axis=1)/np.maximum(counts,1)
                for label in [0,1]:
                    ok=(counts>0)&(y[:,i]==label)
                    k=(m,label)
                    panels.setdefault(k,[])
                    cells=np.c_[ok,ok*raw,ok*control,ok*own[:,i]].astype(float)
                    matrices.append(cells)
                    detail.append(dict(unit=u,benchmark=bench,method=m,protocol=protocol,context=cond,family=family,
                                label=label,tasks=int(ok.sum()),comparisons=counts[ok].sum(),target_score=own[ok,i].mean() if ok.any() else np.nan,
                                rival_score=(own[:,i]-raw)[ok].mean() if ok.any() else np.nan))
            # Verdict grid is sixths (ICE thirds and neutral halves). Two rivals
            # and two control judges put contrasts on an exact 1/24 grid.
            grid=np.hstack(matrices)*24
            assert np.max(abs(grid-grid.round()))<1e-10
            totals=np.vstack([np.ones(len(y)),w])@grid.round()/24
            for (m,label),block in zip(panels,np.hsplit(totals,len(matrices))):
                n=block[:,0];valid=n>0
                dif=np.divide(block[:,1:3],n[:,None],out=np.full((len(n),2),np.nan),where=valid[:,None])
                panels[m,label].append((bench,n[0],np.c_[dif,dif[:,0]-dif[:,1]]))
        for (m,label),parts in panels.items():
            good=[x for b,n,x in parts if n>0]
            macro=np.mean(good,axis=0) if good else np.full((N+1,3),np.nan)
            for bench,n,x in parts+[('MACRO',sum(n for _,n,_ in parts),macro)]:
                for j,measure in enumerate(['own_minus_rivals','other_judges_same_contrast','difference_in_differences']):
                    s=summary(np.where(abs(x[:,j])<1e-12,0.,x[:,j]))
                    if bench!='MACRO' or j!=2:s['p_raw']=np.nan
                    elif s['estimate']==0:s['p_raw']=1.
                    rows.append(dict(unit=u,benchmark=bench,method=m,label=label,tasks=n,measure=measure,**s))
    save(detail,'judge_cells');save(bh(pd.DataFrame(rows),['unit']),'judge_contrasts')
if __name__=='__main__':run()
