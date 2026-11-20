import sys, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1]); from score import key
S=sys.argv[2]; d=S+'/'+sys.argv[3]+'/'
ans=pd.read_csv(S+'/'+sys.argv[4]+'/answers.csv'); print(ans.columns.tolist())
ans['k']=ans.smiles.map(key)
mode=ans.set_index('molecule_id')['ionization_mode'] if 'ionization_mode' in ans else None
F=pd.read_parquet(d+'neural_candidate_features.parquet')
P=pd.read_parquet(d+'neural_public.parquet')[['molecule_id','smiles','neural_score']].rename(columns={'neural_score':'ns_pub'})
O=pd.read_parquet(d+'neural_ours.parquet')[['molecule_id','smiles','neural_score']].rename(columns={'neural_score':'ns_our'})
F=F.merge(P,on=['molecule_id','smiles'],how='left').merge(O,on=['molecule_id','smiles'],how='left')
F['ck']=F.smiles.map(key)
tk=ans.set_index('molecule_id').k
F['truth']=F.ck==F.molecule_id.map(tk)
print('metric_key==ck share', (F.metric_key==F.ck).mean())
# final submission rank
sub=pd.read_csv(d+'submission.csv').set_index('molecule_id').smiles
def frank(mid):
    for i,s in enumerate(sub[mid].split(';')[:25],1):
        if key(s)==tk[mid]: return i
    return 0
ans['final']=ans.molecule_id.map(frank)
has=F.groupby('molecule_id').truth.any()
sig={'baseline_rank':-1,'main_rank':-1,'prefusion_rank':-1,'engine2_rank':-1,'pubchem_rank':-1,'proxy_gl':1,'ice':1,'gl':1,'library_max':1,'neural_score':1,'ns_pub':1,'ns_our':1,'neural_cos':1,'neural_fp':1}
def rr(r): return np.where(r>0,1/np.maximum(r,1),0)
for m in ['negative','positive']:
    ids=ans[ans.ionization_mode==m].molecule_id
    ids_in=[i for i in ids if has.get(i,False)]
    print(f'\n== {m}: n={len(ids)} truth in 25-pool={len(ids_in)}  final MRR(all)={rr(ans.set_index("molecule_id").final[ids]).mean():.4f}  final MRR(in-pool)={rr(ans.set_index("molecule_id").final[ids_in]).mean():.4f}')
    for s,sg in sig.items():
        rs=[]
        for i in ids_in:
            g=F[F.molecule_id==i]; v=sg*g[s].astype(float).fillna(-1e9 if sg>0 else 1e9)*1 if sg>0 else -g[s].astype(float).fillna(1e9)
            v=g[s].astype(float); v=v.fillna(v.min()-1 if sg>0 else v.max()+1)*sg
            tv=v[g.truth].max(); rs.append(1+(v>tv).sum())
        rs=np.array(rs); print(f'  {s:15s} MRR={rr(rs).mean():.4f} top1={np.mean(rs==1):.3f}')
print('\n--- tie-aware, neg, split by truth library_max')
A=ans.set_index('molecule_id')
for m in ['negative']:
    ids_in=[i for i in A.index[A.ionization_mode==m] if has.get(i,False)]
    rows=[]
    for i in ids_in:
        g=F[F.molecule_id==i]; t=g[g.truth].iloc[0]
        r={'mid':i,'final':A.final[i],'tlib':t.library_max,'leadlib':g.library_max.max(),'n':len(g)}
        for s in ['main_rank','baseline_rank','engine2_rank','pubchem_rank','neural_score','gl','ice']:
            v=g[s].astype(float); sg=-1 if 'rank' in s else 1
            if v.isna().all(): r[s]=np.nan; continue
            v=v.fillna(v.min()-1 if sg>0 else v.max()+1)*sg; tv=v[g.truth].max()
            r[s]=1+(v>tv).sum()+0.5*((v==tv).sum()-1)
        rows.append(r)
    R=pd.DataFrame(rows)
    print(R.describe().T[['count','mean']])
    R['libhit']=R.tlib.fillna(0)>=0.7
    for h,gg in R.groupby('libhit'):
        print('libhit',h,len(gg),'final',rr(gg.final.values).mean().round(3),{s:round(float(np.nanmean(1/gg[s])),3) for s in ['main_rank','baseline_rank','neural_score','gl','ice']})
    print(R.sort_values('final').to_string())
