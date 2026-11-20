import sys, numpy as np, pandas as pd, os
sys.path.insert(0, sys.argv[1]); from score import key, ranks
S=sys.argv[2]; d=S+'/'+sys.argv[3]+'/'
ans=pd.read_csv(S+'/'+sys.argv[4]+'/answers.csv'); ans['k']=ans.smiles.map(key); A=ans.set_index('molecule_id')
a,b=sys.argv[5],sys.argv[6]
ra=ranks(A.k,d+a); rb=ranks(A.k,d+b)
f=lambda r: np.where(r>0,1/np.maximum(r,1),0)
for m in ['negative','positive']:
    ids=A.index[A.ionization_mode==m]
    da=f(ra[ids]); db=f(rb[ids]); diff=db-da
    rng=np.random.default_rng(0); bs=[diff[rng.integers(0,len(diff),len(diff))].mean() for _ in range(2000)]
    print(f'{sys.argv[3]} {m:8s} n={len(ids)} {a}={da.mean():.4f} -> {b}={db.mean():.4f}  d={diff.mean():+.4f} CI[{np.percentile(bs,2.5):+.4f},{np.percentile(bs,97.5):+.4f}] up={int((diff>0).sum())} down={int((diff<0).sum())}')
