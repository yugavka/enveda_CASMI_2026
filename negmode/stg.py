import sys, numpy as np, pandas as pd, os
sys.path.insert(0, sys.argv[1]); from score import key, ranks
S=sys.argv[2]; d=S+'/hx22/'
ans=pd.read_csv(S+'/hans/answers.csv'); ans['k']=ans.smiles.map(key); A=ans.set_index('molecule_id')
f=lambda r: np.where(r>0,1/np.maximum(r,1),0)
files=['variants/submission_V2.csv','variants/submission_CUSTOM.csv']+[x for x in sorted(os.listdir(d)) if x.startswith('stage_')]+['submission.csv']
prev=None
for n in files:
    r=ranks(A.k,d+n); line=f'{n:32s}'
    for m in ['negative','positive']:
        ids=A.index[A.ionization_mode==m]; rr=r[ids]
        line+=f' | {m[:3]} MRR={f(rr).mean():.4f} top1={int((rr==1).sum()):3d} r2-5={int(((rr>1)&(rr<=5)).sum()):3d} in25={int((rr>0).sum()):3d}'
    print(line)
