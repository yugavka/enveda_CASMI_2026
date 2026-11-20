import sys, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1]); from score import key, ranks
S=sys.argv[2]
f=lambda r: np.where(r>0,1/np.maximum(r,1),0)
for h,a in [('hx5','hans'),('tx5','tans')]:
    d=f'{S}/{h}/'; ans=pd.read_csv(f'{S}/{a}/answers.csv'); ans['k']=ans.smiles.map(key); A=ans.set_index('molecule_id')
    R={n:ranks(A.k,d+n) for n in ['variants/submission_V1.csv','variants/submission_V2.csv','variants/submission_CUSTOM.csv','submission_e006_control.csv','submission_before_mass_lead.csv','submission_before_class3.csv','submission.csv']}
    for m in ['negative','positive']:
        ids=A.index[A.ionization_mode==m]; print(f'\n{h} {m} n={len(ids)}')
        base=R['submission_before_mass_lead.csv'][ids]
        for n,r in R.items():
            r=r[ids]; print(f'  {n:35s} MRR={f(r).mean():.4f} top1={int((r==1).sum()):3d} d_vs_merge={f(r).mean()-f(base).mean():+.4f} top1 changes vs merge: gain={int(((r==1)&(base!=1)).sum())} loss={int(((r!=1)&(base==1)).sum())}')
