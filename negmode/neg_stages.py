import sys, numpy as np, pandas as pd, os
sys.path.insert(0, sys.argv[1]); from score import key, ranks
S=sys.argv[2]; d=S+'/'+sys.argv[3]+'/'
ans=pd.read_csv(S+'/'+sys.argv[4]+'/answers.csv'); ans['k']=ans.smiles.map(key)
A=ans.set_index('molecule_id')
files=['baseline_submission.csv','submission_baseline0465.csv','submission_public0466.csv','variants/submission_V0.csv','variants/submission_V1.csv','variants/submission_V2.csv','variants/submission_V3.csv','variants/submission_V4.csv','variants/submission_CUSTOM.csv','submission_control_V2.csv','submission_e004_control.csv','submission_e006_control.csv','submission_reference.csv','submission_before_class3.csv','submission_before_rr8.csv','submission_before_mass_lead.csv','submission.csv']
neg=A.index[A.ionization_mode=='negative']
for f in files:
    if not os.path.exists(d+f): continue
    r=ranks(A.k,d+f); rr=np.where(r>0,1/np.maximum(r,1),0)
    rn=r[neg]; print(f'{f:35s} neg MRR={rr[r.index.isin(neg)].mean():.4f} top1={int((rn==1).sum())} r2-5={int(((rn>1)&(rn<=5)).sum())}  all={rr.mean():.4f}  mtime={os.path.getmtime(d+f):.0f}')
