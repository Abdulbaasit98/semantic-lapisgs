import os; os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "streaming"))  # paths below are relative to results/streaming
import pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
A=pd.read_csv('autow/wt_auc_per_view.csv'); A=A[A['range']=='all']
M=A.groupby(['scene','order','metric']).value.mean().unstack('metric')
steps=['imp','w2','w4','w8','sem']; auto={'truck':'w8','train':'w2','playroom':'w2','drjohnson':'w2'}
fig,ax=plt.subplots(1,4,figsize=(16,4.2))
for a,sc in zip(ax,['truck','train','playroom','drjohnson']):
  m=M.loc[sc]
  a.plot([m.loc[s,'psnr_whole'] for s in steps],[m.loc[s,'psnr_thing'] for s in steps],'-o',color='#3b6ea8',ms=5,label='constant w (imp → sem)')
  for s in steps: a.annotate({'imp':'imp','sem':'sem'}.get(s,s),(m.loc[s,'psnr_whole'],m.loc[s,'psnr_thing']),textcoords='offset points',xytext=(4,-10),fontsize=8,color='#444')
  a.plot([m.loc[s,'psnr_whole'] for s in ['wt2','wt3']],[m.loc[s,'psnr_thing'] for s in ['wt2','wt3']],'D',color='#2a9d8f',ms=7,label='budget-dependent w(t)')
  for s in ['wt2','wt3']: a.annotate(s,(m.loc[s,'psnr_whole'],m.loc[s,'psnr_thing']),textcoords='offset points',xytext=(4,4),fontsize=8,color='#2a9d8f')
  r=auto[sc]; a.plot(m.loc[r,'psnr_whole'],m.loc[r,'psnr_thing'],'*',color='#d1495b',ms=15,label='auto-w (constant)')
  a.set_title(f'{sc} (model E)',fontsize=10); a.grid(alpha=.3); a.spines[['top','right']].set_visible(False)
  a.set_xlabel('whole-image PSNR AUC (dB)')
ax[0].set_ylabel('object PSNR AUC (dB)'); ax[0].legend(fontsize=8,loc='lower left')
fig.suptitle('w(t) vs constant w: up and to the right is better (mean of 3 seeds, 5–100% budget)',fontsize=11)
fig.tight_layout(); fig.savefig('autow/wt_tradeoff.png',dpi=150)
