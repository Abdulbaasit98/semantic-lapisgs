import os; os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "streaming"))  # paths below are relative to results/streaming
import pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
A=pd.read_csv('autow/auc_per_view.csv'); O=pd.read_csv('autow/autow_rule_vs_oracle.csv')
M=A.groupby(['scene','variant','order','metric']).value.mean().unstack('metric')
steps=['imp','w2','w4','w8','sem']; lab={'imp':'imp (w=1)','w2':'w=2','w4':'w=4','w8':'w=8','sem':'sem (w=∞)'}
fig,ax=plt.subplots(2,4,figsize=(15,7))
for i,v in enumerate('EA'):
  for j,sc in enumerate(['truck','train','playroom','drjohnson']):
    a=ax[i,j]; m=M.loc[(sc,v)]
    x=[m.loc[s,'psnr_whole'] for s in steps]; y=[m.loc[s,'psnr_thing'] for s in steps]
    a.plot(x,y,'-o',color='#3b6ea8',ms=5)
    for s,xx,yy in zip(steps,x,y): a.annotate(lab[s],(xx,yy),textcoords='offset points',xytext=(4,-10),fontsize=8,color='#444')
    a.plot(m.loc['seq','psnr_whole'],m.loc['seq','psnr_thing'],'s',color='#999',ms=6); a.annotate('seq (LapisGS order)',(m.loc['seq','psnr_whole'],m.loc['seq','psnr_thing']),textcoords='offset points',xytext=(4,4),fontsize=8,color='#777')
    r=O[(O.scene==sc)&(O['var']==v)].iloc[0]
    a.plot(m.loc[r.rule,'psnr_whole'],m.loc[r.rule,'psnr_thing'],'*',color='#d1495b',ms=16,zorder=5)
    a.set_title(f'{sc}, model {v}  (auto-w → {r.rule})',fontsize=10)
    a.grid(alpha=.3); a.spines[['top','right']].set_visible(False)
    if j==0: a.set_ylabel('object PSNR AUC (dB)')
    if i==1: a.set_xlabel('whole-image PSNR AUC (dB)')
fig.suptitle('Object vs whole-image quality as w grows (mean of 3 seeds); red star = w chosen automatically from object share per layer',fontsize=11)
fig.tight_layout(); fig.savefig('autow/autow_tradeoff.png',dpi=150)
