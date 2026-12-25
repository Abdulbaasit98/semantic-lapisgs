import os; os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "streaming"))  # paths below are relative to results/streaming
import pandas as pd, numpy as np
from scipy.stats import wilcoxon
SC=['truck','train','playroom','drjohnson']; AUTO={'truck':'w8','train':'w2','playroom':'w2','drjohnson':'w2'}
rows=[]
for sc in SC:
  for s in range(3):
    d=pd.concat([pd.read_csv(f'data/stream_data/stream_{sc}_s{s}.csv',dtype={'view':str}),pd.read_csv(f'data/stream_w/stream_{sc}_s{s}_w.csv',dtype={'view':str}),pd.read_csv(f'data/stream_wt/stream_{sc}_s{s}_wt.csv',dtype={'view':str})])
    d=d[(d.variant=='E')&(d.order!='black')&d.metric.isin(['psnr_thing','psnr_whole','psnr_stuff'])]
    for lab,sub in (('all',d),('low',d[d.budget<=0.25])):
      a=sub.groupby(['order','view','metric']).value.mean().reset_index(); a['scene']=sc; a['seed']=s; a['range']=lab; rows.append(a)
A=pd.concat(rows); A.to_csv('autow/wt_auc_per_view.csv',index=False)
M=A.groupby(['range','scene','order','metric']).value.mean().unstack('metric')
ords=['seq','imp','w2','w4','w8','sem','wt2','wt3']
for r in ['all','low']:
  print('=== range',r)
  for sc in SC:
    m=M.loc[(r,sc)]
    print(f'{sc:10s}', ' '.join(f"{o}:{m.loc[o,'psnr_thing']:.2f}/{m.loc[o,'psnr_whole']:.2f}" for o in ords))
# predictions (all range)
m=M.loc['all']; p1=p2=p3=0
for sc in SC:
  mm=m.loc[sc]
  p1+= mm.loc['wt2','psnr_whole']>=mm.loc['imp','psnr_whole']-0.10
  p2+= mm.loc['wt2','psnr_thing']>=mm.loc['w2','psnr_thing']
  dom=lambda o: any((mm.loc[c,'psnr_thing']>mm.loc[o,'psnr_thing']) and (mm.loc[c,'psnr_whole']>mm.loc[o,'psnr_whole']) for c in ['w2','w4','w8','sem','imp'])
  p3+= (not dom('wt2')) or (not dom('wt3'))
  print(sc,'wt2 dominated?',dom('wt2'),'wt3 dominated?',dom('wt3'))
print('P1',p1,'/4  P2',p2,'/4  P3',p3,'/4')
P=A.pivot_table(index=['range','scene','seed','view'],columns=['order','metric'],values='value')
res=[]
for r in ['all','low']:
 for sc in SC:
  for s in range(3):
    p=P.loc[(r,sc,s)]
    for x,y,met in [('wt2','imp','psnr_whole'),('wt2','imp','psnr_thing'),('wt2','w2','psnr_thing'),('wt2','w2','psnr_whole'),('wt2','sem','psnr_whole'),('wt2','seq','psnr_thing'),('wt2','seq','psnr_whole'),('wt3','imp','psnr_thing'),('wt3','sem','psnr_whole'),(AUTO[sc],'seq','psnr_thing')]:
      dl=(p[(x,met)]-p[(y,met)]).dropna(); pv=wilcoxon(dl).pvalue if (dl!=0).any() else 1
      res.append(dict(range=r,cmp=f'{x if x.startswith("wt") else "auto"} vs {y} {met}',mean=dl.mean(),sig=(pv<0.05)*np.sign(dl.mean())))
R=pd.DataFrame(res); R.to_csv('autow/wt_stats.csv',index=False)
print(R.groupby(['range','cmp']).agg(mean=('mean','mean'),better=('sig',lambda s:(s>0).sum()),worse=('sig',lambda s:(s<0).sum())).round(3).to_string())
