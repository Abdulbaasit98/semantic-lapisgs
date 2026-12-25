import os; os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "streaming"))  # paths below are relative to results/streaming
import pandas as pd, numpy as np, json, glob
from scipy.stats import wilcoxon
SC=['truck','train','playroom','drjohnson']; ORD=['seq','imp','w2','w4','w4c','w8','sem']; WV={'imp':1,'w2':2,'w4':4,'w8':8,'sem':np.inf}
rows=[]
for sc in SC:
  for s in range(3):
    b=pd.read_csv(f'data/stream_data/stream_{sc}_s{s}.csv',dtype={'view':str}); w=pd.read_csv(f'data/stream_w/stream_{sc}_s{s}_w.csv',dtype={'view':str})
    d=pd.concat([b,w]); d=d[d.order.isin(ORD)&d.metric.isin(['psnr_thing','psnr_whole','psnr_stuff'])]
    a=d.groupby(['variant','order','view','metric']).value.mean().reset_index(); a['scene']=sc; a['seed']=s; rows.append(a)
A=pd.concat(rows)  # per-view AUC
A.to_csv('autow/auc_per_view.csv',index=False)
M=A.groupby(['scene','variant','order','metric']).value.mean().unstack('metric')
def rule(r): return 'w8' if r<0.5 else 'w4' if r<1.0 else 'w2' if r<1.5 else 'imp'
out=[]
for sc in SC:
  for v in 'AE':
    f=np.mean([json.load(open(p))[v]['thing_share_per_layer'] for p in glob.glob(f'data/stream_w/meta/stream_meta_{sc}_s*_w.json')],0)
    r=(f[2]+f[3])/(f[0]+f[1]); rw=rule(r)
    m=M.loc[(sc,v)]; imp=m.loc['imp']
    ok=[o for o in WV if m.loc[o,'psnr_whole']>=imp['psnr_whole']-0.10]
    orc=max(ok,key=lambda o:m.loc[o,'psnr_thing'])
    steps=['imp','w2','w4','w8','sem']; dist=abs(steps.index(rw)-steps.index(orc))
    out.append(dict(scene=sc,var=v,r=round(r,2),rule=rw,oracle=orc,step=dist,
      obj_gain_rule=m.loc[rw,'psnr_thing']-imp['psnr_thing'],obj_gain_orc=m.loc[orc,'psnr_thing']-imp['psnr_thing'],
      whole_rule_minus_sem=m.loc[rw,'psnr_whole']-m.loc['sem','psnr_whole'],whole_rule_minus_imp=m.loc[rw,'psnr_whole']-imp['psnr_whole'],
      obj_rule_minus_seq=m.loc[rw,'psnr_thing']-m.loc['seq','psnr_thing'],whole_rule_minus_seq=m.loc[rw,'psnr_whole']-m.loc['seq','psnr_whole']))
O=pd.DataFrame(out); pd.set_option('display.width',250)
print(O.round(3).to_string())
for v in 'AE':
  o=O[O['var']==v]
  print(v,'P1 within1:',(o.step<=1).sum(),'/4 | P2 gain ratio:',round(o.obj_gain_rule.sum()/o.obj_gain_orc.sum(),3),'| P3 whole>sem:',(o.whole_rule_minus_sem>0).sum(),'/4')
print('\nMeans per order (dB):'); print((M.round(2)).to_string())
# paired tests per scene-seed over views: rule vs sem (whole), rule vs imp (thing), rule vs seq (thing, whole)
P=A.pivot_table(index=['scene','seed','variant','view'],columns=['order','metric'],values='value')
res=[]
for _,o in O.iterrows():
  for s in range(3):
    p=P.loc[(o.scene,s,o['var'])]
    for (x,y,met) in [(o.rule,'sem','psnr_whole'),(o.rule,'imp','psnr_thing'),(o.rule,'seq','psnr_thing'),(o.rule,'seq','psnr_whole')]:
      dlt=(p[(x,met)]-p[(y,met)]).dropna()
      pv=wilcoxon(dlt).pvalue if (dlt!=0).any() else 1
      res.append(dict(scene=o.scene,var=o['var'],seed=s,cmp=f'{x} vs {y} {met}',mean=dlt.mean(),sig=(pv<0.05)*np.sign(dlt.mean())))
R=pd.DataFrame(res); R.to_csv('autow/autow_stats.csv',index=False)
print(R.groupby(['var','cmp']).agg(mean=('mean','mean'),better=('sig',lambda s:(s>0).sum()),worse=('sig',lambda s:(s<0).sum()),n=('sig','size')).round(3))
O.to_csv('autow/autow_rule_vs_oracle.csv',index=False)
