import os; os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "streaming"))  # paths below are relative to results/streaming
import pandas as pd, numpy as np
from scipy.stats import wilcoxon
SC=['truck','train','playroom','drjohnson']
rows=[]
for sc in SC:
  for s in range(3):
    d=pd.concat([pd.read_csv(f,dtype={'view':str}) for f in [f'data/stream_data/stream_{sc}_s{s}.csv',f'data/stream_w/stream_{sc}_s{s}_w.csv',f'data/stream_wt/stream_{sc}_s{s}_wt.csv']])
    d=d[(d.order!='black')&(d.budget<=0.5)&d.metric.isin(['psnr_thing','lpips_thing','psnr_whole','psnr_stuff'])]; d['sc']=sc; d['s']=s; d['m']=d.variant+'-'+d.order; rows.append(d)
D=pd.concat(rows)
pv=D.groupby(['sc','s','view','m','metric']).value.mean().unstack(['m','metric'])
run=pv.groupby(level=[0,1]).mean(); sc_mean=run.groupby(level=0).mean()
W={'1':'imp','2':'w2','4':'w4','8':'w8','inf':'sem'}
def choose(v,train,floor):
  best=None
  for k,o in W.items():
    m=f'{v}-{o}'
    if all(sc_mean.loc[t,(m,'psnr_whole')]>=sc_mean.loc[t,('A-seq','psnr_whole')]+floor for t in train):
      sc_=np.mean([sc_mean.loc[t,(m,'psnr_thing')] for t in train])
      if best is None or sc_>best[1]: best=(o,sc_)
  return best[0] if best else None
for v in 'AE':
  for floor in [0.0,0.5,1.0]:
    pick={sc:choose(v,[t for t in SC if t!=sc],floor) for sc in SC}
    if None in pick.values(): print(f'=== {v}, floor whole>=LapisGS+{floor}: no w satisfies the floor for {[k for k,x in pick.items() if x is None]}'); continue
    res=[]
    for sc in SC:
      m=f'{v}-{pick[sc]}'
      for s in range(3):
        g=pv.loc[(sc,s)]
        for ref in ['A-seq','A-sem','E-sem']:
          for met in ['psnr_thing','lpips_thing','psnr_whole','psnr_stuff']:
            dl=(g[(m,met)]-g[(ref,met)]).dropna(); sg=-1 if 'lpips' in met else 1
            p=wilcoxon(dl).pvalue if (dl!=0).any() else 1
            res.append(dict(ref=ref,met=met,d=dl.mean(),b=int(p<.05 and dl.mean()*sg>0),w=int(p<.05 and dl.mean()*sg<0)))
    R=pd.DataFrame(res).groupby(['ref','met']).agg(d=('d','mean'),b=('b','sum'),w=('w','sum')).unstack('met')
    a={met:np.mean([run.loc[(sc,s),(f'{v}-{pick[sc]}',met)] for sc in SC for s in range(3)]) for met in ['psnr_thing','lpips_thing','psnr_whole','psnr_stuff']}
    print(f'=== {v}, floor whole>=LapisGS+{floor}: picks {pick}')
    print(f"   5-50 abs: obj {a['psnr_thing']:.2f} objLPIPS {a['lpips_thing']:.3f} whole {a['psnr_whole']:.2f} bg {a['psnr_stuff']:.2f}")
    for ref in ['A-seq','A-sem','E-sem']:
      r=R.loc[ref]; print('   vs',ref,' | '.join(f"{met} {r[('d',met)]:+.2f} ({r[('b',met)]}/{r[('w',met)]})" for met in ['psnr_thing','lpips_thing','psnr_whole','psnr_stuff']))
