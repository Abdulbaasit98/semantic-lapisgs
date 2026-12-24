import os; os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "streaming"))  # paths below are relative to results/streaming
import pandas as pd, numpy as np
from scipy.stats import wilcoxon, t as tdist
SC=['truck','train','playroom','drjohnson']; LOSO={'truck':'w8','train':'w8','playroom':'sem','drjohnson':'w8'}
METS=['psnr_thing','lpips_thing','psnr_whole','lpips_whole','psnr_stuff','lpips_stuff']
NM={'psnr_thing':'Obj PSNR','lpips_thing':'Obj LPIPS','psnr_whole':'Whole PSNR','lpips_whole':'Whole LPIPS','psnr_stuff':'Bg PSNR','lpips_stuff':'Bg LPIPS'}
ST={'L0':0.25,'L1':0.5,'L2':0.75,'L3':1.0}
rows=[]
for sc in SC:
  for s in range(3):
    st=pd.concat([pd.read_csv(f,dtype={'view':str}) for f in [f'data/stream_data/stream_{sc}_s{s}.csv',f'data/stream_w/stream_{sc}_s{s}_w.csv']])
    st=st[st.budget.isin(ST.values())]; st['m']=st.variant+'-'+st.order
    e=st[(st.variant=='E')&(st.order==LOSO[sc])].copy(); e['m']='SALS (E + auto-w)'
    a=st[(st.variant=='A')&(st.order=='sem')].copy(); a['m']='A + semantic order'
    st=pd.concat([e,a]); st['stage']=st.budget.map({v:k for k,v in ST.items()}); st['view']=st.view.str.lstrip('0')
    pv=pd.read_csv(f'../per_view/per_view_{sc}_s{s}.csv',dtype={'view':str}); pv['view']=pv.view.str.lstrip('0')
    pv['m']=pv.variant.map({'A':'LapisGS (A, layer by layer)','E':'E, layer by layer'}); pv=pv.rename(columns={'layer':'stage'})
    x=pd.concat([st[['m','stage','view','metric','value']],pv[['m','stage','view','metric','value']]]); x['scene']=sc; x['seed']=s; rows.append(x)
D=pd.concat(rows); D=D[D.metric.isin(METS)]
P=D.pivot_table(index=['stage','scene','seed','view'],columns=['m','metric'],values='value')
REF='LapisGS (A, layer by layer)'; MS=[REF,'E, layer by layer','SALS (E + auto-w)','A + semantic order']
L=['# Layer-by-layer comparison with LapisGS — 4 scenes × 3 seeds (absolute values and statistics)','',
'After each layer\'s data volume (L0 = 25%, L1 = 50%, L2 = 75%, L3 = 100% of the Gaussians), the viewer sees: **LapisGS** = the real trained stage model of model A (L0, L0+L1, ...); **E, layer by layer** = the same for the semantic model E; **SALS** = model E, final model sent in the semantic order with automatic w (truck/train/drjohnson w = 8, playroom w = ∞) and cut at the same data volume; **A + semantic order** = model A in the semantic order. At L3 every method has received all Gaussians. 33 test views per run; PSNR in dB, LPIPS lower is better. Statistics: paired Wilcoxon over test views per run (p < 0.05), counted as runs better/worse of 12; 95% CI over the 12 run means.','']
# overview
L+=['## 1. Overview: mean of 12 runs (difference vs LapisGS, runs better/worse)','']
for stg in ST:
  L+=[f'### After {stg} ({int(ST[stg]*100)}% of the data)','','| Method | '+' | '.join(NM[m] for m in METS)+' |','|---|'+'---|'*6]
  for m in MS:
    cells=[]
    for met in METS:
      lp='lpips' in met; dd=3 if lp else 2; sg=-1 if lp else 1
      x=P.loc[stg][(m,met)]; rm=x.groupby(level=[0,1]).mean(); v=f'{rm.mean():.{dd}f}'
      if m!=REF:
        dl=x-P.loc[stg][(REF,met)]; dr=dl.groupby(level=[0,1]).mean(); b=w=0
        for k,g in dl.groupby(level=[0,1]):
          g=g.dropna()
          if (g!=0).any() and wilcoxon(g).pvalue<0.05: b+=g.mean()*sg>0; w+=g.mean()*sg<0
        h=tdist.ppf(.975,11)*dr.std(ddof=1)/np.sqrt(12)
        v+=f' ({dr.mean():+.{dd}f} [{dr.mean()-h:+.{dd}f}, {dr.mean()+h:+.{dd}f}], {b}/{w})'
      cells.append(v)
    L.append(f'| {m} | '+' | '.join(cells)+' |')
  L.append('')
# per scene means
L+=['## 2. Per scene (mean of 3 seeds)','']
for met in ['psnr_thing','lpips_thing','psnr_whole','psnr_stuff']:
  lp='lpips' in met; dd=3 if lp else 2
  L+=[f'### {NM[met]}','','| Scene | Method | L0 (25%) | L1 (50%) | L2 (75%) | L3 (100%) |','|---|---|---|---|---|---|']
  for sc in SC:
    for m in MS:
      vals=[P.loc[(stg,sc)][(m,met)].groupby(level=0).mean().mean() for stg in ST]
      L.append(f'| {sc} | {m} | '+' | '.join(f'{v:.{dd}f}' for v in vals)+' |')
  L.append('')
# per run absolute
L+=['## 3. Every run (absolute values)','']
for stg in ST:
  L+=[f'### After {stg} ({int(ST[stg]*100)}%)','','| Run | Method | '+' | '.join(NM[m] for m in METS)+' |','|---|---|'+'---|'*6]
  for sc in SC:
    for s in range(3):
      for m in MS:
        g=P.loc[(stg,sc,s)]
        L.append(f'| {sc} s{s} | {m} | '+' | '.join(f"{g[(m,met)].mean():.{3 if 'lpips' in met else 2}f}" for met in METS)+' |')
  L.append('')
# per run tests for SALS and A+sem vs LapisGS
L+=['## 4. Per-run tests vs LapisGS (Δ, p, verdict)','','✔ significantly better, ✘ significantly worse, · not significant.','']
for m in ['SALS (E + auto-w)','A + semantic order','E, layer by layer']:
  for met in ['psnr_thing','lpips_thing','psnr_whole','psnr_stuff']:
    lp='lpips' in met; sg=-1 if lp else 1; dd=3 if lp else 2
    L+=[f'### {m} — {NM[met]}','','| Run | L0 | L1 | L2 | L3 |','|---|---|---|---|---|']
    for sc in SC:
      for s in range(3):
        cells=[]
        for stg in ST:
          g=P.loc[(stg,sc,s)]; dl=(g[(m,met)]-g[(REF,met)]).dropna()
          p=wilcoxon(dl).pvalue if (dl!=0).any() else 1
          mark='✔' if p<.05 and dl.mean()*sg>0 else ('✘' if p<.05 else '·')
          cells.append(f"{dl.mean():+.{dd}f} (p {'<0.001' if p<0.001 else f'{p:.3f}'}) {mark}")
        L.append(f'| {sc} s{s} | '+' | '.join(cells)+' |')
    L.append('')
L+=['Notes: SSIM is not available for the streamed orders, so it is left out. Opacity-update bytes of LapisGS are not counted, which favours LapisGS. At L3 SALS and E layer by layer are the same final model E, and A + semantic order equals LapisGS L3.']
open('tables/layer_by_layer_vs_lapisgs.md','w').write('\n'.join(L)); print(len(L))
print('\n'.join(L[4:40]))
