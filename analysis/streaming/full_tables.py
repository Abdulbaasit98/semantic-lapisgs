import os; os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "streaming"))  # paths below are relative to results/streaming
import pandas as pd, numpy as np
from scipy.stats import wilcoxon, t as tdist
AUTO={'truck':'w8','train':'w2','playroom':'w2','drjohnson':'w2'}
rows=[]
for sc in AUTO:
  for s in range(3):
    d=pd.concat([pd.read_csv(f'{f}',dtype={'view':str}) for f in [f'data/stream_data/stream_{sc}_s{s}.csv',f'data/stream_w/stream_{sc}_s{s}_w.csv',f'data/stream_wt/stream_{sc}_s{s}_wt.csv']])
    d=d[(d.order!='black')&(d.order!='w4c')]; d['scene']=sc; d['seed']=s; d['method']=d.variant+'-'+d.order
    e=d[(d.variant=='E')&(d.order==AUTO[sc])].copy(); e['method']='E-auto'; rows+=[d,e]
D=pd.concat(rows)
ORDER=['A-seq','A-imp','A-sem','A-w2','A-w4','A-w8','E-seq','E-imp','E-sem','E-w2','E-w4','E-w8','E-auto','E-wt2','E-wt3']
METS=['psnr_thing','lpips_thing','psnr_whole','lpips_whole','psnr_stuff','lpips_stuff']
NICE={'psnr_thing':'Object PSNR (dB)','lpips_thing':'Object LPIPS','psnr_whole':'Whole PSNR (dB)','lpips_whole':'Whole LPIPS','psnr_stuff':'Background PSNR (dB)','lpips_stuff':'Background LPIPS'}
RANGES={'25% (L0 volume)':D[D.budget==0.25],'50% (L0+L1 volume)':D[D.budget==0.5],'AUC 5-100%':D,'Low 5-25%':D[D.budget<=0.25]}
PV={k:v.groupby(['scene','seed','method','view','metric']).value.mean().unstack('metric')[METS] for k,v in RANGES.items()}
def runmeans(k,m): return PV[k].xs(m,level='method').groupby(level=[0,1]).mean()
# Per run
per=[]
for k in RANGES:
  for m in ORDER:
    r=runmeans(k,m).reset_index(); r['range']=k; r['method']=m; per.append(r)
P=pd.concat(per).rename(columns=NICE); P['run']=P.scene+' s'+P.seed.astype(str)
P=P[['range','scene','seed','run','method']+list(NICE.values())]
# per-run tests vs A-seq
def rb(x):  # matched-pairs rank-biserial
  x=x[x!=0]; 
  if len(x)==0: return 0.0
  r=pd.Series(np.abs(x)).rank().values; return (r[x>0].sum()-r[x<0].sum())/r.sum()
def tests(a,b,label):
  out=[]
  for k in RANGES:
    A=PV[k].xs(a,level='method'); B=PV[k].xs(b,level='method')
    for met in METS:
      sgn=-1 if 'lpips' in met else 1
      dl=(A[met]-B[met]); runs=[]
      for (sc,s),g in dl.groupby(level=[0,1]):
        g=g.dropna().values; p=wilcoxon(g).pvalue if (g!=0).any() else 1.0
        runs.append(dict(range=k,comparison=label,metric=NICE[met],scene=sc,seed=s,run=f'{sc} s{s}',n_views=len(g),mean_diff=g.mean(),median_diff=np.median(g),
          views_better_pct=100*np.mean(g*sgn>0),wilcoxon_p=p,rank_biserial=rb(g)*sgn,
          verdict='better' if p<0.05 and g.mean()*sgn>0 else ('worse' if p<0.05 else 'n.s.')))
      out+=runs
  return out
CMP=[(m,'A-seq',f'{m} vs A-seq (LapisGS)') for m in ORDER if m!='A-seq']+[
 ('A-sem','A-imp','A-sem vs A-imp (semantic gain over importance, model A)'),
 ('E-sem','E-imp','E-sem vs E-imp (semantic gain over importance, model E)'),
 ('E-sem','A-sem','E-sem vs A-sem (model E vs A, same order)'),
 ('E-imp','A-imp','E-imp vs A-imp (model E vs A, same order)'),
 ('E-seq','A-seq','E-seq vs A-seq (model E vs A, LapisGS order)'),
 ('E-auto','E-sem','E-auto vs E-sem (auto-w vs full semantic)'),
 ('E-auto','E-imp','E-auto vs E-imp'),
 ('E-wt2','E-w2','E-wt2 vs E-w2 (w(t) vs constant w)'),
 ('E-wt3','E-w4','E-wt3 vs E-w4 (w(t) vs constant w)')]
T=pd.DataFrame(sum((tests(a,b,l) for a,b,l in CMP),[]))
# pooled over 12 runs
pool=[]
for (k,c,met),g in T.groupby(['range','comparison','metric'],sort=False):
  x=g.mean_diff.values; n=len(x); m=x.mean(); sd=x.std(ddof=1); h=tdist.ppf(.975,n-1)*sd/np.sqrt(n)
  sgn=-1 if 'LPIPS' in met else 1
  p=wilcoxon(x).pvalue if (x!=0).any() else 1.0
  pool.append(dict(range=k,comparison=c,metric=met,runs=n,mean_diff=m,sd=sd,ci95_low=m-h,ci95_high=m+h,min=x.min(),max=x.max(),
    runs_sig_better=(g.verdict=='better').sum(),runs_sig_worse=(g.verdict=='worse').sum(),runs_ns=(g.verdict=='n.s.').sum(),
    wilcoxon_p_over_runs=p,mean_rank_biserial=g.rank_biserial.mean(),
    conclusion=('better' if (g.verdict=='better').sum()>=9 and (g.verdict=='worse').sum()==0 else 'worse' if (g.verdict=='worse').sum()>=9 and (g.verdict=='better').sum()==0 else 'mixed / no clear difference')))
PO=pd.DataFrame(pool)
# summary absolute means
S=[]
for k in RANGES:
  for m in ORDER:
    r=runmeans(k,m); row={'range':k,'method':m}
    for met in METS: row[NICE[met]]=r[met].mean(); row[NICE[met]+' SD (runs)']=r[met].std(ddof=1)
    S.append(row)
S=pd.DataFrame(S)
M=pd.DataFrame([
 ['A','Model','Plain LapisGS layers: Gaussians sorted by LightGaussian importance I, split into 4 equal layers (L0 res/8 ... L3 res/1).'],
 ['E','Model','Semantic layer assignment: score I x w, w = 0.5 for object (thing) Gaussians, 1 for background; same layer sizes.'],
 ['seq','Order','LapisGS order: L0 complete, then L1, L2, L3.'],
 ['imp','Order','Base first: top 10% (by I) of EVERY layer, then the rest in layer order.'],
 ['sem','Order','Same base, then all remaining object Gaussians, then background.'],
 ['w2 / w4 / w8','Order','Between imp (w=1) and sem (w=inf): after the base, an object Gaussian is sent w times earlier than in imp.'],
 ['auto','Order','w chosen automatically from object share per layer (pre-registered rule): truck w8, train/playroom/drjohnson w2 (model E only).'],
 ['wt2 / wt3','Order','Budget-dependent w(t) = t^(1-p), p=2/3: most important objects very early, priority decays to 1 (model E only).'],
 ['A-seq','Baseline','Plain LapisGS = reference for all "vs A-seq" statistics.'],
 ['Runs','Data','4 scenes (truck, train, playroom, drjohnson) x 3 seeds = 12 runs; metrics per test view, display resolution, object/background masks from Mask2Former ADE20K.'],
 ['Ranges','Data','25% and 50% = data volume of first one / two layers; AUC = mean over budgets 5..100%; Low = mean over 5..25%.'],
 ['Statistics','Method','Per run: paired Wilcoxon signed-rank over test views (p<0.05), rank-biserial effect size (positive = better, LPIPS sign flipped). Pooled: mean, SD and t-based 95% CI of the 12 run differences, and Wilcoxon over the 12 runs (smallest possible p about 0.0005).'],
 ['LPIPS','Note','Lower is better. "mean_diff" is method minus reference; for LPIPS a negative value is an improvement.'],
 ['Limits','Note','Byte cost of LapisGS opacity updates not counted; "low network" = small data budget, not a real network trace; w(t) and auto run on model E only.']],columns=['Name','Kind','Meaning'])
with pd.ExcelWriter('tables/streaming_results_all_methods.xlsx',engine='openpyxl') as W:
  M.to_excel(W,'Methods',index=False); S.round(4).to_excel(W,'Summary means',index=False)
  PO.round(5).to_excel(W,'Statistics pooled',index=False); P.round(4).to_excel(W,'Per run values',index=False)
  T.round(5).to_excel(W,'Per run tests',index=False)
print(len(M),len(S),len(PO),len(P),len(T))
x=PO[(PO.range=='25% (L0 volume)')&PO.comparison.str.startswith('A-sem vs A-seq')]; print(x[['metric','mean_diff','ci95_low','ci95_high','runs_sig_better','runs_sig_worse','wilcoxon_p_over_runs']].round(4).to_string())
