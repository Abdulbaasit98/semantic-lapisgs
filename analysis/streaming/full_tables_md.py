import os; os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "streaming"))  # paths below are relative to results/streaming
import pandas as pd, numpy as np
X='tables/streaming_results_all_methods.xlsx'
M=pd.read_excel(X,'Methods'); S=pd.read_excel(X,'Summary means'); PO=pd.read_excel(X,'Statistics pooled'); P=pd.read_excel(X,'Per run values'); T=pd.read_excel(X,'Per run tests')
mets=['Object PSNR (dB)','Object LPIPS','Whole PSNR (dB)','Whole LPIPS','Background PSNR (dB)','Background LPIPS']
short={'Object PSNR (dB)':'Obj PSNR','Object LPIPS':'Obj LPIPS','Whole PSNR (dB)':'Whole PSNR','Whole LPIPS':'Whole LPIPS','Background PSNR (dB)':'Bg PSNR','Background LPIPS':'Bg LPIPS'}
R=['25% (L0 volume)','50% (L0+L1 volume)','AUC 5-100%','Low 5-25%']
def f(v,lp): return f'{v:.3f}' if lp else f'{v:.2f}'
def pfmt(p): return '<0.001' if p<0.001 else f'{p:.3f}'
L=['# Streaming order experiment — full results, all methods, 12 runs','',
 'Data: 4 scenes (truck, train, playroom, drjohnson) × 3 seeds = 12 runs. Metrics per test view at display resolution; object/background masks from Mask2Former (ADE20K thing/stuff). PSNR higher is better, **LPIPS lower is better**. Reference for all differences: **A-seq = plain LapisGS**. Generated 2026-12-21.','',
 '## 1. Methods','','| Name | Kind | Meaning |','|---|---|---|']
L+=[f'| {r.Name} | {r.Kind} | {r.Meaning} |' for r in M.itertuples()]
L+=['','## 2. Mean values over 12 runs (± SD between runs)','']
for r in R:
  L+=[f'### {r}','','| Method | '+' | '.join(short[m] for m in mets)+' |','|---|'+'---|'*len(mets)]
  for x in S[S.range==r].itertuples(index=False):
    d=x._asdict() if hasattr(x,'_asdict') else None
  for _,x in S[S.range==r].iterrows():
    L.append(f"| {x.method} | "+' | '.join(f"{f(x[m],'LPIPS' in m)} ± {f(x[m+' SD (runs)'],'LPIPS' in m)}" for m in mets)+' |')
  L.append('')
L+=['## 3. Statistics vs plain LapisGS (A-seq) and key comparisons','',
 'Each cell: mean difference (method − reference) over 12 runs, [95% CI], and **runs significantly better / worse** (paired Wilcoxon over test views, p<0.05). For LPIPS a negative difference is an improvement and counts as "better". Wilcoxon over the 12 run differences: p = 0.0005 whenever all 12 runs move the same way.','']
for r in R:
  L+=[f'### {r}','','| Comparison | '+' | '.join(short[m] for m in mets)+' | Verdict (all 6) |','|---|'+'---|'*len(mets)+'---|']
  sub=PO[PO.range==r]
  for c in sub.comparison.drop_duplicates():
    g=sub[sub.comparison==c].set_index('metric'); cells=[]
    for m in mets:
      y=g.loc[m]; lp='LPIPS' in m
      cells.append(f"{y.mean_diff:+.{3 if lp else 2}f} [{y.ci95_low:+.{3 if lp else 2}f}, {y.ci95_high:+.{3 if lp else 2}f}] ({int(y.runs_sig_better)}/{int(y.runs_sig_worse)})")
    worse=int(g.runs_sig_worse.sum()); better=int(g.runs_sig_better.sum())
    L.append(f'| {c} | '+' | '.join(cells)+f' | {better} better / {worse} worse of 72 |')
  L.append('')
L+=['## 4. Pooled test details (12 runs)','','| Range | Comparison | Metric | Mean Δ | SD | Min | Max | Better | Worse | n.s. | Wilcoxon p (runs) | Mean rank-biserial | Conclusion |','|---|---|---|---|---|---|---|---|---|---|---|---|---|']
for y in PO.itertuples():
  lp='LPIPS' in y.metric; d=3 if lp else 2
  L.append(f'| {y.range} | {y.comparison} | {y.metric} | {y.mean_diff:+.{d}f} | {y.sd:.{d}f} | {y.min:+.{d}f} | {y.max:+.{d}f} | {y.runs_sig_better} | {y.runs_sig_worse} | {y.runs_ns} | {pfmt(y.wilcoxon_p_over_runs)} | {y.mean_rank_biserial:+.2f} | {y.conclusion} |')
L+=['','## 5. Per-run values (every run, every method)','']
for r in R[:3]:
  L+=[f'### {r}','','| Run | Method | '+' | '.join(short[m] for m in mets)+' |','|---|---|'+'---|'*len(mets)]
  for _,x in P[P.range==r].iterrows():
    L.append(f'| {x.run} | {x.method} | '+' | '.join(f(x[m],'LPIPS' in m) for m in mets)+' |')
  L.append('')
L+=['## 6. Per-run tests of the main methods vs plain LapisGS','','Δ = mean over test views; p = paired Wilcoxon over views; r = rank-biserial (positive = better).','']
main=['A-sem vs A-seq (LapisGS)','E-sem vs A-seq (LapisGS)','E-auto vs A-seq (LapisGS)','E-wt2 vs A-seq (LapisGS)','A-imp vs A-seq (LapisGS)']
for r in ['25% (L0 volume)','AUC 5-100%']:
  for m in ['Object PSNR (dB)','Whole PSNR (dB)','Background PSNR (dB)']:
    L+=[f'### {r} — {m}','','| Run | '+' | '.join(c.split(' vs')[0] for c in main)+' |','|---|'+'---|'*len(main)]
    sub=T[(T.range==r)&(T.metric==m)]
    for run in sub.run.drop_duplicates():
      cells=[]
      for c in main:
        y=sub[(sub.comparison==c)&(sub.run==run)].iloc[0]
        cells.append(f"{y.mean_diff:+.2f} (p {pfmt(y.wilcoxon_p)}, r {y.rank_biserial:+.2f}) {'✔' if y.verdict=='better' else '✘' if y.verdict=='worse' else '·'}")
      L.append(f'| {run} | '+' | '.join(cells)+' |')
    L.append('')
L+=['✔ significantly better, ✘ significantly worse, · not significant (p ≥ 0.05).','','Limits: byte cost of LapisGS opacity updates is not counted; "low network" means a small data budget, not a real network trace; auto-w and w(t) were run on model E only.']
open('tables/streaming_results_full.md','w').write('\n'.join(L)); print(len(L),'lines')
