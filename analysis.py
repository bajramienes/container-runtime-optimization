from pathlib import Path
import pandas as pd,numpy as np,json
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def process(root,mode):
 from run import validate,plan,C
 files=list(root.glob('*/*/complete.json')); expected={(p,s,n):m for p,s,n,m in plan(False)}; frames=[]
 for f in files:
  d=pd.read_csv(f.parent/'decisions.csv'); key=(d.phase.iloc[0],int(d.seed.iloc[0]),d.controller.iloc[0]);m=expected[key]
  assert len(d)==sum(k*C['horizon'] for _,k in m);assert not d.duplicated(['mode','episode','decision']).any()
  for r in d.to_dict('records'):validate(r)
  frames.append(d)
 print(f'Validated completed runs: {len(files)}/{len(expected)}')
 if mode=='status':return
 if len(files)!=len(expected):raise RuntimeError('Full campaign incomplete')
 d=pd.concat(frames,ignore_index=True); assert d.groupby(['phase','seed','mode','episode','decision']).trace_hash.nunique().max()==1
 metrics=['reward','latency_ms','queue_ms','p95_ms','throughput','replicas','active_worker_seconds','failure_rate','cpu_percent','worker_ram_bytes','inference_ms']; out=root/'analysis';out.mkdir(exist_ok=True)
 seeds=d.groupby(['phase','controller','mode','seed'])[metrics].mean().reset_index();seeds.to_csv(out/'seed_metrics.csv',index=False)
 summary=seeds.groupby(['phase','controller','mode'])[metrics].agg(['mean','std','count']);summary.to_csv(out/'summary.csv'); ci=summary.xs('std',axis=1,level=1)/np.sqrt(summary.xs('count',axis=1,level=1))*t.ppf(.975,4);ci.to_csv(out/'ci95_halfwidth.csv')
 (out/'validation_report.json').write_text(json.dumps({'completed_runs':len(files),'decisions':len(d),'status':'passed'},indent=2))
 if mode!='charts':return
 charts=out/'charts';charts.mkdir(exist_ok=True)
 for mode2 in ['test','schedule']:
  for metric in metrics:
   fig,axs=plt.subplots(1,3,figsize=(12,4),layout='constrained')
   for ax,phase in zip(axs,C['phases']):
    x=seeds[(seeds.phase==phase)&(seeds['mode']==mode2)].groupby('controller')[metric];mean=x.mean();err=x.std();ax.bar(range(len(mean)),mean,yerr=err,capsize=2);ax.set_xticks(range(len(mean)),mean.index,rotation=65,ha='right');ax.set_title(phase);ax.set_ylabel(metric)
   fig.savefig(charts/f'{mode2}_{metric}.pdf');plt.close(fig)
