import argparse,csv,json,time,random,hashlib,datetime,platform,sys,math,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
import numpy as np,torch,yaml,requests,docker,psutil
from agents.registry import make_agent
ROOT=Path(__file__).resolve().parent
C=yaml.safe_load((ROOT/'config.yaml').read_text()); PH=list(C['phases']); DRL=list(C['agents']); BASE=['hpa','predictive','threshold','random','fixed1','fixed2','fixed3','fixed4']; SCHED=['fifo_rr','fifo_ll','sjf_rr','sjf_ll']
def now():return datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')
def atomic(p,obj):
 p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2));t.replace(p)
def csvwrite(p,rows):
 if not rows:return
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp')
 with t.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 t.replace(p)
def log(out,msg):
 s=f'[{now()}] {msg}';print(s,flush=True)
 with (out/'console.log').open('a',encoding='utf8') as f:f.write(s+'\n')
def trace(phase,seed,mode,ep,step):
 p=C['phases'][phase]; rng=np.random.default_rng(np.random.SeedSequence([seed,PH.index(phase),{'train':0,'test':1,'schedule':2,'scale':3,'pilot_train':4,'pilot_test':5}[mode],ep,step])); n=max(1,int(rng.poisson(p['requests']*(1.5 if step%4==3 else 1))))
 return [(str(rng.choice(['cpu','io','mixed'],p=p['mix'])),int(rng.choice([1,3,5],p=p['sizes']))) for _ in range(n)]
def components(lat,q,n,fail,prev):return [min(lat/C['latency_ref_ms'],2),min(q/C['queue_ref_ms'],2),n/4,fail,abs(n-prev)/3]
def reward(vals):return -sum(a*b for a,b in zip(C['weights'],vals))
class Cluster:
 def __init__(self):
  self.client=docker.from_env();self.client.ping();self.nodes=[];self.urls=[];self.payload={n:np.random.default_rng(n).bytes(n*1000000) for n in [1,3,5]}
  try:
   for i in range(4):
    c=self.client.containers.run('jss-worker:local',detach=True,ports={'8080/tcp':('127.0.0.1',None)},nano_cpus=int(C['cpu_per_worker']*1e9),mem_limit=C['memory_per_worker'],labels={'jss.experiment':'validated'});self.nodes.append(c)
    for c in self.nodes:
     for _ in range(100):
      try:
       c.reload();u='http://127.0.0.1:'+c.attrs['NetworkSettings']['Ports']['8080/tcp'][0]['HostPort']
       if requests.get(u,timeout=.5).ok:self.urls.append(u);break
      except (requests.RequestException,KeyError,TypeError,IndexError):pass
      time.sleep(.1)
     else:raise RuntimeError('Worker not ready')
  except BaseException:self.close();raise
 def close(self):
  for c in self.nodes:
   try:c.remove(force=True)
   except docker.errors.DockerException:pass
 def stats(self,n):
  a=[]
  for c in self.nodes[:n]:
   s=c.stats(stream=False,one_shot=True);a.append((s['cpu_stats']['cpu_usage']['total_usage'],s['memory_stats'].get('usage',0)))
  return a
 def batch(self,jobs,n,prev,concurrency,policy='fifo_ll'):
  before=self.stats(n);cpu_start=time.perf_counter();stamp=now();start=time.perf_counter(); pending=list(enumerate(jobs)); loads=[0]*n; rr=0; records=[]
  if policy.startswith('sjf'):pending.sort(key=lambda x:x[1][1]*(2 if x[1][0]=='mixed' else 1))
  def call(item,w):
   i,(kind,size)=item; dispatched=time.perf_counter(); ok=False; service=None
   try:
    r=requests.post(self.urls[w]+'/run',data=self.payload[size],headers={'X-Kind':kind},timeout=30);ok=r.ok
    if ok:service=r.json()['service_ms']
   except (requests.RequestException,ValueError,KeyError):pass
   end=time.perf_counter();return dict(job=i,kind=kind,size_mb=size,worker=w,success=int(ok),queue_ms=(dispatched-start)*1000,latency_ms=(end-start)*1000,service_ms=service)
  # one in-flight request per worker; client cap may further restrict parallelism
  with ThreadPoolExecutor(max_workers=min(n,concurrency)) as pool:
   active={}
   while pending or active:
    while pending and len(active)<min(n,concurrency):
     free=[w for w in range(n) if w not in active.values()]
     if policy.endswith('rr'):w=min(free,key=lambda w:(w-rr)%n);rr=(w+1)%n
     else:w=min(free,key=lambda w:loads[w])
     item=pending.pop(0);loads[w]+=item[1][1];active[pool.submit(call,item,w)]=w
    done,_=wait(active,return_when=FIRST_COMPLETED)
    for f in done:records.append(f.result());del active[f]
  wall=time.perf_counter()-start;endstamp=now();after=self.stats(n); cpu=sum(max(0,b[0]-a[0]) for a,b in zip(before,after))/1e9/max(time.perf_counter()-cpu_start,1e-9)/n/C['cpu_per_worker']*100
  lat=[r['latency_ms'] for r in records];q=[r['queue_ms'] for r in records];success=sum(r['success'] for r in records);fail=1-success/len(jobs); vals=components(float(np.mean(lat)),float(np.mean(q)),n,fail,prev)
  row=dict(start_timestamp=stamp,end_timestamp=endstamp,batch_ms=wall*1000,latency_ms=float(np.mean(lat)),median_ms=float(np.median(lat)),p95_ms=float(np.percentile(lat,95)),p99_ms=float(np.percentile(lat,99)),queue_ms=float(np.mean(q)),throughput=success/wall,mb_per_s=sum(r['size_mb']*r['success'] for r in records)/wall,requests=len(jobs),successful=success,failed=len(jobs)-success,failure_rate=fail,replicas=n,previous_workers=prev,active_worker_seconds=n*wall,cpu_percent=cpu,worker_ram_bytes=sum(b[1] for b in after),host_cpu=psutil.cpu_percent(),host_ram=psutil.virtual_memory().percent,**dict(zip(['latency_component','queue_component','resource_component','failure_component','scaling_component'],vals)),reward=reward(vals))
  validate(row);return row,records

def validate(r):
 v=components(float(r['latency_ms']),float(r['queue_ms']),int(r['replicas']),float(r['failure_rate']),int(r['previous_workers'])); assert abs(float(r['reward'])-reward(v))<1e-8;assert int(r['successful'])+int(r['failed'])==int(r['requests']);assert 1<=int(r['replicas'])<=4;assert abs(float(r['throughput'])-int(r['successful'])/(float(r['batch_ms'])/1000))<1e-6

PREDICTIVE_TARGET_SECONDS=1.0
def baseline(name,o,rng,forecast,capacity):
 n=o['replicas'];u=o.get('cpu_percent',0)
 if name=='fixed1':return 1
 if name=='fixed2':return 2
 if name=='fixed3':return 3
 if name=='fixed4':return 4
 if name=='random':return int(rng.integers(1,5))
 if name=='hpa':return n if abs(u/70-1)<=.1 else max(1,min(4,math.ceil(n*u/70)))
 if name=='threshold':return max(1,min(4,n+(1 if u>80 else -1 if u<30 else 0)))
 if name=='predictive':return max(1,min(4,math.ceil(forecast/(capacity*PREDICTIVE_TARGET_SECONDS)))) # one-second target batch duration
 raise ValueError(f'Unknown baseline: {name}')

def plan(pilot):
 for phase in PH:
  for seed in ([5] if pilot else C['seeds']):
   names=DRL+BASE;random.Random(seed+PH.index(phase)).shuffle(names)
   for name in names:yield phase,seed,name,[(m,min(5,C['phases'][phase][m]) if pilot else C['phases'][phase][m]) for m in (['train','test'] if name in DRL else ['test'])]
   if not pilot:
    for name in SCHED:yield phase,seed,name,[('schedule',[25,50,75][PH.index(phase)])]

def campaign(c,out,pilot,capacity):
 tasks=list(plan(pilot));total=sum(k*C['horizon'] for _,_,_,m in tasks for _,k in m);completed=0;t0=time.monotonic();new=0
 for phase,seed,name,modes in tasks:
  folder=out/phase/f'{name}_{seed}';done=folder/'complete.json'; count=sum(k*C['horizon'] for _,k in modes)
  if done.exists():completed+=count;log(out,f'SKIP completed {phase}/{name}/{seed}');continue
  torch.manual_seed(seed);np.random.seed(seed);agent=make_agent(name,C['agents'][name]) if name in DRL else None;rows=[];jobsrows=[];episodes=[];runstart=now();rt=time.monotonic();rng=np.random.default_rng(seed)
  for mode,k in modes:
   if agent:agent.set_training(mode=='train')
   for ep in range(k):
    n=int(name[-1]) if name in ['fixed1','fixed2','fixed3','fixed4'] else (4 if name in SCHED else 1);o=dict(replicas=n,latency_ms=0,requests=0,cpu_percent=0);forecast=C['phases'][phase]['requests'];er=[]
    if agent:agent.reset(seed*100000+ep)
    for step in range(C['horizon']):
     tm='pilot_'+mode if pilot else mode; jobs=trace(phase,seed,tm,ep,step);t=time.perf_counter()
     if agent:
      with torch.set_grad_enabled(mode=='train'):a=agent.predict(o)
      target=int(a)
     elif name in SCHED:target=4
     else:target=baseline(name,o,rng,forecast,capacity[phase]);a=str(target)
     infer=(time.perf_counter()-t)*1000;r,jr=c.batch(jobs,target,n,C['phases'][phase]['concurrency'],name if name in SCHED else 'fifo_ll');ident=dict(phase=phase,seed=seed,controller=name,mode=mode,episode=ep,decision=step);r.update(ident,action=str(target),inference_ms=infer,trace_hash=hashlib.sha256(repr(jobs).encode()).hexdigest());rows.append(r);er.append(r);jobsrows.extend(dict(ident,**j) for j in jr)
     if agent and mode=='train':agent.update(o,a,r['reward'],r,step==C['horizon']-1)
     o=r;n=target;forecast=.4*len(jobs)+.6*forecast;completed+=1;new+=1
    episodes.append(dict(phase=phase,seed=seed,controller=name,mode=mode,episode=ep,start_timestamp=er[0]['start_timestamp'],end_timestamp=er[-1]['end_timestamp'],reward=float(np.mean([r['reward'] for r in er])),latency_ms=float(np.mean([r['latency_ms'] for r in er]))))
    elapsed=time.monotonic()-t0;eta=elapsed/max(new,1)*(total-completed);log(out,f'{phase} {name} seed={seed} {mode} episode={ep+1}/{k} | {completed}/{total} ({100*completed/total:.2f}%) | elapsed={elapsed/3600:.2f}h ETA={eta/3600:.2f}h finish={(datetime.datetime.now().astimezone()+datetime.timedelta(seconds=eta)).isoformat(timespec="seconds")}')
   if agent and mode=='train':folder.mkdir(parents=True,exist_ok=True);agent.save(folder/'model.pt')
  csvwrite(folder/'decisions.csv',rows);csvwrite(folder/'jobs.csv',jobsrows);csvwrite(folder/'episodes.csv',episodes);csvwrite(folder/'execution_log.csv',[dict(start_timestamp=runstart,end_timestamp=now(),duration_seconds=time.monotonic()-rt,decisions=count)]);atomic(done,dict(decisions=count));atomic(out/'progress.json',dict(completed=completed,total=total));log(out,f'DONE {folder}')

def main():
 ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['preflight','scaling','pilot','full','audit','analyze','charts','status']);ap.add_argument('--out',default='runs');ap.add_argument('--resume',action='store_true');a=ap.parse_args();root=Path(a.out);out=root/a.mode;out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
 if a.mode in ['audit','analyze','charts','status']:
  from analysis import process;process(root/'full',a.mode);return
 log(out,f'START {a.mode}');manifest=dict(config=C,python=sys.version,platform=platform.platform(),cpu_count=os.cpu_count(),ram=psutil.virtual_memory().total,source={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ROOT.rglob('*.py')) if '.venv' not in p.parts});mp=out/'manifest.json'
 if mp.exists() and json.loads(mp.read_text())!=manifest:raise RuntimeError('Manifest changed; use a new output directory')
 atomic(mp,manifest);c=Cluster()
 try:
  if a.mode=='preflight':
   for n in range(1,5):r,_=c.batch([('cpu',1),('io',3),('mixed',5)],n,1,4);assert r['failed']==0
   log(out,'PASS live preflight')
  elif a.mode=='scaling':
   rows=[]
   for phase in PH:
    for rep in range(5):
     jobs=trace(phase,rep,'scale',0,0);order=list(range(1,5));random.Random(rep).shuffle(order)
     for n in order:
      r,_=c.batch(jobs,n,n,16);rows.append(dict(phase=phase,repetition=rep,**r));log(out,f'scaling {phase} rep={rep+1} workers={n} throughput={r["throughput"]:.2f}')
   csvwrite(out/'scaling.csv',rows);atomic(out/'capacity.json',{p:max(1,float(np.median([r['throughput'] for r in rows if r['phase']==p and r['replicas']==1]))*0.5) for p in PH})
  else:
   cap=root/'scaling'/'capacity.json'
   if not cap.exists():raise RuntimeError('Run scaling first')
   campaign(c,out,a.mode=='pilot',json.loads(cap.read_text()))
 except BaseException as e:log(out,f'ERROR {type(e).__name__}: {e}');raise
 finally:c.close();log(out,'END')
if __name__=='__main__':main()
