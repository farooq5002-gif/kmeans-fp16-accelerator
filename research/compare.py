"""Strict comparison. No tolerance for numeric differences. Output CSV scopes are explicit."""
import sys,csv,json,re,itertools,collections,math
from pathlib import Path
from decimal import Decimal
from run import FULL,check_sources,sha
import numpy as np
POL='none ties one_step two_steps all'.split()
DS=dict(iris=150,wine_data=178,overlap=256)
MOD='fp16 acc32 exact fp32 fixed q64 qsafe qbound'.split()
B='raw B4 B8 B16 B32'.split()
PEAK=[8,128,1024,8192,32768]
KEYS={
 'baseline':'mode','cancellation':'mode first second third','permutations':'x0 y0 x1 y1 x2 y2',
 'runs':'dataset seed order mode','scale':'dataset seed scale','summary':'dataset mode','widths':'dataset',
 'range_trials':'dataset seed scale mode','range_order':'dataset seed shuffle mode','range_summary':'dataset scale',
 'outlier':'peak mode','mixtures':'seed mode','mixtures_summary':'mode','ties':'case','ties_new':'case',
 'review_trials':'seed policy','real_trials':'dataset seed mode'}
COUNTS=[3,18,327,2400,120,24,3,420,810,21,10,1000,5,205,205,7000,1000]
def dump(p,header,rows):
 with p.open('w',encoding='utf8',newline='') as f:
  writer=csv.writer(f);writer.writerow(header.split());writer.writerows(rows)
def read(p):
 with p.open(newline='',encoding='utf-8-sig') as f:
  rd=csv.DictReader(f);rows=list(rd)
  assert len(set(rd.fieldnames))==len(rd.fieldnames) and all(None not in x and None not in x.values() for x in rows)
  return rd.fieldnames,rows
def value(k,s):
 if k in ('mode','policy','dataset','case','reference','labels'):return s
 n=Decimal(s)
 if not n.is_finite():raise ValueError(s)
 return n
def compare(a,b,key):
 ha,ra=read(a);hb,rb=read(b)
 def keys(rows):return [tuple(value(k,x[k]) for k in key) for x in rows]
 ka,kb=keys(ra),keys(rb)
 da=len(ka)-len(set(ka));db=len(kb)-len(set(kb))
 l=dict(zip(ka,ra));r=dict(zip(kb,rb))
 missing=l.keys()-r.keys();extra=r.keys()-l.keys()
 issues=[];nums=0;numeric=0;strings=0;form=0
 for t in dict.fromkeys(ka+kb):
  if t not in l or t not in r:
   issues.append((str(t),'row','present' if t in l else 'absent','present' if t in r else 'absent'));continue
  for k in ha:
   if k not in hb:continue
   u,v=l[t][k],r[t][k];x,y=value(k,u),value(k,v)
   nums+=isinstance(x,Decimal)
   if x!=y:
    numeric+=isinstance(x,Decimal);strings+=isinstance(x,str)
    issues.append((str(t),k,u,v))
   elif u!=v:form+=1
 if ha!=hb:issues.append(('header','schema',str(ha),str(hb)))
 same=sha(a)==sha(b)
 status='FAIL' if da or db or issues else 'REORDERED' if ka!=kb else 'BYTE_MATCH' if same else 'SERIALIZATION'
 return [len(ra),len(rb),da,db,len(missing),len(extra),int(ka==kb),nums,numeric,strings,form,int(same),sha(a),sha(b),status],issues,rb
def audit(root):
 if not __debug__:raise RuntimeError('Assertions required')
 check_sources(root)
 d=root/'historical';w=root/'work'
 logs=json.loads((root/'ledger.json').read_text())
 assert [i['script'] for i in logs]=='experiment validate range_study holdout tie_test audit_extension reviewer real_review'.split()
 assert all(not i['exit'] for i in logs)
 s=[];diff=[];data={};errors=[]
 for name,n in zip(KEYS,COUNTS,strict=True):
  path=Path('review' if name in ('real_trials','review_trials') else FULL+'/results')/(name+'.csv')
  row,issues,data[name]=compare(d/path,w/path,KEYS[name].split())
  if row[:2]!=[n,n]:row[-1]='FAIL'
  s.append([name,KEYS[name],n,*row])
  diff.extend([[name,*x] for x in issues])
 dump(root/'baseline_diff.csv','table key expected_rows archived_rows observed_rows archive_duplicate_ids observed_duplicate_ids missing_ids extra_ids same_order numeric_fields numeric_differences text_differences format_only_fields byte_equal archived_sha256 observed_sha256 status',s)
 dump(root/'differences.csv','table key field archived observed',diff)
 print('CSVs:',len(s),'rows:',sum(x[4] for x in s),'numeric fields:',sum(x[10] for x in s),'byte matches:',sum(x[14] for x in s))
 if diff:print('First divergence',diff[0])
 assert all(x[-1] in ('BYTE_MATCH','SERIALIZATION') for x in s), 'STOP. See baseline_diff.csv and differences.csv'
 for i in logs:
  for name,h in i['outputs'].items():assert sha(root/name)==h,name
 for sub in (FULL,'review'):
  for f in (w/sub).rglob('*'):
   if f.is_file() and (d/f.relative_to(w)).exists() and 'results' not in f.parts and f.name not in ('review_trials.csv','real_trials.csv'):
    assert sha(f)==sha(d/f.relative_to(w)),f
 assert (d/FULL/'results/environment.txt').read_text()==(w/FULL/'results/environment.txt').read_text()
 norm=lambda p:re.sub(r'Ran 5 tests in [\d.]+s','Ran 5 tests in TIME',p.read_text())
 assert norm(d/FULL/'results/checks.txt')==norm(root/'logs/validate.log')
 checks=[]
 def test(src,field,want,got,denom=''):
  ok=want==got
  checks.append([src,field,denom,want,got,'PASS' if ok else 'FAIL'])
  if not ok:errors.append(checks[-1])
 def gate():
  dump(root/'claims.csv','source measure denominator expected observed status',checks)
  if errors:raise AssertionError(errors)
 def grid(k,*axes):
  actual={tuple(value(i,x[i]) for i in KEYS[k].split()) for x in data[k]}
  want=set(itertools.product(*axes))
  test('design',k+' IDs missing/extra',(0,0),(len(want-actual),len(actual-want)),len(want))
 seeds=range(10);scales=[1/256,1/16,1,32,100,128,512]
 grid('runs',DS,seeds,seeds,MOD);grid('summary',DS,MOD);grid('widths',DS)
 grid('scale',DS,seeds,[1,32,128,512]);grid('range_trials',DS,seeds,scales,['raw','scaled'])
 grid('range_summary',DS,scales);grid('range_order',DS,seeds,range(1,10),['fp16','acc32','q'])
 grid('outlier',PEAK,['raw','scaled']);grid('mixtures',range(1000,1200),B);grid('mixtures_summary',B)
 grid('review_trials',list(range(2000,2200))+list(range(3000,4200)),POL)
 grid('real_trials',['iris','wine_data'],range(5000,5100),POL)
 for t,j in [('ties',1000),('ties_new',2000)]:
  grid(t,list(map(str,range(j,j+200)))+['peak'+str(x) for x in PEAK])
  assert [x['case'] for x in data[t][-5:]]==['peak'+str(x) for x in PEAK]
  assert all(int(x['N'])==192 for x in data[t][:200]) and all(int(x['N'])==6 for x in data[t][-5:])
 for x in data['range_trials']+data['scale']:
  n=DS[x['dataset']];assert int(x['evaluations'])==15*n
  if 'N' in x:assert int(x['N'])==n and int(x['wrong_ids'])/n==float(x['disagreement'])
 for x in data['mixtures']:assert int(x['N'])==192 and int(x['evaluations'])==960*int(x['K'])
 for x in data['widths']:assert int(x['N'])==DS[x['dataset']]
 gate()
 def tot(rows,k):return sum(int(x[k]) for x in rows)
 def avg(rows,k):return math.fsum(float(x[k]) for x in rows)/len(rows)
 def subset(name,**kw):return [x for x in data[name] if all(x[k]==str(v) for k,v in kw.items())]
 def ci(diff):
  diff=np.asarray(diff);n=len(diff)
  idx=np.random.default_rng(94).integers(0,n,(10000,n))
  return np.quantile(diff[idx].mean(axis=1)*100,[.025,.975])
 groups=[('2000-2199',2000,2200,[67,40,12,11,11]),('3000-3999',3000,4000,[577,235,148,146,146]),('4000-4199',4000,4200,[1479,1161,659,322,85])]
 pol=[];cases=[];paired=[]
 for title,start,end,expected in groups:
  n=(end-start)*192
  rr=[x for x in data['review_trials'] if start<=int(x['seed'])<end]
  for i,m in enumerate(POL):
   z=[x for x in rr if x['policy']==m];assert len(z)==end-start
   calls,err,match,local,caught=[tot(z,k) for k in ['rows_using_FP32','mismatches','differing_from_FP32_dist','local_disagreements','locally_flagged']]
   assert all(0<=int(x['locally_flagged'])<=int(x['local_disagreements'])<=960 and 0<=int(x['rows_using_FP32'])<=960 and 0<=int(x['mismatches'])<=192 and 0<=int(x['differing_from_FP32_dist'])<=192 for x in z)
   pol.append([title,m,len(z),n*5,calls,n,err,match,local,caught,local-caught,avg(z,'relative_SSE')])
   test('Task 01 / review',title+' '+m+' vs FP64',expected[i],err,n)
   if start==3000:
    test('review',title+' '+m+' selections',[0,280,806,1366,960000][i],calls,n*5)
    test('review',title+' '+m+' vs matched',[499,121,14,0,0][i],match,n)
    if i==3:test('plan','two-step unflagged local',1,local-caught,n*5)
   if start==4000 and i==3:
    test('Task 01','stress vs matched',245,match,n)
    test('review','stress selections',1764,calls,n*5)
   if i==0:assert calls==0
   if i==4:assert calls==n*5 and match==0 and caught==local
   for x in z:
    if int(x['local_disagreements'])>int(x['locally_flagged']) and i==3:
     cases.append([title,x['seed'],m,'missed local',int(x['local_disagreements'])-int(x['locally_flagged']),x['differing_from_FP32_dist']])
  base={int(x['seed']):int(x['mismatches']) for x in rr if x['policy']=='none'}
  ties={int(x['seed']):int(x['mismatches']) for x in rr if x['policy']=='ties'}
  delta={k:base[k]-ties[k] for k in sorted(base)}
  best=max(delta,key=delta.get);worst=min(delta,key=delta.get)
  vals=np.asarray(list(delta.values()));lo,hi=ci(vals/192)
  paired.append([title,sum(vals>0),sum(vals==0),sum(vals<0),sum(vals),best,delta[best],worst,delta[worst],lo,hi])
  if start==3000:
   test('review','tie wins/losses/largest gain',(64,11,88),(int(sum(vals>0)),int(sum(vals<0)),delta[best]),1000)
   test('review','tie interval pp','0.091 to 0.299',f'{lo:.3f} to {hi:.3f}',10000)
  if start==2000:
   for x in data['ties_new'][:200]:
    k=int(x['case']);assert base[k]==int(x['base_errors']) and ties[k]==int(x['corrected_errors'])
    assert int(x['recomputed_rows'])==int(next(y['rows_using_FP32'] for y in rr if int(y['seed'])==k and y['policy']=='ties'))
 for ds,expected in [('iris',[4,0,0]),('wine_data',[8,1,0])]:
  n=DS[ds]*100
  for i,m in enumerate(POL):
   z=subset('real_trials',dataset=ds,mode=m)
   calls=tot(z,'retried');err=tot(z,'mismatches');match=tot(z,'differing_from_FP32_dist')
   if i<3:test('review',ds+' '+m+' vs encoded FP64',expected[i],err,n)
   if i==4:assert calls==5*n and match==0
   pol.append([ds,m,100,5*n,calls,n,err,match,'','','',avg(z,'rel_SSE')])
 dump(root/'policies.csv','cohort policy problems_or_starts point_passes selected final_labels vs_FP64 vs_matched_FP32 local_differences caught missed mean_relative_SSE',pol)
 dump(root/'paired.csv','seeds better equal worse net_labels_saved best_seed best_gain worst_seed worst_gain lo_pp hi_pp',paired)
 dump(root/'missed_local.csv','seeds seed policy measure missed_local final_vs_matched',cases)
 gate()
 test('pilot','vectors and original matches',(327,878),(len(data['permutations']),tot(subset('permutations',original=1),'count')),10000)
 test('pilot','total permutations',10000,tot(data['permutations'],'count'))
 for ds,drift,fig in [('iris',0,['50.20','0.00','54.01']),('wine_data',12,['62.13','0.00','97.76']),('overlap',24,['26.21','0.23','43.09'])]:
  for m in ['fp16','acc32','qsafe']:
   z=[x for x in subset('runs',dataset=ds,mode=m) if int(x['order'])]
   test('p3 Table 1',ds+' '+m+' changed labels',drift if m=='fp16' else 0,sum(float(x['label_drift'])>0 for x in z),90)
   if m=='fp16':test('p3',ds+' changed centers',90,tot(z,'centroid_changed'),90)
  raw=subset('range_trials',dataset=ds,scale=128,mode='raw')
  shifted=subset('range_trials',dataset=ds,scale=128,mode='scaled')
  for label,want,v,n in zip(['raw disagreement','shifted disagreement','raw caps'],fig,[avg(raw,'disagreement'),avg(shifted,'disagreement'),tot(raw,'cap_hits')/tot(raw,'evaluations')],[DS[ds]*10,DS[ds]*10,tot(raw,'evaluations')]):
   test('p3 Table 2',ds+' '+label+' %',want,f'{v*100:.2f}',n)
 test('p3','FP32 lost small term',4,sum(float(x['centroid'])==0 for x in subset('cancellation',mode='acc32')),6)
 test('p3','Q cancellation mean',[0.0003254413604736328]*6,[float(x['centroid']) for x in subset('cancellation',mode='q')],6)
 test('p3','conditioned cap hits',0,tot(subset('range_trials',mode='scaled'),'cap_hits'),tot(subset('range_trials',mode='scaled'),'evaluations'))
 test('p4','widths at 256',[36,37,38,39],[int(subset('mixtures',mode=m)[0]['width']) for m in B[1:]])
 mix={m:{int(x['seed']):x for x in subset('mixtures',mode=m)} for m in B}
 def err(m,k):return float(mix[m][k]['disagreement'])
 ks=sorted(mix['raw'])
 assert all(len({err(m,k) for m in B[1:]})==1 for k in ks)
 assert all(len({tuple(mix[m][k][x] for x in ['factor','N','D','K']) for m in B})==1 for k in ks)
 delta=np.array([err('raw',k)-err('B8',k) for k in ks])
 test('p4','wins/ties/losses','69/130/1',f'{sum(delta>0)}/{sum(delta==0)}/{sum(delta<0)}',200)
 test('p4','worse seeds and excess errors',[(1094,1)],[(k,round(-192*v)) for k,v in zip(ks,delta) if v<0])
 lo,hi=ci(delta)
 test('p4','reduction interval pp','7.59 to 13.79',f'{lo:.2f} to {hi:.2f}',10000)
 test('p4','mean reduction pp','10.60',f'{delta.mean()*100:.2f}',200)
 bands=[]
 for title,a,b,n,want1,want2 in [('all',0,math.inf,200,'10.8385','0.2396'),('low',0,1/16,50,'8.802','0.344'),('middle',1/16,32,104,'0.145','0.145'),('high',32,math.inf,46,'37.228','0.340')]:
  ids=[k for k in ks if a<=float(mix['raw'][k]['factor'])<b]
  test('p4',title+' problems',n,len(ids),200)
  for m,want in [('raw',want1),('B8',want2)]:
   count=sum(round(192*err(m,k)) for k in ids);pct=count*100/(192*n)
   test('p4',title+' '+m+' %',want,format(pct,'.4f' if title=='all' else '.3f'),n*192)
   bands.append([title,m,n,n*192,count,pct])
 dump(root/'bands.csv','scale mode problems labels mismatches percent',bands)
 for name,ex in [('ties',[72,92,48]),('ties_new',[50,67,40])]:
  z=data[name][:200]
  for k,want in zip(['recomputed_rows','base_errors','corrected_errors'],ex):
   test('p5 Table 3',name+' '+k,want,tot(z,k),192000 if k=='recomputed_rows' else 38400)
  if name=='ties_new':
   delta=[int(x['base_errors'])-int(x['corrected_errors']) for x in z]
   test('p5','tie wins/equal/losses',[12,186,2],[sum(v>0 for v in delta),delta.count(0),sum(v<0 for v in delta)],200)
  else:assert all(int(x['base_errors'])==round(192*err('B8',int(x['case']))) for x in z)
  for peak,expect in [(128,[0,3,0]),(8192,[4,3,3])]:
   x=subset(name,case='peak'+str(peak))[0]
   test('p5',name+' peak '+str(peak)+' flushed/before/after',expect,[int(x[k]) for k in ('flushed_coords','base_errors','corrected_errors')],6)
   assert subset('outlier',peak=peak,mode='raw')[0]['wrong_ids']=='0'
 gate()
 print(len(checks),'claim and design checks passed. No divergent seed.')
if __name__=='__main__':audit(Path(sys.argv[1]))
