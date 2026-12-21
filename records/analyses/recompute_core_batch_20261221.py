#!/usr/bin/env python3
"""Recompute the December core analysis. Run from the Git repository root with NumPy."""
import subprocess,tarfile,io,json,csv, numpy as np,sys
sys.stdout.reconfigure(encoding="utf8")
sha='09737b1d18bea99a88588ffbfe9b9631cf50ec7d'
prefix='records/server_uploads/20261218_core/20261221_022518_419395_UTC/'
archive=tarfile.open(fileobj=io.BytesIO(subprocess.check_output(['git','archive',sha,prefix])),mode='r:')
def read(p):return archive.extractfile(prefix+p).read()
def js(p):return json.loads(read(p))
def rows(p):return list(csv.DictReader(io.StringIO(read(p).decode())))
main='20261218_core/'
retry='20261218_core_rgb_retry/'
paths={'P0':main+'point-_ptv3_base','RGB':retry+'rgb-_rgb_base','SD':main+'rgb-rgb_feature_variants-semantic_detail'}

import hashlib
manifest=js('export_manifest.json')
assert all(hashlib.sha256(read(f['path'])).hexdigest()==f['sha256'] and len(read(f['path']))==f['bytes'] for f in manifest['files'])
print("Verified files",len(manifest['files']))
e={}
scenes={}
for name,p in paths.items():
 r=rows(p+'/epochs.csv')
 s=js(p+'/summary.json')
 key='val_miou' if name=='P0' else 'val_sparse_miou'
 v=np.array([float(x[key]) for x in r])
 print("TRAIN",name,"updates",s['updates'],"skip",s['amp_skipped'],"wall hours",s['wall_seconds']/3600,"peak MB",s['peak_gpu_mb'])
 print("CURVE",name,[(i,float(v[i-1]),float(r[i-1]['train_loss_total']),float(r[i-1]['val_loss'])) for i in [1,2,6,10,20,22,30,40,45,50]])
 print("BEST",name,int(v.argmax()+1),float(v.max()),"last10",float(v[-10:].mean()))
 traj=[json.loads(x) for x in read(p+'/trajectory.jsonl').decode().splitlines()]
 print("GRAD",name,[(i,float(np.median([x['grad_norm'] for x in traj if x['epoch']==i and x.get('grad_norm') is not None]))) for i in [1,6,22,50]])
 if name=='SD':
  print("MECHANISM",[(i,*[float(np.mean([x[key] for x in traj if x['epoch']==i])) for key in ['gate_mean','delta_abs_mean','side_abs_mean']]) for i in [1,2,6,10,22,40,50]])
 if name=='P0':
  for label,folder in [('P0','eval'),('P0T10','eval_tta10')]:
   a=js(p+'/'+folder+'/summary.json')
   e[label]=a
   scenes[label]=a['scene']['confusion']
 else:
  a=js(p+'/eval/summary.json')
  a['overall']=js(p+'/eval/metrics.json')
  a['per_class']={q['class']:q for q in rows(p+'/eval/per_class.csv')}
  e[name]=a
  with np.load(io.BytesIO(read(p+'/eval/scene_confusion.npz')),allow_pickle=False) as z:
   print("EVAL",name,"scene frames",int(z['frame_count'].sum()),"epoch",int(z['epoch']),"fingerprint",a['weight_identity']['encoder_fingerprint'])
   scenes[name]=dict(zip(z['scene_id'],z['matrix']))
rgb=rows(paths['RGB']+'/epochs.csv')
sd=rows(paths['SD']+'/epochs.csv')
diff=np.array([float(y['val_sparse_miou'])-float(x['val_sparse_miou']) for x,y in zip(rgb,sd)])
print("RGB epoch differences",len(diff),int((diff>0).sum()),float(diff.min()),float(diff.mean()),float(diff.max()))
for model,p in [('D0',main+'D0/eval_single'),('F0',main+'F0-masked_max_valid_rows/eval/masked_max_valid_rows')]:
 for cond in ['clean','only_front','none']:
  a=js(p+'/'+cond+'/summary.json')
  name=model+'_'+cond
  e[name]=a
  scenes[name]=a['scene_confusion']
def miou(m):
 """Macro IoU over classes with nonzero union, after summing scene counts."""
 tp=np.diagonal(m,axis1=-2,axis2=-1)
 union=m.sum(-1)+m.sum(-2)-tp
 return np.nanmean(np.divide(tp,union,out=np.full(tp.shape,np.nan,dtype=float),where=union>0),axis=-1)*100
def overall(a):
 m=a.get('overall',a)
 return m.get('miou_pct',m.get('sparse_miou_pct'))
arr={}
for name,s in scenes.items():
 assert len(s)==150 and set(s)==set(scenes['P0'])
 a=np.array([np.asarray(s[i]).reshape(16,16) for i in sorted(s)],dtype=np.int64)
 arr[name]=a
 got=miou(a.sum(0))
 assert abs(got-overall(e[name]))<1e-7
 print("RECOMPUTED",name,float(got),int(a.sum()))
# Both arms share every resampled scene index. Recompute pooled macro IoU.
# These intervals describe scene sampling for fixed weights, not training seeds.
weights=np.random.default_rng(20261221).multinomial(150,np.full(150,1/150),size=5000).astype(float)
boot={}
for name,a in arr.items():
 boot[name]=miou((weights@a.reshape(150,256)).reshape(-1,16,16))
pairs=[('RGB','SD'),('P0','P0T10'),('P0','D0_clean'),('P0','F0_clean')]
pairs += [('D0_'+c,'F0_'+c) for c in ['clean','only_front','none']]
for a,b in pairs:
 x,y=arr[a],arr[b]
 assert np.array_equal(x.sum(2),y.sum(2))
 delta=overall(e[b])-overall(e[a])
 print("PAIR",a,b,delta,"95% scene interval",np.quantile(boot[b]-boot[a],[.025,.975]).tolist(),"positive scenes",int(((miou(y)-miou(x))>0).sum()))
 for label in e[a]['per_class']:
  av,bv=[float(e[k]['per_class'][label]['iou_pct']) for k in [a,b]]
  print("CLASS",a,b,label,av,bv,bv-av)
 for label in e[a].get('strata',{}):
  if label not in e[b].get('strata',{}):continue
  av,bv=[e[k]['strata'][label] for k in [a,b]]
  print("STRATA",a,b,label,av['miou_pct'],bv['miou_pct'],av['labelled_points'],bv['labelled_points'])
for c in ['only_front','none']:
 d=boot['F0_'+c]-boot['D0_'+c]-(boot['F0_clean']-boot['D0_clean'])
 print("EXTRA_DROP",c, np.quantile(d,[.025,.975]).tolist())
