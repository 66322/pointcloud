import csv,json,collections,pathlib
root=pathlib.Path('records/server_uploads'); rows=list(csv.DictReader(open('records/analyses/all_job_receipts.csv',encoding='utf-8-sig',newline='')))
tr=[x for x in rows if x['kind']=='train' and x['status']=='completed' and x['counted']=='yes'];ev=[x for x in rows if x['kind']=='eval' and x['status']=='completed' and x['counted']=='yes']
def clean(v):
 if v is None:return ''
 if isinstance(v,(dict,list)):return json.dumps(v,ensure_ascii=False,separators=(',',':'))
 return str(v)
def basename(v):
 if not v:return ''
 return str(v).replace('\\','/').rsplit('/',1)[-1]
out=[]; mismatches=[]
for x in tr:
 path=root/x['batch']/x['date_dir']/'jobs'/(x['id']+'.json');j=json.loads(path.read_text(encoding='utf-8-sig'));a=j.get('artifacts',{});pr=a.get('provenance.json') or {};sm=a.get('summary.json') or {};first=a.get('first_step.json') or {};proto=(a.get('experiment.json') or {}).get('protocol') or pr.get('protocol') or {};ss=((pr.get('source_snapshot') or {}).get('source_git') or {});lab=pr.get('lab_git') or {};up=pr.get('upstream_git') or {};pid=pr.get('point_initialization') or {};src=a.get('point_source.json') or {}
 linked=[y for y in ev if y['batch']==x['batch'] and x['id'] in y['dependencies'].split(';')]
 # Dependencies may be separated by comma in the index; match only whole identifiers.
 linked=[y for y in ev if y['batch']==x['batch'] and x['id'] in [s.strip() for s in y['dependencies'].replace(';',',').split(',')]]
 for field,key in [('epochs','epochs'),('batch_size','batch_size'),('seed','seed'),('max_lr','max_lr')]:
  if x[field] and proto.get(key) is not None and float(x[field])!=float(proto[key]):mismatches.append((x['id'],field))
 out.append(dict(run_id=x['run_id'],job_id=x['id'],receipt=path.as_posix(),method=x['method'],epochs_index=x['epochs'],batch_size_index=x['batch_size'],seed_index=x['seed'],max_lr_index=x['max_lr'],protocol_id=x['protocol_id'],snapshot_sha=ss.get('sha',''),snapshot_dirty=clean(ss.get('dirty')),lab_git_sha=lab.get('sha',''),lab_dirty=clean(lab.get('dirty')),upstream_git_sha=up.get('sha',''),upstream_dirty=clean(up.get('dirty')),official_commit=pr.get('commit',''),initial_checkpoint_name=basename(pr.get('initial_checkpoint') or x['initial_checkpoint']),initial_weight_name=pr.get('initial_weight_name',''),point_initialization=clean(pid),point_weight_sha256=src.get('weight_sha256',''),training_artifacts=';'.join(sorted(a)),first_step_status=first.get('status',''),first_step_loss=clean(first.get('loss')),sample_rows=len((j.get('training_samples') or {}).get('rows',[])),amp_skipped_steps=clean(sm.get('amp_skipped_steps')),optimizer_updates=clean(sm.get('optimizer_updates')),wall_seconds=clean(sm.get('wall_seconds_this_invocation')),peak_allocated_bytes=clean(sm.get('peak_allocated_bytes')),trained_checkpoint_name=basename(sm.get('checkpoint') or sm.get('best_weight') or x['weight_path']),completed_evals_count=len(linked),completed_eval_ids=';'.join(y['id'] for y in linked),record_limit='Snapshot is evidence, not proof of exact executed code; missing fields unknown'))
assert len(out)==95 and len({(x['run_id'],x['job_id']) for x in out})==95
with open('CODEX_TRAINING_TRACE_95_20261216.csv','w',encoding='utf-8',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
print('TRAIN',len(out),'mismatches',len(mismatches),'samples',sum(int(x['sample_rows']) for x in out),'linked evaluations',sum(x['completed_evals_count'] for x in out),'no eval link',sum(x['completed_evals_count']==0 for x in out));print('mismatch examples',mismatches[:12]);print('source',collections.Counter(x['snapshot_sha'] or 'not recorded' for x in out));print('point_init',sum(bool(x['point_initialization']) and x['point_initialization']!='{}' for x in out));print('dirty',collections.Counter(x['lab_dirty'] for x in out))
