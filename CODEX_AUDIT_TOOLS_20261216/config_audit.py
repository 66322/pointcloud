import json, pathlib, subprocess, hashlib, csv, collections
from pointcloud_lab import phase4_campaign, proposal_queue
names='research_model_r02 research_continuation_r03 research_methods_r04 research_region_fusion r03_independent_gate r03_metric_local r03_metric_offset r04_calibration_covariance r04_factored_gate r04_observation_state r04_pixel_detail r04_range_context r04_token_template phase4_research_priority_20261206 research_redesign_202612 research_adaptation_202612 research_adaptation_proposal_202612'.split()
refs=['a08b953cd283a02583550ba5bb57b5c316db39ad','b98446ea3ee096bb32d92601c8fea989f3adbb84','9c08646c5c7102ab59e3ab9d1aca6c65ea59a636','0c2fc36db252a4edf40fca1932ee93b61bbe9565']
from pointcloud_lab.training_protocol import PROPOSAL_METHODS
root=pathlib.Path.cwd();out=[]
for n in names:
 p=pathlib.Path('configs/training')/(n+'.json');raw=p.read_bytes(); j=json.loads(raw); matches=[];diff=[]
 for ref in refs:
  v=subprocess.run(['git','show',f'{ref}:{p.as_posix()}'],capture_output=True)
  if v.returncode==0:
   if hashlib.sha256(v.stdout).digest()==hashlib.sha256(raw).digest():matches.append(ref[:7])
   else:diff.append(ref[:7])
 schema=j.get('schema'); methods=j.get('protocol',{}).get('methods',[]);unknown=[x for x in methods if x not in PROPOSAL_METHODS]; stage=j.get('stages',[]); missing=[s.get('config') for s in stage if s.get('config') and not (root/s['config']).is_file()]
 try:
  if schema=='proposal_v1':
   prot,jobs=proposal_queue.schedule(j,pathlib.Path('AUDIT_DRYRUN'));result=f'OK protocols={len(prot)} jobs={len(jobs)}'
  elif schema=='phase4_suite_v1':
   res=phase4_campaign.expand(j,root,pathlib.Path('AUDIT_DRYRUN')); result='OK tuple='+str(len(res))+' lengths='+str([len(x) if hasattr(x,'__len__') else None for x in res])
  else:result='NOT_APPLICABLE priority document; not a campaign schema'
 except Exception as e:result=type(e).__name__+': '+str(e)
 out.append(dict(config=p.as_posix(),schema=schema,matching_history=';'.join(matches),different_history=';'.join(diff),stages=len(stage),missing_stage_configs=';'.join(missing),methods=';'.join(methods),methods_not_in_proposal_registry=';'.join(unknown),offline_entry_result=result))
for r in out:print(r['config'],r['offline_entry_result'])
with open('CODEX_CONFIG_AUDIT_20261216.csv','w',encoding='utf-8',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
