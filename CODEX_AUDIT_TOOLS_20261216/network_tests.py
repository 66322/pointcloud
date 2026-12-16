import ast, importlib.util, pathlib, traceback
names=['test_correspondence_consistency','test_fusion_consistency','test_image_branch_consistency','test_point_branch_consistency','test_propagation_consistency','test_d1_experiment_entry','test_regional_visual_fusion_experiment_entry','test_semantic_slots_experiment_entry','test_spcd_subpatch_experiment_entry','test_vino_online_residual_experiment_entry','test_b8_upsampling_experiment_entry','test_p1_experiment_entry','test_visual_pooling_consistency','test_decoder_objectives_consistency','test_quality_missing_consistency','test_unimodal_consistency','test_visual_restoration_consistency']
total=ok=err=skipped=0
for name in names:
 p=pathlib.Path('tests')/(name+'.py'); t=ast.parse(p.read_bytes()); fs=[n.name for n in t.body if isinstance(n,ast.FunctionDef) and n.name.startswith('test_') and not n.args.args and not n.args.kwonlyargs]; skipped+=sum(1 for n in t.body if isinstance(n,ast.FunctionDef) and n.name.startswith('test_') and (n.args.args or n.args.kwonlyargs))
 try:
  spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 except Exception as e:
  print('IMPORT_ERROR',name,type(e).__name__,str(e)); err+=len(fs);total+=len(fs);continue
 for f in fs:
  total+=1
  try:getattr(m,f)();ok+=1;print('PASS',name,f,flush=True)
  except Exception as e:err+=1;print('ERROR',name,f,type(e).__name__,str(e),flush=True)
print('SUMMARY',total,'pass',ok,'errors',err,'not_called_fixture',skipped,flush=True)
