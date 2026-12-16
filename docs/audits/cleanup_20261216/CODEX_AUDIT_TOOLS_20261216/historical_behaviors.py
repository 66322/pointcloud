import ast,subprocess,math,torch
from torch import nn
from torch.nn import functional as F
from experiments.decoder.semantic_slots.model import LocalSlotHead as NewSlots
from experiments.decoder.subpatch_decoding.model import patch_geometry as new_geometry, SubpatchResidual as NewSub
from experiments.fusion.regional_visual_fusion.model import RegionalVisualFusion as NewRegion
from experiments.residual_head_gradient_isolation.model import residual_logits as new_residual
from pointcloud_lab.sampling import point_validity

def historic(rev,path,names,extra=None):
 text=subprocess.check_output(['git','show',f'{rev}:{path}']);tree=ast.parse(text);body=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]; env={'torch':torch,'nn':nn,'F':F,'math':math,'point_validity':point_validity}
 env['frame_index']=lambda offsets,count:torch.repeat_interleave(torch.arange(len(offsets),device=offsets.device),torch.diff(offsets,prepend=offsets.new_zeros(1)),output_size=count)
 if extra:env.update(extra)
 exec(compile(ast.Module(body=body,type_ignores=[]),path,'exec'),env);return env
class Point(dict):
 def __getattr__(self,key):
  try:return self[key]
  except KeyError:raise AttributeError(key)
 __setattr__=dict.__setitem__
torch.manual_seed(17)
slot=historic('0c2fc36','pointcloud_lab/local_slots.py',{'LocalSlotHead'})['LocalSlotHead']
for mode in ['pointwise','grid','ancestor']:
 old=slot(6,4,mode,slots=2,width=4);new=NewSlots(6,4,mode,slots=2,width=4);new.load_state_dict(old.state_dict());x=torch.randn(8,6,requires_grad=True);y=x.detach().clone().requires_grad_(); data=Point(feat=x,coord=torch.tensor([[0.,0,0]]*4+[[1.,0,0]]*4),serialized_depth=1,serialized_code=torch.tensor([[0,0,0,0,8,8,8,8]])); data2=Point(data);data2['feat']=y; a,b=old(data,torch.tensor([8]));c,d=new(data2,torch.tensor([8]));torch.testing.assert_close(a,c);torch.testing.assert_close(b,d);(a.sum()+b).backward();(c.sum()+d).backward();torch.testing.assert_close(x.grad,y.grad); print('PASS slots',mode,'shape',tuple(a.shape),'loss_and_input_gradient')
sub=historic('0c2fc36','pointcloud_lab/subpatch.py',{'patch_geometry','SubpatchResidual'});old=sub['SubpatchResidual'](6,6,subpatch=True,use_geometry=True,rank=4);new=NewSub(6,6,subpatch=True,use_geometry=True,rank=4);torch.nn.init.normal_(old.coefficients[-1].weight,std=.1);new.load_state_dict(old.state_dict());maps=torch.randn(1,2,6,3,3);data={'lab_depth':torch.ones(5,2)*4,'image_coord':torch.rand(5,2,2)*2,'image_mask':torch.ones(5,2,dtype=torch.bool),'offset':torch.tensor([5])};a,b=old.encode(data,maps,1);c,d=new.encode(data,maps,1,point_validity);assert torch.equal(a,c);torch.testing.assert_close(b,d); print('PASS subpatch rows_and_coefficients',tuple(b.shape),'nonzero_coefficients',bool((b!=0).any()))
reg=historic('9c08646','pointcloud_lab/region_correspondence.py',{'sibling_mean','RegionalVisualFusion'});o=reg['RegionalVisualFusion'](6,6,4,hidden=5);n=NewRegion(6,6,4,hidden=5);n.load_state_dict(o.state_dict());p=torch.randn(8,6);s=torch.randn(8,6);d=torch.randn(8,6);xyz=torch.rand(8,3);offs=torch.tensor([8]);mask=torch.tensor([1,1,0,1,0,1,1,1],dtype=torch.bool)
for mode in ['point','semantic','mean','affinity']:
 a,b=o(p,s,d,xyz,offs,mask,mode);c,e=n(p,s,d,xyz,offs,mask,mode);torch.testing.assert_close(a,c);torch.testing.assert_close(b,e);print('PASS regional module',mode,tuple(a.shape))
oldf=historic('9c08646','pointcloud_lab/redesign.py',{'residual_logits'})['residual_logits'];h=nn.Linear(12,4);x=torch.randn(8,6);v=torch.randn(8,6);z=torch.randn(8,4);mask=torch.tensor([1,1,0,1,0,1,1,1],dtype=torch.bool)
for isolated in [True,False]:
 a=oldf(h,x,v,z,mask,isolated=isolated);b=new_residual(h,x,v,z,mask,isolated=isolated);torch.testing.assert_close(a,b);print('PASS f2 residual function',isolated,tuple(a.shape))
from experiments.invalid_visual_feature_isolation.real_model import isolated_unpool_forward as new_isolated, validity_unpool_forward as new_both
oldf0=historic('9c08646','pointcloud_lab/validity.py',{'isolated_unpool_forward','validity_unpool_forward'})
from types import SimpleNamespace
for label,oldfun,newfun in [('isolated',oldf0['isolated_unpool_forward'],new_isolated),('both',oldf0['validity_unpool_forward'],new_both)]:
 for count in [0,1,3]:
  if label=='both' and count==0:continue
  proj=nn.Sequential(nn.Linear(3,3),nn.BatchNorm1d(3));proj.train();import copy;proj2=copy.deepcopy(proj)
  def setup(layer):
   parent=Point(feat=torch.randn(4,3,requires_grad=True),image_feat=torch.randn(4,3),lab_image_valid=torch.arange(4)<count)
   child=Point(feat=torch.randn(2,3),pooling_parent=parent,pooling_inverse=torch.tensor([0,1,0,1]));return child
  child=setup(proj);child2=copy.deepcopy(child)
  obj=SimpleNamespace(proj=lambda p:p,proj_skip=lambda p:p,proj_image_feat=proj,traceable=False,training=True);obj2=SimpleNamespace(proj=lambda p:p,proj_skip=lambda p:p,proj_image_feat=proj2,traceable=False,training=True)
  a=oldfun(obj,child);b=newfun(obj2,child2);torch.testing.assert_close(a.feat,b.feat);a.feat.sum().backward();b.feat.sum().backward()
  for x,y in zip(proj.parameters(),proj2.parameters()):
   assert (x.grad is None)==(y.grad is None)
   if x.grad is not None:torch.testing.assert_close(x.grad,y.grad)
  print('PASS F0 decoder',label,'valid',count,'output_and_parameter_gradients')
