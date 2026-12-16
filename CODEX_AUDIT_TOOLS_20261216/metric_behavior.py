import importlib.util,sys,tempfile,subprocess,pathlib,zipfile,torch
from pointcloud_lab.proposal_model import ProposalFusion as New
with tempfile.TemporaryDirectory() as tmp:
 z=pathlib.Path(tmp)/'old.zip'; subprocess.run(['git','archive','--format=zip','-o',str(z),'b98446ea3ee096bb32d92601c8fea989f3adbb84','pointcloud_lab'],check=True)
 with zipfile.ZipFile(z) as f:f.extractall(tmp)
 folder=pathlib.Path(tmp)/'pointcloud_lab'; spec=importlib.util.spec_from_file_location('historical_lab',folder/'__init__.py',submodule_search_locations=[str(folder)]);pkg=importlib.util.module_from_spec(spec);sys.modules['historical_lab']=pkg;spec.loader.exec_module(pkg)
 from historical_lab.proposal_model import ProposalFusion as Old
 old=Old('p_offset_metric',4,4,4);new=New('p_offset_metric',4,4,4)
 p=torch.zeros(1,4);grid=torch.randn(4,30,30);xy=torch.tensor([[15.,15.]]);depth=torch.tensor([10.]);depths=torch.full((900,),float('inf'));neighbor=torch.tensor([False]);meters=torch.tensor([[10*14/476,10*14/476]])
 a=old.candidates(p,grid,xy,depth,depths,neighbor,None,meters_per_token=meters)[0]-xy[:,None];b=new.candidates(p,grid,xy,depth,depths,neighbor,None)[0]-xy[:,None]
 print('old anchor offsets:',a.tolist());print('candidate anchor offsets:',b.tolist());torch.testing.assert_close(a[0,3,1],torch.tensor(-1.7));torch.testing.assert_close(b[0,3,1],torch.tensor(-3.4));print('PASS expected old/new difference: y anchor 1.7 vs 3.4')

 torch.manual_seed(42)
 old=Old("p_asym",4,4,8); new=New("p_asym",4,4,8); outcome=new.load_state_dict(old.state_dict(),strict=False); print("p_asym state missing/unexpected",len(outcome.missing_keys),len(outcome.unexpected_keys))
 old.eval();new.eval();n=8;p=torch.randn(n,4);xyz=torch.rand(n,3);coords=torch.rand(n,1,2)*4+5;masks=torch.ones(n,1,dtype=torch.bool);z=torch.ones(n,1)*5;primary=torch.zeros(n,dtype=torch.long);keep=torch.ones(1,dtype=torch.bool);pose=torch.zeros(1,1,4);maps=torch.randn(1,4,16,16);rgb=torch.rand(1,3,16,16)
 args=(p,xyz,coords,masks,z,primary,keep,pose,maps,rgb,1,False)
 out1=old.frame(*args)[0];out2=new.frame(*args)[0];delta=(out1-out2).abs().max().item();print("p_asym maximum absolute output difference",delta);assert delta>1e-6

 from historical_lab.image_branch import depth_boundary_gate as old_gate
 from pointcloud_lab.image_branch import depth_boundary_gate as new_gate
 features=torch.randn(1,1,4,5,5); data=dict(image_coord=torch.tensor([[[1.,1.]],[[1.,1.]],[[17.,17.]],[[1.,1.]]]),image_mask=torch.tensor([[True],[True],[True],[False]]),lab_depth=torch.tensor([[10.],[30.],[5.],[1e9]]),offset=torch.tensor([4]))
 guard=old_gate(data,features,4,scale=2,suppress=True);assert tuple(guard.shape)==(1,1,10,10);assert guard[0,0,0,0].item()==0.;assert guard[0,0,8,8].item()==1.
 try:new_gate(data,features,4,scale=2,suppress=True)
 except TypeError as e:print("PASS old FreqFusion depth guard output (1,1,10,10), candidate rejects historical keyword arguments:",type(e).__name__)
 else:raise AssertionError("candidate unexpectedly accepts old gate interface")
