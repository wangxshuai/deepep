"""Small-memory EP8 contract checks, including max launch capacity and zero rows."""
import os,sys,json
from pathlib import Path
from datetime import timedelta
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import torch.distributed as dist
from deepep_dtk import EPBuffer
rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank)
dist.init_process_group('nccl',timeout=timedelta(seconds=90),device_id=torch.device('cuda',rank))
world=dist.get_world_size();experts=48*world
buffer=EPBuffer(dist.group.WORLD,256,5120,6)
try:
 for case in range(4):
  m=0 if case==0 else 1+rank%3 if case==1 else 10+rank%3 if case==2 else 256
  torch.manual_seed(33+rank+case)
  x=torch.randn(m,5120,device='cuda',dtype=torch.bfloat16)
  idx=(torch.arange(m,device='cuda')[:,None]*7+torch.arange(6,device='cuda')[None,:]*41+rank)%experts
  idx=idx.long().contiguous();weights=torch.rand(m,6,device='cuda');weights/=weights.sum(-1,keepdim=True)
  stats=torch.zeros(48,device='cuda',dtype=torch.int64)
  torch.cuda.set_sync_debug_mode(2)
  try: y,_,wy,handle=buffer.dispatch(x,topk_idx=idx,topk_weights=weights,num_experts=experts,
            expert_alignment=128,do_expand=True,defer_epilogue=True,cumulative_local_expert_recv_stats=stats).current_stream_wait()
  finally:torch.cuda.set_sync_debug_mode(0)
  start=0
  for e,end in enumerate(handle.psum_num_recv_tokens_per_expert.cpu().tolist()):
   y[start:end].mul_((rank*48+e+1)/experts);start=((end+127)//128)*128
  y.mul_(wy[:,None]);bias=x*.125
  torch.cuda.set_sync_debug_mode(2)
  try:out,_=buffer.combine(y,handle,bias=bias,defer_epilogue=True).current_stream_wait()
  finally:torch.cuda.set_sync_debug_mode(0)
  expected=x.float()*(weights*(idx.float()+1)/experts).sum(-1,keepdim=True)+bias.float()
  torch.testing.assert_close(out.float(),expected,rtol=.025,atol=.025)
  total=stats.sum();dist.all_reduce(total)
  sizes=[0 if case==0 else 1+r%3 if case==1 else 10+r%3 if case==2 else 256 for r in range(world)]
  assert int(total)==sum(sizes)*6
  print(json.dumps(dict(test='SOURCE_EP_SHAPES_PASS',rank=rank,case=case,tokens=m,
       peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,max_abs=float((out.float()-expected).abs().max()) if m else 0)),flush=True)
finally:
 buffer.destroy();dist.destroy_process_group()
