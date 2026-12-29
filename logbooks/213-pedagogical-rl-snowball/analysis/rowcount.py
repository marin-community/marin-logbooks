import sys,dataclasses,numpy as np,jax
sys.path.insert(0,".")
from experiments.post_training.pedagogical_rl.teacher import configure_coreweave_s3
import fsspec
configure_coreweave_s3()
from haliax import Axis
from levanter.store.cache import TreeCache
from levanter.data.text.datasets import dataset_for_component,DatasetComponent
from experiments.sft import launcher
from experiments.post_training.pedagogical_rl import stage2
R="s3://<bucket>/<run-root>/lessons/2026.12.24"
fs,_=fsspec.core.url_to_fs(R); loc="../work/cache-answer"
import os
if not os.path.exists(loc): fs.get(R[5:]+"/answer/train",loc,recursive=True)
spec=stage2.build_spec("answer",R,learning_rate=1e-5,steps=120,version="2026.12.25")
print("spec: pack",spec.pack,"batch",spec.batch_size,"seq",spec.seq_len,"steps",spec.num_train_steps)
ex={"input_ids":np.zeros(0,np.int32),"assistant_masks":np.zeros(0,np.int32)}
cache=TreeCache.load(loc,ex); print("cached lessons",len(cache))
Pos=Axis("position",spec.seq_len)
for name,sp in (("old, packed",dataclasses.replace(spec,pack=True)),("new",spec)):
    ds=dataset_for_component(DatasetComponent(format=launcher._chat_format(sp)),Pos,cache,eos_id=None,block_cross_document_attention=True,remainder="drop").as_sync_dataset()
    n=len(ds); print(f"{name}: {n} sequences, {n/8:.1f} steps per pass, 120 steps = {960/n:.1f} passes")
    e=[ds[i] for i in range(0,n,max(1,n//20))]
    w=np.array([float(np.sum(x.loss_weight)) for x in e]); print("   trained tokens per sequence: min/median/max",w.min(),np.median(w),w.max(),"shape",e[0].tokens.shape)
    tot=sum(float(np.sum(ds[i].loss_weight)) for i in range(n)); print("   trained tokens per pass",int(tot))
print("assistant tokens in cache",int(sum(int(cache[i]["assistant_masks"].sum()) for i in range(len(cache)))))
