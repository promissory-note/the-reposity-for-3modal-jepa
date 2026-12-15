"""Run from the v2 repository with PYTHONPATH=src. No training or checkpoint writes."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from tav_jepa.forecast import load_world
from tav_jepa.experiment import loaders
from tav_jepa.training.batch import prepare_batch
from tav_jepa.training.checkpoint import file_sha256
from tav_jepa.data.text_tokenizer import load_text_tokenizer
from tav_jepa.evaluation.paired import group_summary
from tav_jepa.evaluation.metrics import masked_latent_error
from tav_jepa.evaluation.variation import describe

def unit(x):
    return F.normalize(x, dim=-1, eps=1e-6)

def mean_norm(x, mask):
    return x[mask].norm(dim=-1).mean().item()

@torch.no_grad()
def check(run, manifest):
    with (run/'metrics.json').open() as f:
        meta=json.load(f)
    net=load_world(run/'model.pt')
    tok=load_text_tokenizer(net.config)
    if file_sha256(manifest)!=meta['manifest'] or file_sha256(tok.model_path)!=meta['tokenizer']:
        raise ValueError("check the manifest and tokenizer hashes")
    train,val=loaders(manifest,net.config)
    total=count=None
    for batch in train:
        b=prepare_batch(batch,tok,'cpu',net.config)
        y=net.encode_targets(**b['future'])
        z=(unit(y.unified.double())*y.unified_mask[...,None]).sum(0)
        n=y.unified_mask.sum(0)
        total=z if total is None else total+z
        count=n if count is None else count+n
    eligible=(count>=2)&(total.norm(dim=-1)>1e-6)
    proto=unit(total).float()
    rows=[json.loads(l) for l in (run/'validation.jsonl').read_text().splitlines()]
    with np.load(run/'latents.npz', allow_pickle=False) as f:
        assert [r['sample'] for r in rows]==f['sample_id'].tolist()==[r.sample_id for r in val.dataset.records]
        p,t,m,mu=(torch.from_numpy(f[k]) for k in ('pred','target','mask','train_mean'))
    ok=m & eligible[None,:]
    if not ok.any():
        raise ValueError('no common validation horizons with >=2 training examples')
    a,b=unit(p),unit(t)
    # Diagnostic counterfactual only. It uses target directions and is never a prediction.
    perfect_direction=b*p.norm(dim=-1,keepdim=True)
    centered_diff=1-(unit(perfect_direction-mu)*unit(t-mu)).sum(-1)
    model,base,delta,human=[],[],[],[]
    for i,r in enumerate(rows):
        if ok[i].any():
            u=masked_latent_error(p[i],t[i],ok[i])[0]
            v=masked_latent_error(proto,t[i],ok[i])[0]
            model.append(u);base.append(v);delta.append(v-u);human.append(r["participant"])
    def summarize(values):
        return group_summary(values,human)
    return dict(seed=meta["seed"],steps=meta["steps"],synthetic=meta["synthetic"],width=p.size(-1),
                train_counts=count.tolist(),validation_bins=int(ok.sum()),pred_norm=mean_norm(p,ok),
                target_norm=mean_norm(t,ok),oracle_centered_cos_distance=float(centered_diff[ok].mean()),
                pred_unit_dispersion=describe(a.numpy(),ok.numpy()),
                target_unit_dispersion=describe(b.numpy(),ok.numpy()),
                model_U=summarize(model),horizon_only_U=summarize(base),horizon_only_minus_model_U=summarize(delta))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest',type=Path)
    parser.add_argument('runs',nargs='+',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    out={}
    for path in args.runs:
        if path.name in out:
            raise ValueError('run folder names must be unique')
        out[path.name]=check(path,args.manifest)
    print(json.dumps(out,indent=2,allow_nan=False))
