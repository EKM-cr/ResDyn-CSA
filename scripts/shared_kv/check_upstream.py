"""Optional CPU prefill check against a pinned, user-supplied Flash model.py."""
import argparse
import ast
from functools import lru_cache
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from run_w128 import Model, S

SHA = 'ce962f1face79d4f633d36436576214057a7e11443c9789935e1deb5c6cd1d71'


def attention(q, kv, sink, indices, scale):
    # Substitute only the sparse kernel with a float32 gather plus softmax.
    assert (indices >= 0).sum(-1)[0].tolist() == [min(i,128)+i//4 for i in range(1,S+1)]
    b = torch.arange(len(kv))[:,None,None]
    selected = kv[b, indices.long().clamp_min(0)]
    logits = torch.einsum('bthd,btkd->bthk', q, selected)*scale
    logits.masked_fill_(indices[:, :, None, :] < 0, -torch.inf)
    all_scores = torch.cat([logits, sink[None,None,:,None].expand(*q.shape[:-1],1)], -1)
    return torch.einsum('bthk,btkd->bthd', all_scores.softmax(-1)[..., :-1], selected).contiguous()


def reference(source):
    # Do not import the checkpoint's distributed runtime or its native extensions.
    data = source.read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError('Expected inference/model.py from Flash revision 60d8d70')
    keep = {'Attention', 'Compressor', 'Indexer', 'RMSNorm', 'apply_rotary_emb',
            'get_window_topk_idxs', 'precompute_freqs_cis'}
    module = ast.parse(data)
    module.body = [x for x in module.body if isinstance(x,(ast.FunctionDef,ast.ClassDef)) and x.name in keep]
    def fp32(d,h,dtype=None):
        return nn.Linear(d,h,bias=False)
    def identity(x,*args):
        return x
    env = dict(torch=torch, nn=nn, F=F, math=math, lru_cache=lru_cache, world_size=1,
               Linear=fp32, ColumnParallelLinear=fp32, RowParallelLinear=fp32,
               ModelArgs=SimpleNamespace, sparse_attn=attention, rotate_activation=identity,
               fp4_act_quant=identity, act_quant=identity, fp4_block_size=32,
               scale_fmt=None, scale_dtype=None)
    exec(compile(module, str(source), 'exec'), env)
    return env['Attention']


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    upstream = reference(parser.parse_args().source)
    torch.set_num_threads(1)
    args = SimpleNamespace(dim=128, n_heads=4, q_lora_rank=64, o_lora_rank=64, head_dim=64,
                           rope_head_dim=16, o_groups=2, window_size=128, compress_ratios=[4],
                           norm_eps=1e-6, max_seq_len=S, max_batch_size=2, original_seq_len=65536,
                           compress_rope_theta=160000, rope_factor=16, beta_fast=32, beta_slow=1,
                           index_topk=512, index_n_heads=4, index_head_dim=32)
    for seed in [42,1337,2026]:
        torch.manual_seed(seed)
        m = Model(False).layers[0].attn
        m.bias.normal_()
        m.prev_bias.normal_()
        m.sink.normal_()
        u = upstream(0,args)
        u.indexer.compressor.ape.normal_()
        u.attn_sink.copy_(m.sink)
        for a,b in [(u.wq_a,m.wqa), (u.wq_b,m.wqb), (u.q_norm,m.qn), (u.wkv,m.local),
                    (u.kv_norm,m.ln), (u.wo_b,m.wo), (u.compressor.norm,m.cn)]:
            a.weight.copy_(b.weight)
        u.wo_a.weight.copy_(m.group.flatten(0,1))
        u.compressor.ape.copy_(torch.cat([m.prev_bias,m.bias],1))
        u.compressor.wkv.weight.copy_(torch.cat([m.previous.weight[:64], m.current.weight[:64]]))
        u.compressor.wgate.weight.copy_(torch.cat([m.previous.weight[64:], m.current.weight[64:]]))
        x = torch.randn(2,S,128)
        a,b = m(x),u(x,0)
        torch.testing.assert_close(a,b,rtol=1e-4,atol=2e-6)
        print(seed, 'max abs output difference', (a-b).abs().max().item())


if __name__ == '__main__':
    main()
