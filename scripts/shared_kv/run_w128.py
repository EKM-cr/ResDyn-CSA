"""Small-scale CSA prefill comparison. No index pruning at S=256, m=4, k=512."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.nn import functional as F

import reference as ref
from copy_fast_ops import shift
from run_copy_paired import Trainer, configure

S, B, STEPS = 256, 16, 4000
SEEDS = (42, 1337, 2026, 3407, 12345)
PROBES = (500, 1000, 2000, 3000, STEPS)


class Stream:
    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.gen = torch.Generator().manual_seed(seed)
        self.col = torch.arange(S)[None]

    def next(self):
        r = self.rng.randrange
        p, length, gap = torch.tensor([(r(16), r(16, 65), r(104)) for _ in range(B)]).T.unsqueeze(2)
        source = p + 2
        end = source + length
        target = end + 1 + gap
        j = self.col
        noise = torch.randint(512, (B, S), generator=self.gen)
        copied = noise.gather(1, (source + j - target).clamp(0, S-1))
        x = torch.where(j > target, copied.roll(1, 1), noise)
        x[:, 0] = 512
        x.masked_fill_(j == p + 1, 513)
        x.masked_fill_(j == end, 514)
        x.masked_fill_(j == target, 515)
        x.masked_fill_(j >= target + length, 516)
        y = copied.masked_fill((j < target) | (j >= target + length), -100)
        return torch.stack((x, y)), (target-source).flatten()


def norm(width):
    return nn.RMSNorm(width, eps=1e-6)


def linear(d, h):
    return nn.Linear(d, h, bias=False)


class Mixer(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.wqa, self.qn, self.wqb = linear(128, 64), norm(64), linear(64, 256)
        self.local, self.ln = linear(128, 64), norm(64)
        self.cn = norm(64)
        self.sink = nn.Parameter(torch.zeros(4))
        self.group = nn.Parameter(torch.empty(2, 64, 128))
        nn.init.normal_(self.group, std=.02)
        self.wo = linear(128, 128)
        # Construct a common superset, retaining the same current-block projections.
        self.current = linear(128, 128)
        self.previous = linear(128, 128)
        self.bias = nn.Parameter(torch.zeros(4, 64))
        self.prev_bias = nn.Parameter(torch.zeros(4, 64))
        self.mix = ref.NonDestructiveResDynShift(128, lag_seed=.15)
        t = torch.arange(S)
        local = (t[:, None] >= t) & ((t[:, None]//4 == t//4) if variant else (t[:, None]-t < 128))
        comp = t[:, None] >= t[3::4]
        assert comp.size(1) <= 512
        self.register_buffer('mask', ~torch.cat([local, comp], 1))
        # Flash compression RoPE. For 16 channels the YaRN ramp spans indices 3..7.
        i = torch.arange(8).float()
        ramp = ((i-3)/4).clamp(0, 1)
        phase = torch.outer(t.float(), (1-ramp+ramp/16) / (160000. ** (i/8)))
        self.register_buffer('cos', phase.cos()[None, None])
        self.register_buffer('sin', phase.sin()[None, None])

    def rotate(self, x, stride=1, sign=1):
        c, s = self.cos[:, :, ::stride], sign*self.sin[:, :, ::stride]
        a, b = x[..., -16::2].float(), x[..., -15::2].float()
        z = torch.stack((a*c-b*s, a*s+b*c), -1).flatten(-2)
        return torch.cat((x[..., :-16], z.to(x.dtype)), -1)

    def pool(self, x):
        with torch.autocast(x.device.type, enabled=False):
            x = x.float().reshape(-1, S//4, 4, 128)
            v, g = self.current(x).chunk(2, -1)
            g = g + self.bias
            if not self.variant:
                a, b = self.previous(x[:, :-1]).chunk(2, -1)
                pad = (0, 0, 0, 0, 1, 0)
                v = torch.cat((F.pad(a, pad), v), 2)
                g = torch.cat((F.pad(b+self.prev_bias, pad, value=-torch.inf), g), 2)
            return self.cn((v*g.softmax(2)).sum(2))

    def forward(self, x):
        if self.variant:
            u = x.transpose(0, 1).contiguous()
            x = (shift(self.mix, u) if u.is_cuda else self.mix(u)).transpose(0, 1)
        q = self.wqb(self.qn(self.wqa(x))).view(-1, S, 4, 64).transpose(1, 2)
        q = self.rotate(F.rms_norm(q, (64,), eps=1e-6))
        loc = self.rotate(self.ln(self.local(x))[:, None])
        comp = self.rotate(self.pool(x)[:, None], 4)
        kv = torch.cat([loc.to(q.dtype), comp.to(q.dtype)], 2)
        score = (q @ kv.transpose(-2, -1)).float().mul_(.125).masked_fill_(self.mask, -torch.inf)
        sink = self.sink[None, :, None, None].expand(x.size(0), 4, S, 1)
        p = torch.cat([score, sink], -1).softmax(-1)[..., :-1]
        o = self.rotate(p.to(kv.dtype) @ kv, sign=-1)
        o = o.transpose(1, 2).reshape(-1, S, 2, 128)
        return self.wo(torch.einsum('btgi,gri->btgr', o, self.group).flatten(2))


class Block(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.n1, self.n2 = norm(128), norm(128)
        self.attn = Mixer(variant)
        self.ff = ref.SwiGLUMatched(128, 384)

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.ff(self.n2(x))


class Model(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.embed = nn.Embedding(517, 128)
        self.layers = nn.Sequential(*(Block(variant) for _ in range(4)))
        self.norm = norm(128)
        self.apply(ref.SharedInvRoPELM._init_base)
        for layer in self.layers:
            m = layer.attn
            m.mix.reset_special_inits()
            if variant:
                del m.previous, m.prev_bias
            else:
                del m.mix

    def forward(self, x):
        z = self.norm(self.layers(self.embed(x)))
        return F.linear(z, self.embed.weight), z.new_zeros(())


def common(model):
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        if not any(k in name for k in ('.mix.', '.previous.', '.prev_bias')):
            h.update(name.encode())
            h.update(p.detach().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def evaluate(model, seed, n):
    data = Stream(seed)
    counts = torch.zeros(2, 4, device='cuda', dtype=torch.long)
    assert n % B == 0
    for _ in range(n//B):
        batch, lag = data.next()
        x, y = batch.cuda().unbind()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            pred = model(x)[0].argmax(-1)
        mask = y != -100
        ok = (pred == y) & mask
        measures = torch.stack([ok.sum(1), mask.sum(1), (ok | ~mask).all(1),
                                torch.ones_like(x[:, 0])], -1)
        near = lag.cuda() < 128
        counts.add_(torch.stack([(measures * flag[:, None]).sum(0) for flag in (near, ~near)]))
    return dict(zip(('inside', 'outside'), counts.tolist()))


def run(name, seed, out, extend=False):
    torch.manual_seed(seed)
    model = Model(name == 'resdyn')
    fingerprint = common(model)
    train = Trainer(model.cuda())
    data = Stream(seed+1000000)
    digest = hashlib.sha256()
    trajectory = {}
    finite = torch.ones((), device='cuda', dtype=torch.bool)
    start = time.perf_counter()
    steps = 8000 if extend else STEPS
    for step in range(1, steps+1):
        batch, _ = data.next()
        digest.update(batch.numpy().tobytes())
        stats = train.step(batch, ref.get_lr(step, STEPS))
        finite.logical_and_(stats.isfinite().all())
        if step in PROBES or step in (6000, 8000):
            if not finite.item():
                raise FloatingPointError(step)
            trajectory[step] = evaluate(model, 9999, 512)
            if extend and step == STEPS:
                midpoint = evaluate(model, 12345, 4096)
                midpoint_digest = digest.hexdigest()
            print(name, seed, step, trajectory[step], round(time.perf_counter()-start, 1), flush=True)
    final = evaluate(model, 12345, 4096)
    assert all(p.grad is not None for p in model.parameters())
    assert all(int(state['step'].item()) == steps for state in train.opt.state.values())
    result = dict(model=name, seed=seed, steps=steps, batch=B, seq=S, data_seed=seed+1000000,
                  probe_seed=9999, eval_seed=12345, params=sum(p.numel() for p in model.parameters()),
                  common_init_sha256=fingerprint, batches_sha256=digest.hexdigest(),
                  trajectory=trajectory, final=final, torch_version=torch.__version__,
                  peak_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20, 1))
    if extend:
        result.update(midpoint=midpoint, midpoint_sha256=midpoint_digest)
    with out.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(out, final, result['peak_reserved_mib'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=('csa', 'resdyn'), default=['csa', 'resdyn'])
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--output', type=Path, default=Path('w128'))
    parser.add_argument('--extend', action='store_true', help='Continue at the LR floor to step 8000')
    args = parser.parse_args()
    configure()
    torch.cuda.set_per_process_memory_fraction(2*1024**3/torch.cuda.get_device_properties(0).total_memory)
    args.output.mkdir(exist_ok=True, parents=True)
    for seed in args.seeds:
        for name in args.models:
            suffix = '_8k' if args.extend else ''
            out = args.output / f'{name}_{seed}{suffix}.json'
            if out.exists():
                raise FileExistsError(out)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            with torch.cuda.stream(torch.cuda.Stream()):
                run(name, seed, out, args.extend)
            torch.cuda.synchronize()
