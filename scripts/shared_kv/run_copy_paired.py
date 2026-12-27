"""Paired, serial A/B/C/D runs for the shared-KV variable-lag Copy experiment.

Example: python run_copy_paired.py --seeds 42 1337 2026 --configs A B C D
Only writes new results to copy_paired/. No modification of the original suite.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

import reference as ref
from copy_fast_ops import optimize
from reference import SEQ_PAD_LEN

CONFIGS = {name[0]: name for name in ref.CONFIGS}
PROBE = (50, 150, 300, 500, 750, 1000, 1500, 2000, 2500, 3000, 3500, 4000)
ISO = (500, 750, 1000, 4000)


def configure():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for Triton")
    torch.set_num_threads(1)
    # Reserve headroom for CUDA libraries and the context outside PyTorch's pool.
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1., 8 * 1024**3 / total))
    if torch.cuda.mem_get_info()[0] < 4 * 1024**3:
        raise RuntimeError("Insufficient currently free GPU memory")


def paired_model(key, seed):
    # Construct the same superset in every cell, then drop the unused module.
    # This preserves identical shared weights across Shift and No-Shift.
    window, use_shift = ref.CONFIGS[CONFIGS[key]]
    torch.manual_seed(seed)
    model = ref.SharedInvRoPELM(window, True)
    if not use_shift:
        for block in model.blocks:
            block.mixer.short_conv = None
    return model


class CopyStream:
    """Independent RNGs. One contiguous CPU draw in the reference P,A,Q order."""
    def __init__(self, seed, batch=32):
        self.batch = batch
        self.rng = random.Random(seed)
        self.gen = torch.Generator().manual_seed(seed)
        self.col = torch.arange(SEQ_PAD_LEN)[None]

    def next(self):
        draw = self.rng.randint
        lengths = [(draw(0, 15), draw(16, 64), draw(0, 23)) for _ in range(self.batch)]
        p, length, q = torch.tensor(lengths).T.unsqueeze(-1)
        count = p + length + q
        offset = count.cumsum(0) - count
        tokens = torch.randint(512, (int(count.sum()),), generator=self.gen)
        j = self.col
        source = p + 2
        end = source + length
        target = end + q + 1
        # j-1, j-2 and j-3 index the three random segments.
        i = j - 1 - (j >= source).long() - (j > end).long()
        i = torch.where(j > target, p + j - target - 1, i)
        x = tokens[(offset + i).clamp_(0, tokens.numel()-1)]
        x[:, 0] = 512
        x.masked_fill_(j == p + 1, 513)
        x.masked_fill_(j == end, 514)
        x.masked_fill_(j == target, 515)
        x.masked_fill_(j >= target + length, 516)
        y = tokens[(offset + p + j - target).clamp_(0, tokens.numel()-1)]
        y.masked_fill_((j < target) | (j >= target + length), -100)
        return torch.stack((x, y))


class Trainer:
    """Capture forward/backward, clipping and AdamW. Warm-up steps count as training."""
    def __init__(self, model, graph=True, reference=False):
        self.model = model.train()
        self.graph_mode = graph
        self.graph = None
        self.steps = 0
        self.lr = torch.tensor(0.002, device='cuda')
        self.reference = reference
        if reference:
            assert not graph
            self.opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=.01)
        else:
            self.opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=.01,
                                         fused=True, capturable=True)

    def _update(self):
        self.opt.zero_grad(set_to_none=True)
        x, y = self.batch.unbind()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits, il = self.model(x)
            ce = F.cross_entropy(logits.reshape(-1, 517), y.reshape(-1), ignore_index=-100)
            loss = ce + 0.5 * il
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.)
        self.opt.step()
        return torch.stack((ce.detach(), il.detach(), norm.detach()))

    def step(self, batch, lr):
        if not self.steps:
            self.batch = torch.empty_like(batch, device='cuda')
        if batch.shape != self.batch.shape or batch.dtype != torch.long:
            raise ValueError('Expected a fixed shape long batch')
        self.batch.copy_(batch, non_blocking=True)
        if self.reference:
            self.opt.param_groups[0]['lr'] = lr
        else:
            self.lr.fill_(lr)
        self.steps += 1
        if not self.graph_mode or self.steps <= 3:
            return self._update()
        if self.graph is None:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.stats = self._update()
            # The probe clears parameter .grad attributes. Keep replay storage alive.
            self.graph_grads = tuple(p.grad for p in self.model.parameters())
        self.graph.replay()
        return self.stats


def run(key, seed, steps, graph, data_seed, output, exclude_pad_kl=False):
    model = paired_model(key, seed)
    common = hashlib.sha256()
    for name, p in model.named_parameters():
        if 'short_conv' not in name:
            common.update(p.detach().numpy().tobytes())
    model = optimize(model.cuda(), exclude_pad_kl)
    train = Trainer(model, graph)
    data = CopyStream(data_seed)
    probe = ref.build_fixed_probe_batches(512)
    iso, _, _ = ref.build_paired_iso_distance_probe()
    z = torch.randn(32, 2, 4, 32, device='cuda')
    rope = model.blocks[0].mixer.rope
    error = (ref.apply_inverse_rope(rope, rope(z)) - z).abs().max().item()
    if not error < 1e-5:
        raise ValueError('RoPE round trip failed')
    traj, distances = {}, {}
    digest = hashlib.sha256()
    start = time.perf_counter()
    finite = torch.ones((), device='cuda', dtype=torch.bool)
    for step in range(1, steps+1):
        batch = data.next()
        digest.update(batch.numpy().tobytes())
        stats = train.step(batch, ref.get_lr(step, steps))
        finite.logical_and_(stats.isfinite().all())
        if step in PROBE or step == steps:
            if not finite.item():
                raise FloatingPointError(f'Nonfinite training statistics by step {step}')
            snap = ref.probe_snapshot(model, probe, 517)
            traj[str(step)] = snap
            if step in ISO:
                distances[str(step)] = ref.eval_paired_probe(model, iso)
            print(key, seed, step, snap['acc'], 'comp_grad', snap['comp_kv_grad_sq_share_pct'],
                  flush=True)
    final = ref.eval_800(model)
    if any(int(state['step'].item()) != steps for state in train.opt.state.values()):
        raise RuntimeError('Incorrect number of AdamW steps')
    win, enabled = ref.CONFIGS[CONFIGS[key]]
    result = dict(config=CONFIGS[key], seed=seed, data_seed=data_seed, steps=steps,
                  common_init_sha256=common.hexdigest(), batches_sha256=digest.hexdigest(),
                  window_size=win, use_shift=enabled, overlap=False, indexer_overlap=True,
                  shared_kv=True, inverse_rope_output=True, inv_rope_err=error,
                  exclude_pad_kl=exclude_pad_kl, iso_seed=20260,
                  params=sum(p.numel() for p in model.parameters()), graph=graph,
                  torch_version=torch.__version__, probe_seed=9999, eval_seed=12345,
                  batch_size=32, time_s=round(time.perf_counter()-start, 2),
                  peak_reserved_mib=round(torch.cuda.max_memory_reserved()/2**20, 1),
                  trajectory=traj, iso_distance=distances, final_800=final)
    payload = json.dumps(result, indent=2, allow_nan=False)
    with output.open('x', encoding='utf-8') as f:
        f.write(payload)
    print(output, final, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configs', choices=CONFIGS, nargs='+', default=list(CONFIGS))
    parser.add_argument('--seeds', type=int, nargs='+', required=True)
    parser.add_argument('--steps', type=int, default=4000)
    parser.add_argument('--no-graph', action='store_true')
    parser.add_argument('--exclude-pad-kl', action='store_true',
                        help='Ablation only: exclude PAD queries from the auxiliary Indexer loss')
    parser.add_argument('--output', type=Path, default=Path('copy_paired'))
    args = parser.parse_args()
    if not 1 <= args.steps <= 4000:
        parser.error('steps must be in [1,4000]')
    configure()
    args.output.mkdir(exist_ok=True, parents=True)
    for seed in args.seeds:
        # Disjoint from the evaluation seeds even when a user picks one of them.
        data_seed = seed + 1_000_000
        if not 0 <= seed < 2**63 - 1_000_000:
            parser.error('Expected a nonnegative seed below 2^63 - 1000000')
        for key in args.configs:
            suffix = '_nonpad' if args.exclude_pad_kl else ''
            out = args.output / f'{key}_s{seed}_{args.steps}_{"eager" if args.no_graph else "graph"}{suffix}.json'
            if out.exists():
                raise FileExistsError(f'Refusing to overwrite {out}')
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            with torch.cuda.stream(torch.cuda.Stream()):
                run(key, seed, args.steps, not args.no_graph, data_seed, out, args.exclude_pad_kl)
            torch.cuda.synchronize()


if __name__ == '__main__':
    main()
