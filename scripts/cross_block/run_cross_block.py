"""Reproduce Appendix A: cross-block transfer-record training, ridge probes, and L1 KV-slot transplant."""
import argparse
import csv
import gc
import hashlib
import itertools
import json
import math
import sys
import time
from pathlib import Path
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / 'scripts' / 'shared_kv'))
import run_w128 as ref

S, N_SLOTS, V = 256, 8, 128
WHO, ID, CODE = 0, 1, 2
TASKS = ('role', 'direct', 'composed')
SEEDS = (42, 123, 2026)
ARCHS = ('pool', 'resdyn')
TRAIN_PROBE = 2048
TEST_PROBE = 768
PROBE_WIDTHS = [16, 32, 32, 48, 48, 2, 48, 48]


def digest(v: torch.Tensor) -> str:
    return hashlib.sha256(v.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def pct(v: torch.Tensor) -> float:
    return float(v.double().mean() * 100.0)


# --- Transfer-record synthetic data generator (N=4 active records, postfix layout) ---

def make_base(n: int, seed: int, device='cpu'):
    g = torch.Generator(device=device).manual_seed(seed)

    def sample(size, count):
        return torch.rand((n, size), generator=g, device=device).argsort(1)[:, :count]

    def draw(high, *dims):
        return torch.randint(high, (n, *dims), generator=g, device=device)

    people = sample(32, 16) + 16
    order = sample(8, 8)
    a = order % 4
    b = (a + 1 + order // 4) % 4
    flip = draw(2, 8).bool()
    high = torch.stack(
        [people.gather(1, torch.where(flip, b, a)), people.gather(1, torch.where(flip, a, b))], 2
    )
    return dict(
        events=sample(16, N_SLOTS),
        people=people.reshape(n, N_SLOTS, 2),
        high=high,
        codes=(sample(48, 16) + 48).reshape(n, N_SLOTS, 2),
        direction=draw(2, N_SLOTS),
        style=draw(3, N_SLOTS),
        order=sample(N_SLOTS, N_SLOTS),
        task=draw(3, N_SLOTS),
        sel=draw(2, N_SLOTS),
        collision=draw(2, 1),
        phase=draw(2, 1),
        complexity=draw(2, 1),
        noise=draw(16, S) + 96,
    )


def draws(size: int, seed: int, device='cpu'):
    d = make_base(size, seed, device)
    g = torch.Generator(device=device).manual_seed(7000000 + seed)
    d['perm7'] = torch.rand((size, 7), device=device, generator=g).argsort(1) + 1
    return d


def pack_raw(d, collision=None, phase=None, style=None, task=None):
    n = len(d['events'])
    device = d['events'].device
    rows = torch.arange(n, device=device)[:, None]
    i = torch.arange(N_SLOTS, device=device)[None, :]

    def override(k, v):
        return d[k] if v is None else torch.full_like(d[k], v)

    high = override('collision', collision)
    ph = override('phase', phase)
    people = torch.where(high.bool()[:, :, None], d['high'], d['people'])
    codes = d['codes']
    direction = d['direction']
    if style is None:
        f = d['style'] * d['complexity']
    elif style == 'mixed':
        f = d['style']
    else:
        f = torch.full_like(d['style'], int(style))
    verb = 112 + 2 * (f % 2) + direction
    base = 4 + 8 * i + ph * 2
    x = d['noise'].clone()
    x[rows, base - 2] = d['events']
    x[rows, base - 1] = torch.where(f < 2, verb, 116)
    x[rows, base] = people[:, :, 0]
    x[rows, base + 1] = codes[:, :, 0]
    x[rows, base + 2] = people[:, :, 1]
    x[rows, base + 3] = codes[:, :, 1]
    x[rows, base + 4] = torch.where(f >= 2, verb, 116)

    order = d['order']
    sel = d['sel']
    t = override('task', task)
    person = people[rows, order, sel]
    side = sel ^ direction.gather(1, order)
    idx = torch.where(t == ID, sel, side)
    target = torch.where(t == WHO, people[rows, order, idx], codes[rows, order, idx])
    q = 208 + i * 4 + ph * 2
    x[rows, q] = 119 + t
    x[rows, q + 1] = torch.where(t == ID, person, 117 + sel)
    x[rows, q + 2] = d['events'].gather(1, order)
    x[rows, q + 3] = 122
    return x, q + 3, target, t


def postfix(z):
    x, p, y, t = z
    x = x.clone()
    r = torch.arange(len(x), device=x.device)[:, None]
    event = 2 + 8 * torch.arange(N_SLOTS, device=x.device)[None, :] + (p[:, 0:1] - 211)
    x[r, event], x[r, event + 7] = x[r, event + 7], x[r, event]
    x[r, p - 3], x[r, p - 2], x[r, p - 1], x[r, p] = x[r, p], x[r, p - 3], x[r, p - 2], x[r, p - 1]
    return x, p, y, t


def pack_n4(d, **opts):
    active = d['order'][:, :4]
    idx = torch.cat((torch.zeros_like(active[:, :1]), d['perm7'] % 4), dim=1)
    order = active.gather(1, idx)
    x, p, y, t = postfix(pack_raw(dict(d, order=order), **opts))
    dev = x.device
    start = 3 + 8 * torch.arange(8, device=dev)[None, :] + p[:, :1] - 211
    cols = start[:, :, None] + torch.arange(7, device=dev)
    rows = torch.arange(len(x), device=dev)[:, None, None]
    keep = torch.zeros_like(d['order'], dtype=torch.bool).scatter_(1, active, True)
    x[rows, cols] = torch.where(keep[:, :, None], x[rows, cols], d['noise'][rows, cols])
    return x, p, y, t


def training_batches(steps=10000, batch=24, first_seed=100000, device='cuda'):
    parts = []
    for start in range(0, steps, 250):
        z = pack_n4(draws(min(250, steps - start) * batch, first_seed + start, device))
        parts.append(tuple(q.reshape(-1, batch, q.size(-1)) for q in z))
    return tuple(torch.cat(a) for a in zip(*parts))


# --- Model (shared K=V, disjoint 4-token pool, current-block prefix, with or without shift) ---

def pool_only_forward(self, x):
    q = self.wqb(self.qn(self.wqa(x))).view(-1, S, 4, 64).transpose(1, 2)
    q = self.rotate(F.rms_norm(q, (64,), eps=1e-6))
    loc = self.rotate(self.ln(self.local(x))[:, None])
    comp = self.rotate(self.pool(x)[:, None], 4)
    kv = torch.cat([loc.to(q.dtype), comp.to(q.dtype)], 2)
    score = (q @ kv.transpose(-2, -1)).float().mul_(0.125).masked_fill_(self.mask, -torch.inf)
    sink = self.sink[None, :, None, None].expand(x.size(0), 4, S, 1)
    p = torch.cat([score, sink], -1).softmax(-1)[..., :-1]
    o = self.rotate(p.to(kv.dtype) @ kv, sign=-1)
    o = o.transpose(1, 2).reshape(-1, S, 2, 128)
    return self.wo(torch.einsum('btgi,gri->btgr', o, self.group).flatten(2))


class Reader(ref.Model):
    def __init__(self, arch: str):
        super().__init__(True)
        self.embed = nn.Embedding.from_pretrained(self.embed.weight[:V].detach().clone(), freeze=False)
        if arch == 'pool':
            for layer in self.layers:
                del layer.attn.mix
                layer.attn.forward = MethodType(pool_only_forward, layer.attn)
        elif arch != 'resdyn':
            raise ValueError(f'unknown arch: {arch}')

    def forward(self, x, pos):
        h = self.layers(self.embed(x))
        return F.linear(self.norm(h.gather(1, pos[..., None].expand(-1, -1, 128))), self.embed.weight).float()


def shared_signature(m: nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in m.named_parameters():
        if '.attn.mix.' not in k:
            h.update(k.encode())
            h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def features(attn, x):
    if not hasattr(attn, 'mix'):
        return x
    u = x.transpose(0, 1).contiguous()
    h = ref.shift(attn.mix, u) if u.is_cuda else attn.mix(u)
    return h.transpose(0, 1)


# --- Training ---

def train_model(arch: str, seed: int, out_dir: Path, steps=10000, batch=24, lr_max=0.001):
    ckpt = out_dir / 'checkpoints' / f'{arch}_n4_{seed}.pt'
    meta_path = ckpt.with_suffix('.json')
    if ckpt.exists():
        print(f'[skip] {ckpt} already exists', flush=True)
        return ckpt
    ckpt.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(seed)
    m = Reader(arch).cuda()
    stream = training_batches(steps, batch, 100000, 'cuda')
    meta = dict(
        arch=arch,
        seed=seed,
        steps=steps,
        batch=batch,
        lr=lr_max,
        params=sum(p.numel() for p in m.parameters()),
        shared_init=shared_signature(m),
        train=[digest(v) for v in stream],
    )
    lr = torch.tensor(lr_max, device='cuda')
    opt = torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=0.01, capturable=True, fused=True)
    buf = [torch.empty_like(v[0]) for v in stream[:3]]

    def update():
        x, p, y = buf
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = m(x, p)
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        return torch.stack((loss.detach(), norm.detach()))

    finite = torch.ones((), device='cuda', dtype=torch.bool)
    t0 = time.perf_counter()
    graph = None
    for t in range(1, steps + 1):
        for dest, src in zip(buf, stream):
            dest.copy_(src[t - 1])
        lr.fill_(lr_max * (t / 200 if t <= 200 else 0.55 + 0.45 * math.cos(math.pi * (t - 200) / (steps - 200))))
        if t <= 3:
            stats = update()
        else:
            if t == 4:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                    stats = update()
            graph.replay()
        finite.logical_and_(stats.isfinite().all())
        if t in (1000, 5000, steps):
            assert finite.item(), 'non-finite training state'
            print(f'train {arch} s={seed} step={t} loss={float(stats[0]):.4f} elapsed={time.perf_counter()-t0:.1f}s', flush=True)

    meta['seconds'] = time.perf_counter() - t0
    torch.save(m.state_dict(), ckpt)
    meta_path.write_text(json.dumps(meta, indent=2), encoding='utf8')
    del m, stream, opt, graph
    gc.collect()
    torch.cuda.empty_cache()
    return ckpt


# --- Evaluation 1: Model accuracy by offset (counts/{arch}_n4_{seed}.csv) ---

@torch.inference_mode()
def eval_counts(m: nn.Module, arch: str, seed: int, out_dir: Path):
    d = draws(384, 970031, 'cuda')

    def infer(x, p):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return torch.cat([m(a, b) for a, b in zip(x.split(96), p.split(96))])

    rows = []
    for h, phase, style in itertools.product((0, 1), (0, 1), ('mixed', 3)):
        opts = dict(collision=h, phase=phase, style=style)
        z = pack_n4(d, **opts)
        w = pack_n4(dict(d, sel=1 - d['sel']), **opts)
        alt = None
        if style == 'mixed':
            order = d['order'].clone()
            order[:, :2] = order[:, :2].flip(1)
            alt = pack_n4(dict(d, order=order), **opts)
        x, p, y, t = z
        pred = infer(x, p).argmax(-1)
        other = w[2]
        pred2 = infer(w[0], p).argmax(-1)
        ok = pred == y
        masks = torch.stack([ok, (pred == y) | (pred == other), ok & (pred2 == other)], -1).cpu()
        task = t.cpu()
        first = torch.arange(8)[None, :] == 0
        if alt is not None:
            eligible = (y[:, 0] != alt[2][:, 0]).cpu()
            idok = (ok[:, 0] & (infer(alt[0], p).argmax(-1)[:, 0] == alt[2][:, 0])).cpu()
        for k, name in enumerate(TASKS):
            for part in ('all', 'first'):
                sel = (task == k) & first if part == 'first' else (task == k)
                correct, inside, both = masks[sel].sum(0).tolist()
                id_n = id_both = 0
                if alt is not None and part == 'first' and k != ID:
                    use = sel[:, 0] & eligible
                    id_n = int(use.sum())
                    id_both = int(idok[use].sum())
                rows.append(dict(
                    **opts, part=part, task=name, total=int(sel.sum()),
                    correct=correct, in_pair=inside, both=both, id_n=id_n, id_both=id_both,
                ))
    dst = out_dir / 'counts' / f'{arch}_n4_{seed}.csv'
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open('w', encoding='utf8', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


# --- Evaluation 2: Linear ridge probes on Layer-1 KV slots (slots.csv) ---

def fixture_fields(phase: int):
    xy = []
    for size, seed in [(TRAIN_PROBE, 573148), (TEST_PROBE, 911405)]:
        d = draws(size, seed, 'cuda')
        x, p, y, t = pack_n4(d, phase=phase, style='mixed')
        start = 3 + 2 * phase + 8 * torch.arange(8, device=x.device)
        loc = start[None, :] + torch.arange(7, device=x.device)[:, None]
        xx = x[:, loc].transpose(1, 2)
        verb = torch.where(xx[:, :, 0] == 116, xx[:, :, 5], xx[:, :, 0])
        keep = xx[:, :, 6] < 16
        codes = xx[:, :, [2, 4]] - 48
        byrole = torch.where((verb % 2 == 1)[:, :, None], codes.flip(2), codes)
        fields = torch.cat((xx[:, :, 6:7], xx[:, :, [1, 3]] - 16, codes, verb.unsqueeze(2) % 2, byrole), 2)
        fields[~keep] = 0
        xy.append((x, fields, keep))
    return tuple(torch.cat(v) for v in zip(*xy))


def design_l1(m: nn.Module, x: torch.Tensor, phase: int):
    b = m.layers[0]
    a = b.attn
    j = torch.arange(8, device=x.device) * 2 + phase
    slots = j[:, None] + torch.arange(3 - phase, device=x.device)[None, :]
    items = slots[:, :, None] * 4 + torch.arange(4, device=x.device)
    cache = {}
    for xx in x.split(64):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            original = b.n1(m.embed(xx))
            h = features(a, original)
            with torch.autocast('cuda', enabled=False):
                v, g = a.current(h.float()).chunk(2, -1)
                block = v.reshape(len(h), 64, 4, 64)
                weight = (g.reshape(len(h), 64, 4, 64) + a.bias).softmax(2)
                pooled = a.cn((block * weight).sum(2))
            kv = a.rotate(pooled[:, None], 4).to(torch.bfloat16)
            slot = a.rotate(kv, 4, sign=-1)[:, 0].float()
        for label, val in [('input', original[:, items]), ('shifted', h[:, items]), ('value', v[:, items]), ('kv', slot[:, slots])]:
            cache.setdefault(label, []).append(val.flatten(2).float())
    return {k: torch.cat(v) for k, v in cache.items()}


def ridge(f: torch.Tensor, labels: torch.Tensor, reg=0.001):
    a = f[:TRAIN_PROBE].flatten(0, 1)
    b = f[TRAIN_PROBE:].flatten(0, 1)
    mu = a.mean(0)
    a = a - mu
    y = labels.flatten(0, 1)
    ybar = y.mean(0)
    gram = a.T @ a
    gram.diagonal().add_(gram.diagonal().mean() * reg)
    w = torch.cholesky_solve(a.T @ (y - ybar), torch.linalg.cholesky(gram))
    return ((b - mu) @ w + ybar).view(TEST_PROBE, 8, -1)


@torch.no_grad()
def eval_slots(m: nn.Module, arch: str, seed: int, sets):
    rows = []
    for ph, (x, y, keep) in enumerate(sets):
        mats = design_l1(m, x, ph)
        labels = torch.cat([F.one_hot(y[:TRAIN_PROBE, :, i], w) for i, w in enumerate(PROBE_WIDTHS)], -1).float() * keep[:TRAIN_PROBE, :, None]
        kk = keep[TRAIN_PROBE:]
        for stage, f in mats.items():
            w = 64 if stage in ('value', 'kv') else 128
            g = f.view(len(f), 8, -1, w)
            for site, pos in [('code0', 5 - 2 * ph), ('code1', 7 - 2 * ph), ('id', 9 - 2 * ph)]:
                r = ridge(g[:, :, pos // 4 if stage == 'kv' else pos], labels)
                pred = torch.stack([t.argmax(-1) for t in r.split(PROBE_WIDTHS, -1)], 2)
                ok = (pred == y[TRAIN_PROBE:])[kk]
                rows.append(dict(
                    n=4, arch=arch, seed=seed, phase=ph, stage=stage, site=site,
                    person0=pct(ok[:, 1]), person1=pct(ok[:, 2]), code0=pct(ok[:, 3]), code1=pct(ok[:, 4]),
                    pair0=pct(ok[:, 1] & ok[:, 3]), pair1=pct(ok[:, 2] & ok[:, 4]),
                    id=pct(ok[:, 0]), direction=pct(ok[:, 5]),
                    id_plus0=pct(ok[:, 0] & ok[:, 3]), id_plus1=pct(ok[:, 0] & ok[:, 4]),
                    both_pairs=pct(ok[:, 1:5].all(-1)),
                ))
    return rows


# --- Evaluation 3: Layer-1 single-slot KV transplant (trace_code.csv) ---

def counterfactual_fixture(count=192, seed=394591, device='cuda'):
    d = draws(count, seed, device)
    idx = torch.arange(count, device=device)[:, None]
    d.update(phase=idx % 2, collision=(idx // 2) % 2)
    fst = d['order']
    seq = []
    for order, role in itertools.product([fst, torch.cat([fst[:, :2].flip(1), fst[:, 2:]], 1)], [0, 1]):
        x, p, y, t = pack_n4(dict(d, order=order, sel=torch.full_like(d['sel'], role)), style='mixed', task=2)
        p = p[:, :1]
        if seq:
            base = seq[0][0]
            x = base.scatter(1, p, x.gather(1, p)).scatter(1, p - 1, x.gather(1, p - 1))
        seq.append((x, p, y[:, :1], t[:, :1]))
    return [torch.cat(v) for v in zip(*seq)]


@torch.inference_mode()
def eval_transplant(m: nn.Module, arch: str, seed: int):
    x, p, y, _ = counterfactual_fixture()
    row = torch.arange(len(x), device=x.device)
    phase = (p[:, 0] - 211) // 2
    eid = (x[:, :80] == x.gather(1, p)).long().argmax(1)
    pos = (x[:, :80] == y).long().argmax(1)
    side = (pos - eid + 4) // 2
    codes = torch.arange(48, 96, device=x.device)
    seen = (x[:, :80, None] == codes).any(1)
    gen = torch.Generator(device=x.device).manual_seed(931052)
    new = torch.rand(seen.shape, device=x.device, generator=gen).masked_fill_(seen, -1).argmax(1) + 48
    donor = x.clone()
    donor[row, pos] = new

    seq, diff = [], []
    for ix in row.split(32):
        j = torch.arange(len(ix), device=x.device)
        batch = torch.cat((x[ix], donor[ix]))
        read = p[ix].repeat(2, 1)
        memo = []
        with torch.autocast('cuda', dtype=torch.bfloat16):
            cn = m.layers[0].attn.cn
            hook = cn.register_forward_hook(lambda mod, args, out: memo.append(out))
            orig, full = m(batch, read)[:, 0].argmax(-1).chunk(2)
            hook.remove()
            v, w = memo[0].float().chunk(2)
            block = pos[ix] // 4
            d = (w - v).square().sum(-1)
            diff.append(torch.stack([d[j, block], d[j, block + 1]], 1))
            preds = [orig, full]
            for slots in [(0,), (1,), (0, 1)]:
                def patch(mod, args, out, slots=slots):
                    z = out.clone()
                    for ofs in slots:
                        z[j, block + ofs] = memo[0][j + len(j), block + ofs]
                    return z
                hook = cn.register_forward_hook(patch)
                preds.append(m(batch, read)[:len(j), 0].argmax(-1))
                hook.remove()
            seq.append(torch.stack(preds))
    pred = torch.cat(seq, 1)
    delta = torch.cat(diff)
    rows = []
    for ph, who in itertools.product(range(2), repeat=2):
        mask = (phase == ph) & (side == who)
        out = pred[:, mask]
        hit = out == new[mask]
        frac = delta[mask, 1].sum() / delta[mask].sum()
        rows.append(dict(
            n=4, arch=arch, seed=seed, phase=ph, side=who, count=int(mask.sum()),
            accuracy=pct(out[0] == y[mask, 0]), new_before=pct(hit[0]),
            full=pct(hit[1]), same=pct(hit[2]), following=pct(hit[3]), both=pct(hit[4]),
            next_energy_pct=float(100.0 * frac),
            same_changed=pct(out[0] != out[2]), following_changed=pct(out[0] != out[3]),
        ))
    return rows


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf8', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description='Train and evaluate Appendix A cross-block models.')
    parser.add_argument('--output', type=Path, default=Path('cross_block_run'))
    parser.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    parser.add_argument('--archs', nargs='+', choices=ARCHS, default=list(ARCHS))
    parser.add_argument('--steps', type=int, default=10000)
    parser.add_argument('--eval-only', action='store_true', help='Skip training and evaluate existing checkpoints.')
    args = parser.parse_args()

    torch.set_num_threads(1)
    if not args.eval_only:
        for seed in args.seeds:
            for arch in args.archs:
                with torch.cuda.stream(torch.cuda.Stream()):
                    train_model(arch, seed, args.output, steps=args.steps)
                torch.cuda.synchronize()

    sets = [fixture_fields(ph) for ph in (0, 1)]
    slot_rows, trace_rows = [], []
    for arch in args.archs:
        for seed in args.seeds:
            ckpt = args.output / 'checkpoints' / f'{arch}_n4_{seed}.pt'
            m = Reader(arch).cuda().eval()
            m.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True), strict=True)
            eval_counts(m, arch, seed, args.output)
            slot_rows.extend(eval_slots(m, arch, seed, sets))
            trace_rows.extend(eval_transplant(m, arch, seed))
            del m
            gc.collect()
            torch.cuda.empty_cache()

    write_csv(args.output / 'slots.csv', slot_rows)
    write_csv(args.output / 'trace_code.csv', trace_rows)
    print(f'Done. Run: python scripts/cross_block/summarize_cross_block.py {args.output}', flush=True)


if __name__ == '__main__':
    main()
