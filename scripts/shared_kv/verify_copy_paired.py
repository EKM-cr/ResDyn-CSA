"""Run on one GPU: python verify_copy_paired.py --bench 20

Tests use the original model as the numerical reference, plus independent
causality, sampler, Indexer and optimizer checks. No result files written.
"""
import argparse
import gc
import hashlib
import json
import random
import statistics
import time

import torch
from torch.nn import functional as F

import run_copy_paired as run
from run_copy_paired import ref
import copy_fast_ops as ops


def check_data():
    for seed in (0, 42, 1000042):
        random.seed(seed)
        torch.manual_seed(seed)
        stream = run.CopyStream(seed)
        for _ in range(12):
            x, y, meta = ref.sample_hard_copy_batch(32, 512, 'cpu')
            assert torch.equal(stream.next(), torch.stack((x, y)))
            for a, b, (src, tgt, length, lag) in zip(x, y, meta):
                assert 17 <= lag == tgt-src <= 88
                assert a[tgt] == 515 and b.ne(-100).sum() == length
                assert torch.equal(a[src:src+length], b[tgt:tgt+length])
                assert torch.equal(a[tgt+1:tgt+length], b[tgt:tgt+length-1])
    models = [run.paired_model(k, 42) for k in 'ABCD']
    base = dict(models[0].named_parameters())
    for model in models[1:]:
        assert all(torch.equal(dict(model.named_parameters())[key], v) for key, v in base.items())
    assert not torch.equal(run.paired_model('B', 43).embed.weight, models[1].embed.weight)
    print('Sampler, labels, common initialization: passed', flush=True)


def check_indexer():
    # Independent dense oracle, including the first incomplete block and top-k pruning.
    torch.manual_seed(101)
    q = torch.randn(2, 4, 176, 16, device='cuda', requires_grad=True)
    k = torch.randn(2, 44, 16, device='cuda', requires_grad=True)
    w = torch.randn(2, 4, 176, device='cuda', requires_grad=True)
    vals, ix = ref.triton_lightning_indexer_topk(q, k, w, .25, 4, 32)
    causal = torch.arange(44, device='cuda')[None] < torch.arange(1, 177, device='cuda')[:, None] // 4
    dense = (torch.einsum('bhsd,bcd->bhsc', q, k).relu() * w[..., None]).sum(1) * .25
    dense = dense.masked_fill(~causal, -torch.inf)
    torch.testing.assert_close(vals, dense.topk(32, -1).values, rtol=1e-5, atol=2e-5)
    got = dense.gather(-1, ix)
    torch.testing.assert_close(vals, got, rtol=1e-5, atol=2e-5)
    mask = vals.isfinite()
    grad = torch.randn_like(vals).masked_fill(~mask, 0.)
    a = torch.autograd.grad(vals, (q, k, w), grad)
    b = torch.autograd.grad(got, (q, k, w), grad)
    for first, second in zip(a, b):
        torch.testing.assert_close(first, second, atol=4e-5, rtol=2e-5)
    blank = ops.masked_kl(vals, torch.zeros_like(mask), torch.zeros_like(vals))
    assert blank.item() == 0
    student = torch.randn(2, 4, 3, device='cuda', requires_grad=True)
    target = torch.rand_like(student)
    keep = torch.tensor([[1, 1, 1, 0], [1, 0, 0, 0]], dtype=torch.bool, device='cuda')
    masked = ops.masked_kl(student, torch.ones_like(student, dtype=torch.bool), target, keep)
    sub = target[keep]
    expected = F.kl_div(student[keep].log_softmax(-1), sub / sub.sum(-1, keepdim=True),
                        reduction='batchmean')
    torch.testing.assert_close(masked, expected)
    assert torch.autograd.grad(masked, student)[0][~keep].count_nonzero().item() == 0
    print('Triton Indexer vs dense PyTorch, causal top-k, empty KL: passed', flush=True)


def check_shift():
    op = run.paired_model('B', 12).blocks[0].mixer.short_conv.cuda()
    for length in (1, 3, 176):
        x = torch.randn(length, 3, 128, device='cuda', requires_grad=True)
        g = torch.randn_like(x)
        expected, actual = op(x), ops.shift(op, x)
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
        params = (x, *op.parameters())
        for a, b in zip(torch.autograd.grad(actual, params, g),
                        torch.autograd.grad(expected, params, g)):
            torch.testing.assert_close(a, b, rtol=2e-5, atol=4e-5)
    print('Shift forward/backward, including short prefixes: passed', flush=True)


def snapshot(model, x, y, amp):
    model.train().zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
        logits, aux, caps = model(x, return_captures=True)
        ce = F.cross_entropy(logits.reshape(-1, 517), y.flatten())
        loss = ce + 0.5 * aux
    loss.backward()
    grad = torch.cat([p.grad.flatten() for p in model.parameters()])
    branch = torch.stack([sum(c[k].grad.float().square().sum() for c in caps)
                          for k in ('kv_raw', 'kv_comp')])
    assert grad.isfinite().all() and (branch > 0).all()
    return logits.detach(), torch.stack([ce.detach(), aux.detach()]), grad, branch[1]/branch.sum()


def check_model(key):
    model = run.paired_model(key, 42).cuda()
    x, y = run.CopyStream(1000042, 8).next().cuda()
    oracle = [snapshot(model, x, y, amp) for amp in (False, True)]
    ops.optimize(model)
    for amp, (a, b, c, d) in zip((False, True), oracle):
        out, losses, grad, share = snapshot(model, x, y, amp)
        error = ((c-grad).norm() / c.norm()).item()
        logit_err = (out.float()-a.float()).abs().max().item()
        print(key, 'bf16' if amp else 'fp32', 'max logit diff', logit_err,
              'relative grad L2', error, 'share diff (pp)', 100*abs((share-d).item()), flush=True)
        assert error < (.008 if amp else .0001)
        assert logit_err < (.04 if amp else .0002)
        torch.testing.assert_close(losses, b, rtol=.0005 if amp else 1e-5, atol=1e-5)
        assert abs((share-d).item()) < (.002 if amp else .00002)
    model.eval()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        prefix = model(x)[0]
        for cut in (3, 4, 63, 64, 128, 135):
            changed = x.clone()
            changed[:, cut:] = (changed[:, cut:] + 311) % 512
            after = model(changed)[0]
            torch.testing.assert_close(prefix[:, :cut], after[:, :cut], rtol=0, atol=0)
    print(key, 'no future leakage at six boundaries', flush=True)


def check_replay(exclude_pad):
    # A zero-LR replay must leave weights unchanged. A later nonzero step must update them.
    model = ops.optimize(run.paired_model('B', 76).cuda(), exclude_pad)
    trainer = run.Trainer(model)
    stream = run.CopyStream(1000076)
    for _ in range(4):
        trainer.step(stream.next(), .0001)
    probe = ref.build_fixed_probe_batches(512, batch_size=4, n_batches=2)
    snap = ref.probe_snapshot(model, probe, 517)
    assert model.training and 0 < snap['comp_kv_grad_sq_share_pct'] < 100
    before = model.embed.weight.detach().clone()
    batch = stream.next()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        x, y = batch.cuda().unbind()
        logits, aux = model(x)
        if exclude_pad:
            assert torch.equal(model.blocks[0].mixer._nonpad, x != 516)
        expected = F.cross_entropy(logits.reshape(-1, 517), y.flatten())
    stats = trainer.step(batch, 0.)
    torch.testing.assert_close(stats[:2], torch.stack((expected, aux)), atol=1e-5, rtol=1e-5)
    assert torch.equal(model.embed.weight, before)
    trainer.step(stream.next(), .00015)
    assert not torch.equal(model.embed.weight, before)
    assert all(v['step'].item() == 6 for v in trainer.opt.state.values())
    print('CUDA graph input, probe recovery, LR change and step count: passed',
          'exclude_pad_kl=', exclude_pad, flush=True)


def bench(key, fast, num_steps):
    torch.cuda.reset_peak_memory_stats()
    model = run.paired_model(key, 42).cuda()
    trainer = run.Trainer(ops.optimize(model) if fast else model, graph=fast, reference=not fast)
    seed = 1000042
    torch.manual_seed(seed)
    random.seed(seed)
    stream = run.CopyStream(seed)
    times = []
    digest = hashlib.sha256()
    for trial in range(4):
        count = num_steps if trial else 8
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(count):
            lr = ref.get_lr(trainer.steps + 1, 4000)
            if fast:
                batch = stream.next()
                digest.update(batch.numpy().tobytes())
                stats = trainer.step(batch, lr)
            else:
                x, y, _ = ref.sample_hard_copy_batch(32, 512, 'cuda')
                trainer.opt.param_groups[0]['lr'] = lr
                trainer.steps += 1
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits, il = model(x)
                    ce = F.cross_entropy(logits.reshape(-1, 517), y.flatten())
                    loss = ce + .5 * il
                trainer.opt.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                trainer.opt.step()
                stats = torch.stack((ce.detach(), il.detach(), norm.detach()))
        torch.cuda.synchronize()
        if trial:
            times.append(1000 * (time.perf_counter()-start) / count)
        assert stats.isfinite().all()
    return dict(ms=round(statistics.median(times), 3), trials_ms=[round(t, 3) for t in times],
                peak_mib=round(torch.cuda.max_memory_allocated()/2**20),
                reserved_mib=round(torch.cuda.max_memory_reserved()/2**20))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bench', type=int, default=0, help='training steps per timed repetition')
    args = parser.parse_args()
    run.configure()
    check_data()
    with torch.cuda.stream(torch.cuda.Stream()):
        check_indexer()
        check_shift()
        for key in 'ABCD':
            check_model(key)
        check_replay(False)
        check_replay(True)
        if args.bench > 0:
            for key in 'ABCD':
                pair = {}
                for fast in (False, True):
                    torch.cuda.synchronize()
                    gc.collect()
                    torch.cuda.empty_cache()
                    pair['fast' if fast else 'ref'] = bench(key, fast, args.bench)
                pair['speedup'] = round(pair['ref']['ms'] / pair['fast']['ms'], 2)
                print(key, json.dumps(pair), flush=True)
    torch.cuda.synchronize()
    print('PASS')


if __name__ == '__main__':
    main()
