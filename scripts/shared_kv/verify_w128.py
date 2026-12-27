"""Check dense prefill against an explicit, unquantized, per-query gather."""
import argparse
import copy
import math

import torch
from torch.nn import functional as F

from run_w128 import Model, S, Stream, Trainer, common, configure, ref


def rotary(x, pos, inverse=False):
    # Independent complex implementation of the Flash frequency schedule.
    i = torch.arange(8, dtype=torch.float64)
    def edge(n):
        return 8 * math.log(65536/(2*math.pi*n)) / math.log(160000)
    lo, hi = math.floor(edge(32)), math.ceil(edge(1))
    f = 160000**(-i/8) * (1 - 15/16 * ((i-lo)/(hi-lo)).clamp(0, 1))
    angle = torch.as_tensor(pos)[..., None] * f * (-1 if inverse else 1)
    r = torch.polar(torch.ones_like(angle), angle)
    tail = torch.view_as_complex(x[..., 48:].reshape(*x.shape[:-1], 8, 2))
    return torch.cat((x[..., :48], torch.view_as_real(tail*r).flatten(-2).float()), -1)


def explicit(m, x, positions):
    if m.variant:
        x = m.mix(x.transpose(0, 1)).transpose(0, 1)
    u = x[0]
    q = m.wqb(m.qn(m.wqa(u))).view(S, 4, 64)
    q = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + 1e-6)
    q = rotary(q, torch.arange(S)[:, None])
    local = rotary(m.ln(m.local(u)), torch.arange(S))
    blocks = []
    for start in range(0, S, 4):
        v, w = m.current(u[start:start+4]).chunk(2, -1)
        w = w + m.bias
        if start and not m.variant:
            vp, wp = m.previous(u[start-4:start]).chunk(2, -1)
            v = torch.cat((vp, v))
            w = torch.cat((wp+m.prev_bias, w))
        blocks.append(rotary(m.cn((v*w.softmax(0)).sum(0)), start))
    compressed = torch.stack(blocks)
    out = []
    for t in positions:
        start = t-t%4 if m.variant else max(0, t-127)
        # At most 64 valid indices. Any finite ranking must give the same set.
        scores = torch.randn(S//4)
        scores[(t+1)//4:] = -torch.inf
        vals, idx = scores.topk(min(512, S//4))
        kv = torch.cat([local[start:t+1], compressed[idx[vals.isfinite()]]])
        logits = torch.cat((q[t] @ kv.T / 8, m.sink[:, None]), 1)
        o = rotary(logits.softmax(1)[:, :-1] @ kv, t, True)
        out.append(m.wo(torch.cat([F.linear(o[2*g:2*g+2].flatten(), m.group[g])
                                   for g in range(2)])))
    return torch.stack(out)


def test():
    torch.set_num_threads(1)
    stream = Stream(500)
    for _ in range(20):
        (inputs, targets), lags = stream.next()
        for x, y, lag in zip(inputs, targets, lags):
            source = (x == 513).nonzero().item()+1
            end = (x == 514).nonzero().item()
            target = (x == 515).nonzero().item()
            assert 17 <= lag == target-source <= 168
            assert torch.equal(x[source:end], y[y != -100])
            assert torch.equal(x[source:end-1], x[target+1:target+end-source])
            assert (x[target+end-source:] == 516).all()
    hashes = []
    for variant in (False, True):
        torch.manual_seed(42)
        model = Model(variant)
        hashes.append(common(model))
        m = model.layers[0].attn
        with torch.no_grad():
            m.bias.normal_()
            m.sink.normal_()
            if not variant:
                m.prev_bias.normal_()
        x = torch.randn(1, S, 128, requires_grad=True)
        positions = [0, 2, 3, 4, 7, 8, 126, 127, 128, 129, 255]
        a = m(x)[0, positions]
        b = explicit(m, x, positions)
        torch.testing.assert_close(a, b, rtol=2e-4, atol=2e-6)
        p = [x, *m.parameters()]
        upstream = torch.randn_like(a)
        da = torch.autograd.grad(a, p, upstream)
        db = torch.autograd.grad(b, p, upstream)
        for g, h in zip(da, db):
            torch.testing.assert_close(g, h, rtol=3e-4, atol=2e-5)
        with torch.no_grad():
            z = inputs.clone()
            z[:, 129:] = 10
            torch.testing.assert_close(model(z)[0][:, :129], model(inputs)[0][:, :129],
                                       rtol=0, atol=0)
        print('resdyn' if variant else 'csa', 'max abs output/grad',
              (a-b).detach().abs().max().item(), max((g-h).abs().max().item() for g,h in zip(da,db)))
    assert hashes[0] == hashes[1]


def check_replay():
    configure()
    torch.cuda.set_per_process_memory_fraction(2*1024**3/torch.cuda.get_device_properties(0).total_memory)
    for variant in (False, True):
        torch.manual_seed(42)
        model = Model(variant).cuda()
        eager = Trainer(copy.deepcopy(model), graph=False)
        replay = Trainer(model)
        data = Stream(1000042)
        for step in range(1, 9):
            batch, _ = data.next()
            lr = ref.get_lr(step, 4000)
            a = eager.step(batch, lr)
            b = replay.step(batch, lr)
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
        for a, b in zip(eager.model.parameters(), model.parameters()):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
        assert all(v['step'].item() == 8 for v in replay.opt.state.values())
        print('resdyn' if variant else 'csa', '8 updates, graph replay matches eager')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cuda',action='store_true')
    args = parser.parse_args()
    test()
    if args.cuda:
        with torch.cuda.stream(torch.cuda.Stream()):
            check_replay()
