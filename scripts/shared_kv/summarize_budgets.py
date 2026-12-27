"""Check the separate-K/V archives, report matched update counts and plot the probes."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

from summarize_w128 import ROOT, pairs, read

ARCHIVE = ROOT.parent / 'separate_kv'
LM = [
    ('results_csa_cake1_seed42_w4.json', 'pure_6orig_csa_m4_untied_kv'),
    ('results_k_sweep_superres_seed42_s4.json', 'c0_m4_res_dyn_shift'),
    ('results_resdyn_golden_gutenberg_s1337_g2_orig_s1337.json', 'orig_m4'),
    ('results_resdyn_golden_gutenberg_s1337_g1_m4_s1337.json', 'resdyn_m4'),
    ('results_p2_gutenberg_s2026_orig_m4_w64_overlap.json', 'orig_m4_w64_overlap'),
    ('results_p2_gutenberg_s2026_resdyn_m4.json', 'resdyn_m4'),
]
MQAR = [('results_audit_mqar_orig_untied.json', 's1024_orig_untied_m4_w32'),
        ('results_resdyn_mqar_m4_s1024_3seed.json', 'runs')]
LM_SEEDS = [42, 1337, 2026]
LM_STEPS = [1220, 2440, 3660, 4880, 6100, 6104]
WINDOW_SHIFT = [(f'results_p0_gutenberg_s{s}_orig_m4_w64_nooverlap_resdyn.json',
                 'orig_m4_w64_nooverlap_resdyn') for s in LM_SEEDS]
NO_SHIFT = [('results_audit_gutenberg_s42_nowin_m4_nooverlap.json', 'nowin_m4_nooverlap'),
            ('results_p0_gutenberg_s42_orig_m4_w64_nooverlap.json', 'orig_m4_w64_nooverlap')]


def load(item):
    filename, key = item
    return json.loads((ARCHIVE / filename).read_text(encoding='utf8'))[key]


def series(groups, seeds, steps, params, metric):
    assert len(groups) == len(params)
    for group, count in zip(groups, params):
        assert [r['seed'] for r in group] == seeds
        for r in group:
            assert r['params'] == count
            assert sorted(map(int, r['eval_points'])) == steps
            assert r['eval_points'][str(steps[-1])] == r['final']
            if metric == 'acc_total':
                assert (r['m'], r['topk']) == (4, 24)
                assert r['init_std'] is None
                assert r['variant'] == ('orig_csa_untied' if count == 776272 else 'resdyn_csa')
            elif metric == 'val_ppl':
                for ev in r['eval_points'].values():
                    # Allow independent rounding to four decimals (loss) and two (PPL).
                    loss, ppl = ev['val_loss'], ev['val_ppl']
                    assert math.exp(loss - 0.00005) <= ppl + 0.005
                    assert math.exp(loss + 0.00005) >= ppl - 0.005
    return {t: [[x['eval_points'][str(t)][metric] for x in group]
                for group in groups] for t in steps}


def report(title, values, baseline, variant='ResDyn-CSA'):
    print(title, f'  {baseline} / {variant} / within-seed difference')
    for step, (a, b) in values.items():
        diff = [y-x for x, y in zip(a, b)]
        print(f'{step:5d}', '   '.join(f'{mean(x):7.2f} +/- {stdev(x):5.2f}' for x in (a,b,diff)))
    print('Final values by seed', a, b)


def gutenberg():
    lm = [load(entry) for entry in LM]
    shifted = [load(entry) for entry in WINDOW_SHIFT]
    prefix, window = [load(entry) for entry in NO_SHIFT]
    for record, width, mode in [(prefix, None, 'none'), (window, 64, 'none')] + [
            (r, 64, 'res_dyn') for r in shifted]:
        cfg = record['cfg']
        assert (cfg['compress_ratio'], cfg['index_topk'], record['steps']) == (4, 32, 6104)
        assert (cfg['window_size'], cfg['shift_mode'], cfg['overlap']) == (width, mode, False)
        assert cfg.get('indexer_overlap', True) and cfg.get('lag_seed', 0) == 0
        assert cfg['shift_k'] == 4
    # The historical seed-42 prefix + shift record stores a smaller config.
    assert lm[1]['cfg'] == dict(shift_mode='res_dyn', shift_k=4, staggered=False)
    three = series([lm[::2], lm[1::2], shifted], LM_SEEDS, LM_STEPS,
                   [30233700, 29727012, 29727012], 'val_ppl')
    matrix = series([[prefix], [window], [lm[1]], [shifted[0]]], [42], LM_STEPS,
                    [29640804, 29640804, 29727012, 29727012], 'val_ppl')
    return three, matrix


def report_gutenberg():
    three, matrix = gutenberg()
    report('Gutenberg PPL, separate K/V', {t: v[:2] for t, v in three.items()}, 'WCA (W64)')
    report('Gutenberg PPL, non-overlapping compression blocks', {t: v[1:] for t, v in three.items()},
           'ResDyn-CSA', 'Shift + W64')
    print('Final PPL by seed: WCA (overlap) / ResDyn-CSA / Shift + W64')
    for seed, row in zip(LM_SEEDS, zip(*three[6104])):
        print(seed, *(f'{x:.2f}' for x in row))
    print('Seed 42, non-overlapping compression blocks: no shift (prefix / W64), shift (prefix / W64)')
    for step, row in matrix.items():
        print(step, *(f'{cell[0]:.2f}' for cell in row))


def plot(path, copy, mqar):
    import matplotlib as mpl
    mpl.use('Agg')
    from matplotlib import pyplot as plt
    mpl.rcParams.update({'pdf.fonttype':42, 'font.family':'DejaVu Sans',
                         'text.color':'#172e42', 'axes.edgecolor':'#b8c5ce',
                         'xtick.color':'#40566a', 'ytick.color':'#40566a'})
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.36))
    fig.subplots_adjust(left=.075, right=.97, top=.75, bottom=.225, wspace=.23)
    for ax, title, baseline, values in [
            (axes[0], 'Copy at lag ≥ 128  ·  Shared KV', 'CSA (W128)', copy),
            (axes[1], 'Associative recall  ·  Separate K/V', 'WCA (W32)', mqar)]:
        ax.set_title(title, loc='left', fontsize=9, weight='bold', pad=22)
        steps = [x/1000 for x in values]
        for i, label, color, marker in [(0,baseline,'#38589b','o'),
                                         (1,'ResDyn-CSA','#00786d','D')]:
            cols = [v[i] for v in values.values()]
            for y in zip(*cols):
                ax.plot(steps, y, c=color, lw=.7, alpha=.26)
            ax.plot(steps, [mean(c) for c in cols], label=label, color=color,
                    marker=marker, lw=1.65, ms=4, markeredgecolor='white', markeredgewidth=.4)
        ax.set_ylim(-4,104)
        ax.set_xticks(steps, [f'{x:g}' for x in steps])
        ax.set_yticks(range(0,101,25))
        ax.tick_params(labelsize=8,length=0,pad=4)
        ax.spines[['top','right','left']].set_visible(False)
        ax.grid(axis='y',lw=.6,c='#dee5eb')
        ax.legend(loc='lower left', ncol=2, frameon=False, fontsize=8,
                  bbox_to_anchor=(0, 1.035), borderaxespad=0, handlelength=1.6)
    fig.text(.5,.018,'Training updates (thousands)',ha='center',fontsize=8)
    fig.text(.002,.49,'Accuracy (%)',rotation=90,va='center',fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plot', type=Path)
    args = parser.parse_args()
    mq = series([load(entry) for entry in MQAR], [42,123,2026], [1000,2000,3000,4500,6000],
                [776272,730320], 'acc_total')
    primary = read(ROOT)
    copy = {t: list(zip(*pairs(primary,'outside_token',t))) for t in (500,1000,2000,3000,4000)}
    report_gutenberg()
    report('MQAR accuracy (%), separate K/V', mq, 'WCA (W32)')
    report('Copy probe, outside-window token accuracy (%), shared K=V', copy, 'CSA (W128)')
    if args.plot:
        plot(args.plot,copy,mq)


if __name__ == '__main__':
    main()
