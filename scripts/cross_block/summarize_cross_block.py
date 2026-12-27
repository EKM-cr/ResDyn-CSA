"""Recompute Appendix A tables and causal slot-transplant numbers from saved CSVs."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

SEEDS = (42, 123, 2026)
ARCHS = (('pool', 'No shift'), ('resdyn', 'ResDyn-CSA'))


def read_csv(path):
    with path.open('r', encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def summarize(root: Path):
    slots_rows = read_csv(root / 'slots.csv')
    trace_rows = read_csv(root / 'trace_code.csv')

    table4 = []
    scope = {}
    for arch, label in ARCHS:
        scope[arch] = {}
        for phase in (0, 1):
            offset = phase * 2
            sub_a = [
                r for r in slots_rows
                if int(r['n']) == 4 and r['arch'] == arch
                and int(r['phase']) == phase and r['stage'] == 'kv' and r['site'] == 'code0'
            ]
            sub_b = [
                r for r in slots_rows
                if int(r['n']) == 4 and r['arch'] == arch
                and int(r['phase']) == phase and r['stage'] == 'kv' and r['site'] == 'id'
            ]
            assert [int(r['seed']) for r in sub_a] == list(SEEDS), f'seed mismatch for {arch} A'
            assert [int(r['seed']) for r in sub_b] == list(SEEDS), f'seed mismatch for {arch} B'

            by_name_seeds = []
            by_role_seeds = []
            for seed in SEEDS:
                crows = read_csv(root / 'counts' / f'{arch}_n4_{seed}.csv')
                direct = [
                    r for r in crows
                    if int(r['phase']) == phase and r['style'] == 'mixed'
                    and r['part'] == 'first' and r['task'] == 'direct'
                ]
                composed = [
                    r for r in crows
                    if int(r['phase']) == phase and r['style'] == 'mixed'
                    and r['part'] == 'first' and r['task'] == 'composed'
                ]
                direct_tot = sum(int(r['total']) for r in direct)
                composed_tot = sum(int(r['total']) for r in composed)
                assert direct_tot == 290, f'expected 290 direct first questions, got {direct_tot}'
                assert composed_tot == 254, f'expected 254 composed first questions, got {composed_tot}'
                by_name_seeds.append(100.0 * sum(int(r['correct']) for r in direct) / direct_tot)
                by_role_seeds.append(100.0 * sum(int(r['correct']) for r in composed) / composed_tot)

            table4.append({
                'arch': arch,
                'model': label,
                'offset': offset,
                'pair_from_A': mean(float(r['pair1']) for r in sub_a),
                'pair_from_B': mean(float(r['pair1']) for r in sub_b),
                'id_from_B': mean(float(r['id']) for r in sub_b),
                'by_name': mean(by_name_seeds),
                'by_name_per_seed': by_name_seeds,
            })
            scope[arch][f'offset_{offset}'] = {
                'by_role_and_id': mean(by_role_seeds),
                'per_seed': by_role_seeds,
                'count_per_seed': 254,
            }

    transplant = {}
    for phase in (0, 1):
        offset = phase * 2
        sub = [
            r for r in trace_rows
            if int(r['n']) == 4 and r['arch'] == 'resdyn'
            and int(r['phase']) == phase and int(r['side']) == 1
        ]
        assert [int(r['seed']) for r in sub] == list(SEEDS), 'seed mismatch in trace_code.csv'
        assert all(int(r['count']) == 192 for r in sub), 'expected 192 questions per offset'
        # At offset 0, code1 is in block A ("same") and the event ID is in block B ("following").
        # At offset 2, code1 and the event ID share block B ("same").
        slot_b_key = 'following' if phase == 0 else 'same'
        transplant[f'offset_{offset}'] = {
            'count_per_seed': 192,
            'edit_input': mean(float(r['full']) for r in sub),
            'replace_B': mean(float(r[slot_b_key]) for r in sub),
            'replace_B_per_seed': {int(r['seed']): float(r[slot_b_key]) for r in sub},
            'replace_A': mean(float(r['same']) for r in sub) if phase == 0 else None,
            'replace_A_per_seed': {int(r['seed']): float(r['same']) for r in sub} if phase == 0 else None,
        }

    return {'table4': table4, 'transplant_resdyn': transplant, 'role_and_id_scope': scope}


def main():
    parser = argparse.ArgumentParser(description='Verify Appendix A cross-block retrieval numbers.')
    parser.add_argument('results_dir', nargs='?', type=Path, default=Path('results/cross_block'))
    parser.add_argument('--json', action='store_true', help='Print machine-readable JSON.')
    args = parser.parse_args()

    out = summarize(args.results_dir)
    if args.json:
        print(json.dumps(out, indent=2))
        return

    print('Appendix A, Table 4: Decoding and retrieval at two offsets (means over seeds 42, 123, 2026)')
    print(f"{'Model':12s} {'Offset':>6s} {'Pair from A':>12s} {'Pair from B':>12s} {'ID from B':>10s} {'By name':>9s}")
    for row in out['table4']:
        print(
            f"{row['model']:12s} {row['offset']:6d} "
            f"{row['pair_from_A']:12.2f} {row['pair_from_B']:12.2f} "
            f"{row['id_from_B']:10.2f} {row['by_name']:9.2f}"
        )

    print('\nLayer-1 single-slot KV transplant (ResDyn-CSA, second pair, 192 first questions per offset)')
    t0 = out['transplant_resdyn']['offset_0']
    t2 = out['transplant_resdyn']['offset_2']
    s0 = ', '.join(f'{v:.2f}%' for v in t0['replace_B_per_seed'].values())
    a0 = ', '.join(f'{v:.2f}%' for v in t0['replace_A_per_seed'].values())
    print(f"Offset 0: replace B = {t0['replace_B']:.2f}% ({s0}); edit input = {t0['edit_input']:.2f}%; replace A = {t0['replace_A']:.2f}% ({a0})")
    print(f"Offset 2: replace B = {t2['replace_B']:.2f}%; edit input = {t2['edit_input']:.2f}%")

    print('\nScope: ResDyn-CSA accuracy by role and ID (254 first questions per offset)')
    r0 = out['role_and_id_scope']['resdyn']['offset_0']['by_role_and_id']
    r2 = out['role_and_id_scope']['resdyn']['offset_2']['by_role_and_id']
    print(f'Offset 0: {r0:.2f}%   Offset 2: {r2:.2f}%')


if __name__ == '__main__':
    main()
