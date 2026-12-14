"""Plot the flat B100 receiver curves on the shared Job 039 and 042 geometries."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def main():
    out = ROOT / 'results/dec42_paper_curve'
    panel = json.loads((out / 'summary.json').read_bytes())['loads']
    with (ROOT / 'jobs/039_polar_paper/results/performance_cost.csv').open() as f:
        growth = {(int(r['active_users']), float(r['ebn0_db'])): float(r['count_pupe']) for r in csv.DictReader(f)
                  if r['receiver'] == 'growth'}
    labels = {'native': 'Native SIC', 'original': 'DEC-35 default', 'growth': 'DEC-35 count growth',
              'DEC-38': 'DEC-38', 'DEC-39': 'DEC-39'}
    styles = {'native': ('#53585d', 's', '--'), 'original': ('#9a6a30', '^', ':'),
              'growth': ('#e1820b', 'v', '-.'), 'DEC-38': ('#00736b', 'o', '-'), 'DEC-39': ('#674596', 'D', '-')}
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.7), sharey=True)
    for ax, k in zip(axes, (50, 100)):
        r = panel[str(k)]
        energy = r['db']
        curves = np.array(r['counts'])[:, :, r['metric_names'].index('count_misses')].T / (k * r['frame_count'])
        values = dict(zip(r['arms'], curves, strict=True))
        values['growth'] = [growth[k, db] for db in energy]
        for key, label in labels.items():
            if key in values:
                color, marker, line = styles[key]
                ax.plot(energy, values[key], label=label, color=color, marker=marker, ms=3.6, ls=line, lw=1.6)
        ax.axhline(.05, color='#777777', ls='--', lw=.8)
        ax.text(.02, .05, '5%', transform=ax.get_yaxis_transform(), va='bottom', fontsize=8)
        ax.set(yscale='log', xlabel=r'Physical $E_b/N_0$ (dB)', title=f'{k} active users')
        ax.grid(axis='y', alpha=.17)
        ax.spines[['right', 'top']].set_visible(False)
    axes[0].set_ylabel('Missed-copy PUPE')
    fig.legend(*axes[1].get_legend_handles_labels(), loc='lower center', ncol=5, frameon=False, fontsize=8.5)
    fig.suptitle('Flat B100 encoder · 256 paired geometries per load')
    fig.tight_layout(rect=(0, .09, 1, .96))
    for ext in ('pdf', 'png'):
        fig.savefig(out / f'flat_receiver_curves.{ext}', dpi=180, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
