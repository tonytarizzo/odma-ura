"""Paired K250 power-allocation and decoder comparisons on a single fixed confirmation grid."""
from collections import Counter
from io import BytesIO
from itertools import combinations, product
import json
from math import isfinite
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'jobs/039_polar_paper'))
from paper_curve_analysis import crossing, interval, report_crossing

PRIOR = ROOT/'results/dec44_matched'
POWERS = ('equal','three')
METHODS = ('complex_native','shortlist_native','transfer38','soft')
POWER_LABEL = {'equal':'Equal packet energy','three':'Three packet-energy classes'}
METHOD_LABEL = {'complex_native':'Özates-style, scalar TIN', 'shortlist_native':'Özates-style, shortlist TIN',
                'transfer38':'DEC-38 transfer','soft':'Li-style soft output (scalar)'}
CELLS = list(product(POWERS,METHODS))
TARGET_DB = 270
K = 250
DRAWS = 5000
METRICS = ('list_misses','count_misses','false_copies','foreign_ids','output_copies','list_size')


def prior_results():
    primary = json.loads((PRIOR/'analysis.json').read_text())
    alternate = json.loads((PRIOR/'tin_confirm/analysis.json').read_text())
    if primary['release']!=alternate['receiver_release']:
        raise ValueError('Original Job 044 and its shortlist supplement have different receiver releases')
    return dict(release=primary['release'], main_decision=primary['decision'], main_thresholds=primary['list_crossings']['thresholds'],
                shortlist_calibrated=alternate['shortlist_calibrated'], shortlist_thresholds=alternate['list_crossings']['thresholds'])


def counts(value):
    if type(value) is int:
        value = {'calls':value}
    if not isinstance(value,dict) or any(not isinstance(k,str) or type(n) is not int or n<0 for k,n in value.items()):
        raise ValueError('Expected nonnegative integer decoder call counts')
    return value


def check_metrics(m):
    if any(type(m[k]) is not int or not 0<=m[k]<=K for k in METRICS):
        raise ValueError('Invalid action metrics')
    if (m['list_misses']>m['count_misses'] or m['output_copies']!=K-m['count_misses']+m['false_copies'] or
            not m['foreign_ids']<=m['list_size']<=m['output_copies'] or m['foreign_ids']>m['false_copies']):
        raise ValueError('List and multiset copy totals disagree')
    sent, missed = m['sent_by_class'],m['missed_by_class']
    if (len(sent)!=3 or len(missed)!=3 or sum(sent)!=K or sum(missed)!=m['list_misses'] or
            any(type(s) is not int or type(v) is not int or not 0<=v<=s for s,v in zip(sent,missed,strict=True))):
        raise ValueError('Class totals disagree with the source or the complete-message list')


def arrays(grid, rows, seeds):
    if not seeds or len(set(seeds))!=len(seeds) or tuple(grid)!=tuple(sorted(set(grid))) or TARGET_DB not in grid or len(grid)<2:
        raise ValueError('Expected distinct paired frames and an increasing confirmation grid including 2.70 dB')
    expected = len(seeds)*len(grid)*len(CELLS)
    if len(rows)!=expected:
        raise ValueError(f'Incomplete/extra rows: expected {expected} rows, found {len(rows)}')
    shape = len(seeds),len(grid),len(CELLS)
    arr = {k:np.empty(shape,dtype=int) for k in METRICS}
    arr['seconds'] = np.empty(shape,dtype=float)
    arr['pbs'] = np.empty(shape,dtype=bool)
    for key in ('sent_by_class','missed_by_class'):
        arr[key] = np.empty((*shape,3),dtype=int)
    work = [[Counter() for _ in CELLS] for _ in grid]
    platforms = Counter()
    for i,seed in enumerate(seeds):
        source_counts = None
        for j,db in enumerate(grid):
            for a,(power,arm) in enumerate(CELLS):
                key = seed,db,power,arm
                if key not in rows:
                    raise ValueError(f'Missing paired row {key}')
                row = rows[key]
                m,platform,host = row['metrics'],row['platform'],row['host']
                check_metrics(m)
                if platform not in ('pbs','smoke') or not isinstance(host,str) or not host or not isfinite(row['seconds']) or row['seconds']<=0:
                    raise ValueError(f'Invalid timing or execution platform for {key}')
                if source_counts is None:
                    source_counts = tuple(m['sent_by_class'])
                if tuple(m['sent_by_class'])!=source_counts:
                    raise ValueError(f'Paired source class multiplicities disagree for {key}')
                for k in (*METRICS,'sent_by_class','missed_by_class'):
                    arr[k][i,j,a] = m[k]
                arr['seconds'][i,j,a] = row['seconds']
                arr['pbs'][i,j,a] = platform=='pbs'
                platforms[platform] += 1
                calls = counts(row.get('calls_by_width',row['calls']))
                if 'calls_by_width' in row and type(row['calls']) is int and sum(calls.values())!=row['calls']:
                    raise ValueError(f'Decoder call total differs from width counts for {key}')
                work[j][a].update(calls)
    return arr, work, dict(platforms)


def bounds(case, grid):
    return case[3] if grid and case[3] is not None else case[1:3]


def bounds_matrix(cases, grid):
    return np.asarray([bounds(c,grid) for c in cases],dtype=float)


def finite_pair(lo, hi):
    return [float(x) if isfinite(x) else None for x in (lo,hi)]


def contrasted_pairs():
    pairs = [(CELLS.index((p,a)),CELLS.index((p,b))) for p in POWERS for a,b in combinations(METHODS,2)]
    pairs.extend((CELLS.index(('equal',a)),CELLS.index(('three',a))) for a in METHODS)
    return pairs


def energy(losses, grid, weights):
    n,j,a = losses.shape
    db = np.array(grid)/100
    boot = (weights @ losses.reshape(n,-1)).reshape(-1,j,a)
    points = [crossing(db,c,K*n) for c in losses.sum(0).T]
    curves = []
    for col,case in enumerate(points):
        cases = [crossing(db,c,K*n) for c in boot[:,:,col]]
        smooth, raw = (bounds_matrix(cases,x) for x in (False,True))
        curves.append(dict(point=case, smooth=smooth, raw=raw, estimate=dict(**report_crossing(case),
                interpolated_95_db=interval(*smooth.T), grid_aware_95_db=interval(*raw.T),
                bootstrap_status=dict(Counter(c[0] for c in cases)))))
    contrasts = []
    for a,b in contrasted_pairs():
        first,second = curves[a],curves[b]
        def difference(kind):
            x,y = first[kind],second[kind]
            return interval(x[:,0]-y[:,1],x[:,1]-y[:,0])
        u,v = points[a],points[b]
        lo0,hi0 = bounds(u, True)
        lo1,hi1 = bounds(v, True)
        contrasts.append(dict(first=list(CELLS[a]),second=list(CELLS[b]),
            db_saved_by_second=u[1]-v[1] if u[1]==u[2] and v[1]==v[2] else None,
            point_grid_bounds_db=finite_pair(lo0-hi1,hi0-lo1), paired_95_db=difference('smooth'),
            grid_aware_paired_95_db=difference('raw')))
    return dict(thresholds={p:{a:curves[CELLS.index((p,a))]['estimate'] for a in METHODS} for p in POWERS},contrasts=contrasts)


def cell_summary(arr, work, j, a, weights):
    n = len(weights[0])
    totals = {k:int(arr[k][:,j,a].sum()) for k in METRICS}
    sent = arr['sent_by_class'][:,j,a].sum(0)
    missed = arr['missed_by_class'][:,j,a].sum(0)
    losses = arr['list_misses'][:,j,a]
    reps = weights @ losses/(n*K)
    mask = arr['pbs'][:,j,a]
    times = arr['seconds'][mask,j,a]
    return dict(frames=n, sent_copies=n*K, totals=totals, list_pupe=totals['list_misses']/(n*K),
                count_pupe=totals['count_misses']/(n*K), list_pupe_95=interval(reps,reps),
                sent_by_class=sent.tolist(), missed_by_class=missed.tolist(),
                list_pupe_by_class=[int(x)/int(s) if s else None for x,s in zip(missed,sent,strict=True)],
                severe_frames=int(np.sum(losses>=K//2)), decoder_calls=dict(work[j][a]), pbs_frames=int(mask.sum()),
                charged_pbs_mean_seconds=float(times.mean()) if len(times) else None,
                charged_pbs_p95_seconds=float(np.quantile(times,.95)) if len(times) else None)


def anchor_costs(arr, central, weights):
    out = []
    for a,b in contrasted_pairs():
        mask = arr['pbs'][:,central,a]&arr['pbs'][:,central,b]
        ta,tb = arr['seconds'][mask,central,a],arr['seconds'][mask,central,b]
        n = len(ta)
        if n:
            mult = weights if n==weights.shape[1] else np.random.default_rng([450002,a,b]).multinomial(n,np.full(n,1/n),size=DRAWS)
            ratios = (mult@tb)/(mult@ta)
        out.append(dict(first=list(CELLS[a]),second=list(CELLS[b]),pbs_pairs=n,second_over_first_mean=float(tb.sum()/ta.sum()) if n else None,
                        paired_95=interval(ratios,ratios) if n else None))
    return out


def number(v, digits=2):
    return '—' if v is None else f'{v:.{digits}f}'


def band(ci):
    low,high = ci
    return ('−∞' if low is None else number(low))+' to '+('+∞' if high is None else number(high))


def point(t):
    label = t['status']
    if label=='right_censored':
        return 'above '+number(t['censor_bounds_db'][0])
    if label=='left_censored':
        return 'below '+number(t['censor_bounds_db'][1])
    return 'ambiguous' if label=='ambiguous' else number(t['snr_db'])


def configuration_label(cell):
    p,arm = cell
    return f"{POWER_LABEL[p]} / {METHOD_LABEL[arm]}"


def performance_pdf(result):
    """Measured points and marginal frame-bootstrap intervals. Zero empirical PUPE remains zero."""
    import matplotlib as mpl
    from matplotlib.figure import Figure

    db = np.array(result['grid_cdb'])/100
    colors = ('#24466e','#b45a19','#007969','#803970')
    markers = ('s','^','o','x')
    with mpl.rc_context({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':9.5}):
        fig = Figure(figsize=(9.3,4.9))
        axes = fig.subplots(1,2,sharex=True,sharey=True)
        fig.subplots_adjust(left=.085,right=.985,bottom=.28,top=.84,wspace=.1)
        for ax,p in zip(axes,POWERS,strict=True):
            for a,arm in enumerate(METHODS):
                series = [result['energies'][str(k)][p][arm] for k in result['grid_cdb']]
                y = [100*m['list_pupe'] for m in series]
                lo,hi = (100*np.asarray([m['list_pupe_95'] for m in series])).T
                ax.vlines(db,lo,hi,color=colors[a],linewidth=.9,alpha=.65)
                ax.plot(db,y,linestyle='none',marker=markers[a],color=colors[a],markerfacecolor='none',
                        markersize=6-a*.45,markeredgewidth=1.1,label=METHOD_LABEL[arm])
            ax.axhline(5,color='#585858',lw=.85,ls='--',label='5% target',zorder=0)
            if p=='three':
                ax.plot([2.70],[5.],linestyle='none',marker='*',ms=12,mec='#171717',mfc='#e6ba50',zorder=5,
                        label='Özates et al., published Fig. 3')
            ax.set_yscale('symlog',linthresh=1.,linscale=.75)
            ax.set_ylim(-.09,114)
            ax.set_yticks([0,1,2,5,10,25,50,100],labels=['0','1','2','5','10','25','50','100'])
            ax.set(title=POWER_LABEL[p],xlabel=r'$E_b/N_0$ (dB)')
            ax.grid(axis='y',color='#d8d8d8',lw=.55)
            ax.spines[['top','right']].set_visible(False)
        axes[0].set_ylabel('Transmitted-user list PUPE (%)')
        fig.suptitle('Matched ODMA–polar decoding at 250 active users',y=.965,fontsize=14)
        handles,labels = axes[1].get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.065),frameon=False,ncol=3,fontsize=9,
                   handletextpad=.5,columnspacing=1.6)
        fig.text(.5,.025,f"{result['frames_per_energy']} paired frames per energy. Bars show pointwise 95% frame-bootstrap intervals. PUPE scale is linear through 1% and logarithmic above.",
                 ha='center',fontsize=8.5,color='#434343')
        buf = BytesIO()
        fig.savefig(buf,format='pdf',metadata={'CreationDate':None,'ModDate':None,'Title':'Matched K250 power and decoder comparison'})
        return buf.getvalue()


def markdown(r):
    old = r['original_job044']
    yes = lambda b:'yes' if b else 'no'
    old_native = old['main_thresholds']['complex_native']
    old_a = old['shortlist_thresholds']['shortlist_native']
    lines = ['# K250 power and decoder comparison','',
             f"Each cell includes {r['frames_per_energy']} paired frames and {r['copies_per_energy']:,} transmitted reports at each energy. "
             'The target is 5% transmitted-user membership error. Uncertainty uses 5,000 resamples of whole frames across both powers, all decoders and all energies.',
             '', '## Original Job 044', '',
             f"The scalar native reconstruction had a 5% threshold of {point(old_native)} dB (published-anchor calibration: {yes(old['main_decision']['native_calibrated'])}). "
             f"The shortlist reconstruction had a threshold of {point(old_a)} dB (calibration: {yes(old['shortlist_calibrated'])}). "
             f"The prespecified competitive-energy gate for the original transfer was {('met' if old['main_decision']['competitive_energy'] else 'unmet')}.",
             '', '[Measured PUPE across tested energies (PDF)](matched_power_pupe.pdf). Each marker gives a complete receiver result on the shared scalar observation. '
             'The Özates et al. Figure 3 point at 2.70 dB supplies the three-power anchor. The soft-output series adapts Li et al.’s fixed-pattern data decoder to these scalar ODMA frames.',
             '', '## Required energy at 5% membership error', '',
             '| Power | Receiver | Crossing (dB) | Interpolated 95% | Grid-aware 95% |', '|---|---|---:|---:|---:|']
    for p,a in CELLS:
        t = r['list_energy']['thresholds'][p][a]
        lines.append(f"| {POWER_LABEL[p]} | {METHOD_LABEL[a]} | {point(t)} | {band(t['interpolated_95_db'])} | {band(t['grid_aware_95_db'])} |")
    lines += ['', '## Paired energy differences', '', 'Positive values give the energy saved by the second configuration. Intervals are pointwise across comparisons.',
              '', '| First | Second | Saving (dB) | Paired 95% | Grid-aware 95% |','|---|---|---:|---:|---:|']
    for c in r['list_energy']['contrasts']:
        lines.append(f"| {configuration_label(c['first'])} | {configuration_label(c['second'])} | {number(c['db_saved_by_second'])} | "
                     f"{band(c['paired_95_db'])} | {band(c['grid_aware_paired_95_db'])} |")
    lines += ['', '## At 2.70 dB', '',
              '| Power | Receiver | List PUPE | Missed copies | False copies | PUPE by prefix class | PBS mean / p95 (s) | PBS frames |',
              '|---|---|---:|---:|---:|---|---:|---:|']
    for p,a in CELLS:
        m = r['energies']['270'][p][a]
        classes = ' / '.join('—' if x is None else f'{x:.2%}' for x in m['list_pupe_by_class'])
        lines.append(f"| {POWER_LABEL[p]} | {METHOD_LABEL[a]} | {m['list_pupe']:.2%} | {m['totals']['count_misses']} | {m['totals']['false_copies']} | "
                     f"{classes} | {number(m['charged_pbs_mean_seconds'])} / {number(m['charged_pbs_p95_seconds'])} | {m['pbs_frames']} |")
    lines += ['', 'The three class columns use the same message-prefix bins under both power allocations. Timing includes geometry setup and uses PBS rows only. '
              'The JSON includes paired PBS time ratios, decoder calls, counts, the per-energy sample sizes and list and count crossings. '
              'An open interval retains unresolved bootstrap crossings. A right-censored crossing gives a lower limit over the measured grid. '
              'An error floor would require evidence beyond that limit.', '']
    return '\n'.join(lines)


def analyze(grid, rows, seeds, output_dir):
    """Validate and summarize one complete matched matrix. Input energy keys are integer hundredths of a dB."""
    grid,seeds = list(grid),list(seeds)
    if any(type(db) is not int for db in grid):
        raise ValueError('Expected integer hundredths of a dB')
    arr,work,platforms = arrays(grid,rows,seeds)
    n = len(seeds)
    weights = np.random.default_rng(450001).multinomial(n,np.full(n,1/n),size=DRAWS)
    by_db = {str(db):{p:{arm:cell_summary(arr,work,j,CELLS.index((p,arm)),weights) for arm in METHODS} for p in POWERS}
             for j,db in enumerate(grid)}
    result = dict(seeds=seeds, frames_per_energy=n, copies_per_energy=K*n, grid_cdb=grid, platforms=platforms,
                  bootstrap_draws=DRAWS, original_job044=prior_results(), list_energy=energy(arr['list_misses'],grid,weights),
                  count_energy=energy(arr['count_misses'],grid,weights), energies=by_db, anchor_270_pbs_time_ratios=anchor_costs(arr,grid.index(270),weights))
    out = Path(output_dir)
    out.mkdir(parents=True,exist_ok=True)
    for name, content in (('analysis.json',json.dumps(result,allow_nan=False,indent=2)+'\n'),('analysis.md',markdown(result))):
        path = out/name
        if path.exists() and path.read_text()!=content:
            raise ValueError(f'Existing {path} differs from the analysis of the supplied matrix')
        if not path.exists():
            tmp = path.with_suffix(path.suffix+'.tmp')
            tmp.write_text(content)
            tmp.replace(path)
    pdf = out/'matched_power_pupe.pdf'
    content = performance_pdf(result)
    if pdf.exists() and pdf.read_bytes()!=content:
        raise ValueError(f'Existing {pdf} differs from the regenerated figure')
    if not pdf.exists():
        tmp = pdf.with_suffix('.pdf.tmp')
        tmp.write_bytes(content)
        tmp.replace(pdf)
    return result
