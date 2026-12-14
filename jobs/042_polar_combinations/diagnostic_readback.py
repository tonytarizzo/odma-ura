"""Frame-level accounting of the final bounded diagnostics; none selects the catalogue receiver."""
from frames import OUT,read,write


def coverage(panel):
    base=996001 if panel=='development' else 996101
    rows=[read(OUT/'coverage'/panel/f'{s}.json') for s in range(base,base+40)];result={}
    for population in ('same_complete','distinct_complete','same_empty','distinct_empty'):
        keys=('one','individual','leading','coverage')
        sums={k:{m:sum(r['rows'][population][k][m] for r in rows) for m in ('misses','false','calls','seconds')} for k in keys}
        diffs={}
        for ref in keys[:-1]:
            d=[r['rows'][population][ref]['misses']-r['rows'][population]['coverage']['misses'] for r in rows]
            diffs[ref]=dict(saved=sum(d),wins=sum(x>0 for x in d),losses=sum(x<0 for x in d))
        result[population]=dict(totals=sums,pairs=diffs)
    return result


def odds():
    rows=[read(OUT/'collision_odds'/f'{s}.json') for s in range(996001,996041)];result={}
    for name in ('same','distinct'):
        samples=[r['rows'][name] for r in rows]
        added_miss=0
        for r in samples:
            if r['bound']<0:
                arms=r['reference']['arms']
                added_miss+=arms['scan']['misses']-arms['scan_pair']['misses']
        result[name]=dict(capacity=len(rows),positive=sum(r['bound']>=0 for r in samples),positive_max=sum(r['max_pair']>=0 for r in samples),
                          added_misses_if_skip=added_miss,seconds=sum(r['seconds'] for r in samples))
    return result


def occupancy():
    rows=[read(OUT/'occupancy_event'/f'{s}.json') for s in range(7101,7113)]
    result={k:{v:sum(r['arms'][k][v] for r in rows) for v in ('correct','false','calls','seconds')} for k in ('tag','event')}
    d=[r['arms']['event']['correct']-r['arms']['tag']['correct'] for r in rows]
    result.update(wins=sum(v>0 for v in d),losses=sum(v<0 for v in d),
                  changed_lists=sum(a!=b for r in rows for a,b in zip(r['arms']['tag']['lists'],r['arms']['event']['lists'],strict=True)),
                  mean_abs_llr_change=sum(r['arms']['event']['mean_change'] for r in rows)/len(rows))
    return result


if __name__=='__main__':
    result=dict(coverage=coverage('development'),odds=odds(),occupancy=occupancy())
    write(OUT/'diagnostic_readback.json',result);print(result)
