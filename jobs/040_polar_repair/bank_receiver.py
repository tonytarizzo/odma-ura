"""Complete experimental DEC-35 receiver with one occupied-word challenge."""

from collections import Counter
import time

from bank_challenge import ARMS,stage
from framework.polar_count_growth import run as count_growth
from framework.polar_terminal_query import finish


def run(scenario, *, selector='signed'):
    if selector not in ARMS:
        raise ValueError('Expected signed, weak or raw')
    tick=time.perf_counter()
    baseline,original=count_growth(scenario)
    counts,meta=finish(scenario,baseline,original,'magnitude')
    trace=meta['terminal_query']
    q=None
    if trace is not None:
        if not meta['complete']:
            raise RuntimeError('Incomplete magnitude endpoint')
        q=stage(scenario,meta['bank'],Counter(dict(trace['cancellation'])),Counter(dict(original['cancellation_action'])),
                trace['pattern'],selector)
        counts=dict(q['output'])
        meta.update(bank=sorted(set(meta['bank']).union(q['new_ids'])),cancellation_action=q['fit'],support_completion=q['completion'])
    return counts,{**meta,'challenge':q,'challenge_selector':selector,'total_seconds':time.perf_counter()-tick}
