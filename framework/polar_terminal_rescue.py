"""Independent terminal pattern-coverage and wider-list windows, reconciled in one complete candidate bank."""

from collections import Counter
import hashlib
import time

import numpy as np

from baselines.polar import PolarCode
from framework.polar_count_cavity import action_hash, cavity_query
from framework.polar_count_feedback import PayloadMemo, support_completion
from framework.polar_full_pattern import CountBank
from framework.polar_native_rate_zero import run as primary_receiver
from framework.polar_persistent_count import historical_candidates

MODES = ('union', 'terminal12864', 'terminal51224')
WINDOWS = {'terminal12832': (128, 32), 'terminal51212': (512, 12),
           'terminal12864': (128, 64), 'terminal51224': (512, 24)}


def select_event(scenario, primary_meta):
    events = historical_candidates(scenario, Counter(dict(primary_meta['rollback_action'])), primary_meta['base_bank'],
                                   primary_meta['continuation'], Counter(dict(primary_meta['cancellation_action'])))
    return (events[0] if events else None), len(events)


def terminal_window(scenario, terminal, ids, primary_queries, *, name):
    """Same terminal128/512 schedule as the frozen earlier control, with one declared finite budget."""
    started = time.perf_counter()
    if name not in WINDOWS:
        raise ValueError('Choose a declared terminal query window')
    list_size, budget = WINDOWS[name]
    model = scenario.model
    if type(model.code) is not PolarCode or model.p < budget:
        raise ValueError('Require the original PolarCode and enough placement patterns for the fixed budget')
    tick = time.perf_counter()
    bank = CountBank(scenario, set(ids).union(terminal))
    bank_seconds = time.perf_counter()-tick
    action, initial_fit = bank.refit(Counter(terminal), max_moves=2000)
    initial_refit_action = sorted(action.items())
    initial_hash = action_hash(action)
    complete, stop = initial_fit['converged'], 'query_budget'
    if not complete:
        stop = 'initial_move_cap'
    tick = time.perf_counter()
    code = PolarCode(model.b, model.code.n, model.code.crc_bits, list_size)
    if not np.array_equal(code.information, model.code.information):
        raise ValueError('Query code does not match the original encoder')
    decoder = PayloadMemo(code)
    code_seconds = time.perf_counter()-tick
    tick = time.perf_counter()
    primary_contexts = {(q['list_size'], q['pattern'], q['pre_action_sha256']) for q in primary_queries}
    order = np.argsort(-np.abs(bank.last_raw_residual[model.positions]).sum(1), kind='stable').tolist()
    queue, skipped = [], []
    for pattern in order:
        if list_size == 128 and (128, pattern, initial_hash) in primary_contexts:
            skipped.append(pattern)
            continue
        queue.append(pattern)
        if len(queue) == budget:
            break
    if len(queue) != budget:
        raise ValueError('Insufficient new initial contexts for the declared terminal128 window')
    ranking_seconds = time.perf_counter()-tick
    queries, refits = [], []
    llr_seconds = conversion_seconds = bank_update_seconds = audit_seconds = 0.
    for index, pattern in enumerate(queue if complete else []):
        tick = time.perf_counter()
        before = action_hash(action)
        seen = (list_size, pattern, before) in primary_contexts
        audit_seconds += time.perf_counter()-tick
        tick = time.perf_counter()
        llr, context = cavity_query(scenario, action, bank.last_raw_residual, pattern)
        llr_time = time.perf_counter()-tick
        llr_seconds += llr_time
        tick = time.perf_counter()
        llr_hash = hashlib.sha256(llr.tobytes()).hexdigest()
        audit_seconds += time.perf_counter()-tick
        before_decode = decoder.decode_seconds
        payloads, _ = decoder.decode_list(llr)
        decode_time = decoder.decode_seconds-before_decode
        tick = time.perf_counter()
        found = [model.word(pattern, payload) for payload in payloads]
        conversion_seconds += time.perf_counter()-tick
        tick = time.perf_counter()
        fresh, _ = bank.extend(found)
        update_time = time.perf_counter()-tick
        bank_update_seconds += update_time
        refit_index = None
        if fresh:
            refit_index = len(refits)
            action, fit = bank.refit(action, max_moves=2000)
            refits.append(dict(query=index, pre_action_sha256=before, new_ids=fresh, action=sorted(action.items()), meta=fit))
            if not fit['converged']:
                complete, stop = False, 'count_move_cap'
        queries.append(dict(query=index, pattern=pattern, list_size=list_size, pre_action_sha256=before,
            primary_context_seen=seen, llr_sha256=llr_hash, ids=found, new_ids=fresh, refit_index=refit_index,
            cache_hit=decoder.last_hit, scl_seconds=decoder.last_scl_seconds, decode_seconds=decode_time,
            llr_seconds=llr_time, bank_update_seconds=update_time, **context))
        if not complete:
            break
    seconds = time.perf_counter()-started
    fit_seconds = initial_fit['seconds']+sum(row['meta']['seconds'] for row in refits)
    charged = bank_seconds+code_seconds+ranking_seconds+decoder.decode_seconds+llr_seconds+conversion_seconds
    charged += bank_update_seconds+audit_seconds+fit_seconds
    meta = dict(name=name, list_size=list_size, query_budget=budget, complete=complete, stop=stop,
        initial_action=sorted(Counter(terminal).items()), initial_bank=sorted(set(ids).union(terminal)),
        initial_refit=initial_fit, initial_refit_action=initial_refit_action, initial_refit_action_sha256=initial_hash,
        ranked_patterns=queue, allocation_skipped_patterns=skipped, queries=queries, refits=refits,
        branch_action=sorted(action.items()), branch_bank=bank.words, initial_bank_seconds=bank_seconds,
        query_code_setup_seconds=code_seconds, ranking_seconds=ranking_seconds, llr_seconds=llr_seconds,
        conversion_seconds=conversion_seconds, bank_update_seconds=bank_update_seconds, audit_seconds=audit_seconds,
        count_refit_seconds=fit_seconds, bank_sparse_bytes=bank.matrix.data.nbytes+bank.matrix.indices.nbytes+bank.matrix.indptr.nbytes,
        seconds=seconds, other_seconds=seconds-charged, **decoder.stats())
    return action, set(bank.words), meta


def rescue(scenario, primary_counts, primary_meta, event, *, mode='union'):
    started = time.perf_counter()
    if mode not in MODES:
        raise ValueError('Choose union, terminal12864 or terminal51224')
    terminal = Counter(dict(primary_meta['cancellation_action']))
    primary_bank = set(primary_meta['bank'])
    primary = Counter(primary_counts)
    for action in (terminal, primary):
        if any(not isinstance(w, (int, np.integer)) for w in action):
            raise ValueError('Action IDs must be integers')
        if any(not isinstance(c, (int, np.integer)) or c < 0 for c in action.values()) or action.total() > scenario.k:
            raise ValueError('Require nonnegative integer counts totaling at most K')
        if not set(action) <= primary_bank:
            raise ValueError('Every primary count must belong to its complete bank')
    for word in primary_bank:
        scenario.model.split(word)
    if event is None or not primary_meta['complete']:
        return primary.copy(), primary_bank.copy(), dict(mode=mode, event=event, windows={}, merge=None,
            complete=bool(primary_meta['complete']), stop='no_eligible_event' if event is None else 'primary_incomplete',
            initial_action=sorted(terminal.items()), initial_bank=sorted(primary_bank), seconds=time.perf_counter()-started,
            scope='No extension: return the already completed primary action; completion never enters cancellation.')
    if (event['word'] not in primary_bank or not isinstance(event['threshold'], (int, np.integer))
            or event['threshold'] < 1 or terminal[event['word']] >= event['threshold']):
        raise ValueError('Eligible removal must cross a threshold absent from primary terminal cancellation')
    names = ('terminal12832', 'terminal51212') if mode == 'union' else (mode,)
    windows = {}
    for name in names:
        tick = time.perf_counter()
        action, bank, meta = terminal_window(scenario, terminal.copy(), primary_bank.copy(),
                                           primary_meta['continuation']['queries'], name=name)
        wall_seconds = time.perf_counter()-tick
        windows[name] = dict(action=sorted(action.items()), bank=sorted(bank), meta=meta, wall_seconds=wall_seconds)
    merge_started = time.perf_counter()
    union_ids = primary_bank.copy()
    for window in windows.values():
        union_ids.update(window['bank'])
    union_seconds = time.perf_counter()-merge_started
    tick = time.perf_counter()
    union = CountBank(scenario, union_ids)
    construction_seconds = time.perf_counter()-tick
    tick = time.perf_counter()
    action, fitted = union.refit(terminal.copy(), max_moves=2000)
    refit_wall_seconds = time.perf_counter()-tick
    tick = time.perf_counter()
    completed, completion = support_completion(scenario, action, union_ids)
    completion_wall_seconds = time.perf_counter()-tick
    merge = dict(initial_action=sorted(terminal.items()), initial_action_sha256=action_hash(terminal),
        bank=sorted(union_ids), union_seconds=union_seconds, bank_construction_seconds=construction_seconds,
        refit_wall_seconds=refit_wall_seconds, refit=fitted, cancellation_action=sorted(action.items()),
        completion=completion, completion_wall_seconds=completion_wall_seconds, seconds=time.perf_counter()-merge_started,
        bank_sparse_bytes=union.matrix.data.nbytes+union.matrix.indices.nbytes+union.matrix.indptr.nbytes)
    complete = all(window['meta']['complete'] for window in windows.values()) and fitted['converged']
    return completed, union_ids, dict(mode=mode, event=event, windows=windows, merge=merge, complete=complete,
        stop='fixed_windows_complete' if complete else 'move_cap', initial_action=sorted(terminal.items()),
        initial_bank=sorted(primary_bank), seconds=time.perf_counter()-started,
        scope='Independent proposal trajectories, complete-ID union, one original-y free count fit and support completion.')


def run(scenario, *, mode='union'):
    started = time.perf_counter()
    tick = time.perf_counter()
    primary, primary_meta = primary_receiver(scenario)
    primary_wall_seconds = time.perf_counter()-tick
    tick = time.perf_counter()
    event, event_count = select_event(scenario, primary_meta)
    selection_seconds = time.perf_counter()-tick
    tick = time.perf_counter()
    action, bank, meta = rescue(scenario, primary, primary_meta, event, mode=mode)
    rescue_wall_seconds = time.perf_counter()-tick
    return dict(action), dict(primary=primary_meta, primary_action=sorted(primary.items()),
        primary_wall_seconds=primary_wall_seconds, selected_event=event, eligible_events=event_count,
        selection_seconds=selection_seconds, rescue=meta, rescue_wall_seconds=rescue_wall_seconds,
        bank=sorted(bank), complete=bool(primary_meta['complete'] and meta['complete']), total_seconds=time.perf_counter()-started)
