"""Bounded integral-code references for frozen affine-cell likelihood queries; not a full receiver."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, OptimizeResult, linprog, milp
from scipy.sparse import coo_matrix, csr_matrix, vstack

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from framework.polar_tractable import bits, integer
from diagnose_cell_likelihood import affine_rules, frozen_cut, load_case
from diagnose_joint_prefix import polar_lp_graph


def integral_graph(code, constraints=()):
    _, _, symbols, original = polar_lp_graph(code)
    operations = list(original)
    variables = code.payload_bits + len(operations)
    _, _, _, free_bits = affine_rules(code, constraints)
    fixed = {}
    for key, rhs in constraints:
        nodes = [j for j in range(code.payload_bits) if key >> (code.payload_bits - 1 - j) & 1]
        if not nodes:
            continue
        final = nodes[0]
        for node in nodes[1:]:
            operations.append((final, node, variables))
            final = variables
            variables += 1
        if final in fixed and fixed[final] != rhs:
            raise ValueError('Conflicting affine equations')
        fixed[final] = rhs
    rows, columns, values, upper = [], [], [], []
    for nodes in operations:
        for coefficients, bound in (((1, -1, -1), 0), ((-1, 1, -1), 0), ((-1, -1, 1), 0), ((1, 1, 1), 2)):
            rows.extend([len(upper)] * 3); columns.extend(nodes); values.extend(coefficients); upper.append(bound)
    matrix = coo_matrix((values, (rows, columns)), shape=(len(upper), variables)).tocsc()
    lower_bounds, upper_bounds = np.zeros(variables), np.ones(variables)
    for node, value in fixed.items():
        lower_bounds[node] = upper_bounds[node] = value
    return dict(matrix=matrix, upper=np.array(upper), lower_bounds=lower_bounds, upper_bounds=upper_bounds,
                symbols=symbols, operations=operations, free_bits=free_bits)


def assignment(code, payload, graph):
    value = np.zeros(graph['matrix'].shape[1], dtype=np.uint8)
    value[:code.payload_bits] = payload
    for left, right, output in graph['operations']:
        value[output] = value[left] ^ value[right]
    symbols = graph['symbols']
    encoded = np.where(symbols >= 0, value[np.maximum(symbols, 0)], 0)
    if not np.array_equal(encoded, code.encode(payload)):
        raise AssertionError('Circuit changed the physical code')
    return value


def output_checks(keys, constraints, order):
    """Affine output parity basis; choose reliable outputs as the independent generator coordinates."""
    pivots, checks = {}, []
    rows = [(q, 0, r) for q, r in constraints] + [(keys[j], 1 << int(j), 0) for j in order]
    for key, mask, rhs in rows:
        while key:
            pivot = key.bit_length() - 1
            if pivot not in pivots:
                pivots[pivot] = key, mask, rhs
                break
            q, m, r = pivots[pivot]
            key, mask, rhs = key ^ q, mask ^ m, rhs ^ r
        if not key:
            if not mask and rhs:
                raise ValueError('Inconsistent affine equations')
            if mask:
                checks.append((mask, rhs))
    return checks


def parity_cut(values, check, rhs):
    indices = np.array([j for j in range(len(values)) if check >> j & 1])
    local = values[indices]
    forbidden = (local > .5).astype(int)
    if forbidden.sum() % 2 == rhs:
        forbidden[np.argmin(np.abs(local - .5))] ^= 1
    violation = float(1 - np.abs(local - forbidden).sum())
    return indices, 2 * forbidden - 1, int(forbidden.sum() - 1), violation


def adaptive_cell_lp(code, llr, constraints=(), *, rounds=8, seconds=10.):
    llr = np.asarray(llr, dtype=float)
    if rounds < 0 or seconds <= 0 or llr.shape != (code.n,) or not np.isfinite(llr).all():
        raise ValueError('Invalid adaptive LP budget')
    tick = time.perf_counter()
    graph = integral_graph(code, constraints)
    matrix, upper = graph['matrix'], graph['upper']
    keys = [integer(row) for row in code.encode(np.eye(code.payload_bits, dtype=np.uint8)).T]
    objective = np.zeros(matrix.shape[1]); active = graph['symbols'] >= 0
    np.add.at(objective, graph['symbols'][active], llr[active])
    offset = float(-np.logaddexp(0., -llr).sum())
    seen, history, payload, reason = set(), [], None, 'round_cap'
    bound = float(-np.logaddexp(0., -np.abs(llr)).sum())
    setup_seconds = time.perf_counter() - tick
    tick = time.perf_counter()
    for step in range(rounds + 1):
        remaining = seconds - (time.perf_counter() - tick)
        if remaining <= 0:
            reason = 'time_cap'; break
        start = time.perf_counter()
        result = linprog(objective, A_ub=matrix, b_ub=upper, bounds=np.column_stack((graph['lower_bounds'], graph['upper_bounds'])),
                         method='highs', options={'time_limit': remaining})
        row = dict(step=step, status=int(result.status), solve_seconds=time.perf_counter() - start, added_cuts=0)
        history.append(row)
        if not result.success:
            if result.status != 1:
                raise RuntimeError(f'Feasible code relaxation failed: {result.message}')
            reason = 'lp_limit'; break
        bound = min(bound, offset - float(result.fun))
        value = np.where(active, result.x[np.maximum(graph['symbols'], 0)], 0.)
        fractional = int(np.count_nonzero(np.minimum(result.x, 1 - result.x) > 1e-7))
        row.update(max_log_leaf_upper=bound, fractional_variables=fractional)
        if not fractional:
            rounded = np.rint(result.x).astype(np.uint8)
            exact = assignment(code, rounded[:code.payload_bits], graph)
            if not np.array_equal(rounded, exact):
                raise AssertionError('Integral LP result does not encode')
            payload = integer(rounded[:code.payload_bits]); reason = 'integral_optimum'; break
        if step == rounds:
            break
        start = time.perf_counter()
        order = np.argsort(np.minimum(value, 1 - value), kind='stable')
        checks = output_checks(keys, constraints, order)
        extra, extra_upper = [], []
        for mask, rhs in checks:
            indices, signs, limit, violation = parity_cut(value, mask, rhs)
            signature = (mask, tuple(signs))
            if violation <= 1e-7 or signature in seen:
                continue
            seen.add(signature)
            coefficients = np.zeros(matrix.shape[1])
            nodes = graph['symbols'][indices]; keep = nodes >= 0
            np.add.at(coefficients, nodes[keep], signs[keep])
            extra.append(coefficients); extra_upper.append(limit)
        row.update(added_cuts=len(extra), checks_tested=len(checks), cut_seconds=time.perf_counter() - start)
        if not extra:
            reason = 'no_cut_in_selected_basis'; break
        matrix = vstack((matrix, csr_matrix(np.array(extra))), format='csc')
        upper = np.concatenate((upper, extra_upper))
    return dict(reason=reason, seconds=time.perf_counter() - tick, setup_seconds=setup_seconds,
                history=history, max_log_leaf_upper=bound, payload=payload, added_cuts=len(seen),
                variables=matrix.shape[1], inequalities=matrix.shape[0], nonzeros=matrix.nnz,
                formal_interval_certificate=False)


def highs_start(objective, matrix, upper, graph, start, seconds, presolve):
    import highspy
    solver = highspy.Highs()
    for name, value in dict(output_flag=False, time_limit=seconds, mip_rel_gap=0., presolve='on' if presolve else 'off').items():
        if solver.setOptionValue(name, value) != highspy.HighsStatus.kOk:
            raise RuntimeError(f'HiGHS rejected option {name}')
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = matrix.shape[1], matrix.shape[0]
    lp.col_cost_, lp.col_lower_, lp.col_upper_ = objective, graph['lower_bounds'], graph['upper_bounds']
    lp.row_lower_, lp.row_upper_ = np.full(len(upper), -np.inf), upper
    lp.integrality_ = [highspy.HighsVarType.kInteger] * len(objective)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = matrix.indptr, matrix.indices, matrix.data
    if solver.passModel(lp) != highspy.HighsStatus.kOk:
        raise RuntimeError('HiGHS rejected integral model')
    if start is not None:
        solution = highspy.HighsSolution(); solution.col_value = start.astype(float); solution.value_valid = True
        if solver.setSolution(solution) != highspy.HighsStatus.kOk:
            raise RuntimeError('HiGHS rejected supplied feasible start')
    solver.run()
    status, info, solution = solver.getModelStatus(), solver.getInfo(), solver.getSolution()
    codes = {highspy.HighsModelStatus.kOptimal: 0, highspy.HighsModelStatus.kTimeLimit: 1,
             highspy.HighsModelStatus.kInfeasible: 2}
    if status not in codes:
        raise RuntimeError(f'Unexpected HiGHS status: {solver.modelStatusToString(status)}')
    return OptimizeResult(status=codes[status], message=solver.modelStatusToString(status),
                          x=np.asarray(solution.col_value) if solution.value_valid else None,
                          fun=info.objective_function_value, mip_dual_bound=info.mip_dual_bound,
                          mip_node_count=info.mip_node_count, version=solver.version())


def solve_cell(code, llr, constraints=(), *, seconds=10., incumbents=(), excluded=(), graph=None, engine='scipy', presolve=True):
    llr = np.asarray(llr, dtype=float)
    if llr.shape != (code.n,) or not np.isfinite(llr).all() or seconds <= 0 or engine not in ('scipy', 'highs-start'):
        raise ValueError('Require finite original-channel LLRs and a positive time limit')
    tick = time.perf_counter()
    graph = integral_graph(code, constraints) if graph is None else graph
    matrix, upper = graph['matrix'], graph['upper']
    objective = np.zeros(matrix.shape[1])
    active = graph['symbols'] >= 0
    np.add.at(objective, graph['symbols'][active], llr[active])
    offset = float(-np.logaddexp(0., -llr).sum())
    excluded = set(map(int, excluded))
    candidates = {}
    for word in set(map(int, incumbents)) - excluded:
        if word < 0 or word >= 1 << code.payload_bits or any(((word & q).bit_count() & 1) != r for q, r in constraints):
            raise ValueError('Invalid supplied incumbent')
        value = assignment(code, bits(word, code.payload_bits), graph)
        candidates[word] = float(objective @ value)
    extra, extra_upper = [], []
    for word in excluded:
        if word < 0 or word >= 1 << code.payload_bits:
            raise ValueError('Invalid excluded payload')
        payload = bits(word, code.payload_bits).astype(int)
        row = np.zeros(len(objective)); row[:code.payload_bits] = 2 * payload - 1
        extra.append(row); extra_upper.append(float(payload.sum() - 1))
    cutoff = min(candidates.values()) if candidates else None
    if cutoff is not None:
        extra.append(objective); extra_upper.append(cutoff + 1e-8)
    if extra:
        matrix = vstack((matrix, csr_matrix(np.array(extra))), format='csc')
        upper = np.concatenate((upper, extra_upper))
    setup_seconds = time.perf_counter() - tick
    tick = time.perf_counter()
    if engine == 'scipy':
        result = milp(objective, integrality=np.ones(len(objective)), bounds=Bounds(graph['lower_bounds'], graph['upper_bounds']),
                      constraints=LinearConstraint(matrix, -np.inf, upper),
                      options=dict(time_limit=seconds, mip_rel_gap=0., presolve=presolve))
    else:
        start = assignment(code, bits(min(candidates, key=candidates.get), code.payload_bits), graph) if candidates else None
        result = highs_start(objective, matrix, upper, graph, start, seconds, presolve)
    elapsed = time.perf_counter() - tick
    returned = None
    if result.x is not None:
        rounded = np.rint(result.x).astype(np.uint8)
        if np.max(np.abs(result.x - rounded)) > 1e-5:
            raise AssertionError('Nonintegral solver incumbent')
        returned = integer(rounded[:code.payload_bits])
        exact = assignment(code, rounded[:code.payload_bits], graph)
        if (not np.array_equal(rounded, exact) or np.any(matrix @ exact > upper + 1e-6)
                or np.any(exact < graph['lower_bounds']) or np.any(exact > graph['upper_bounds']) or returned in excluded):
            raise AssertionError('Solver incumbent failed exact circuit/cell/exclusion validation')
        cost = float(objective @ exact)
        if abs(cost - result.fun) > 1e-5:
            raise AssertionError('Solver objective disagrees with original re-encoding')
        candidates[returned] = cost
    dual = getattr(result, 'mip_dual_bound', None)
    dual = float(dual) if dual is not None and np.isfinite(dual) else None
    if result.status == 2 and candidates:
        raise AssertionError('Solver declared infeasible despite a validated feasible cutoff')
    best = min(candidates, key=lambda v: (candidates[v], v)) if candidates else None
    independent_upper = float(-np.logaddexp(0., -np.abs(llr)).sum())
    max_upper = min(independent_upper, offset - dual) if dual is not None else independent_upper
    max_lower = offset - candidates[best] if best is not None else None
    if max_lower is not None and max_lower > max_upper + 1e-5:
        raise AssertionError('Reported objective bound excludes a feasible word')
    return dict(status=int(result.status), message=str(result.message), seconds=elapsed, setup_seconds=setup_seconds,
                engine=engine, engine_version=getattr(result, 'version', None), presolve=presolve,
                time_limit=seconds, variables=len(objective), inequalities=matrix.shape[0], nonzeros=matrix.nnz,
                solver_payload=returned, best_payload=best, best_log_leaf=max_lower, max_log_leaf_upper=max_upper,
                log_leaf_gap=max_upper - max_lower if max_lower is not None else None,
                optimal=result.status == 0, infeasible=result.status == 2, dual_objective_bound=dual,
                nodes=int(result.mip_node_count) if getattr(result, 'mip_node_count', None) is not None else None,
                supplied_incumbents=len(candidates) - int(returned is not None and returned not in incumbents),
                cutoff=cutoff, excluded=len(excluded), free_bits=graph['free_bits'], formal_interval_certificate=False)


def panel(source, lists, out, *, large=False, seconds=10., selection='all', engine='scipy', presolve=True):
    out.mkdir(parents=True, exist_ok=False)
    records = [json.loads(s) for s in (source / 'frames.jsonl').read_text().splitlines()]
    cuts = [json.loads(s) for s in (lists / 'cuts.jsonl').read_text().splitlines()]
    files = [Path(__file__), Path(__file__).with_name('diagnose_joint_prefix.py'),
             Path(__file__).with_name('diagnose_cell_likelihood.py'), ROOT / 'tests/polar_cell_integer_test.py']
    design = dict(selection=selection, oracle_context_selection=selection == 'true-child', no_truth_in_solver=True,
                  seconds_per_query=seconds, engine=engine, presolve=presolve,
                  method='binary XOR circuit with SCL incumbent objective cutoff',
                  source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                  inputs_sha256=hashlib.sha256((lists / 'cuts.jsonl').read_bytes()).hexdigest())
    (out / 'design.json').write_text(json.dumps(design, indent=2) + '\n')
    (out / 'sources').mkdir()
    for file in files:
        shutil.copy2(file, out / 'sources' / file.name)
    count = 0
    with (out / 'queries.jsonl').open('x') as handle:
        for cut in cuts:
            record = next(r for r in records if (r['seed'], r['snr'], r['frame']) == (cut['seed'], cut['snr'], cut['frame'])
                          and r['split'] == 'isolate' and not r['oracle'])
            scenario, labels = load_case(record, large)
            cells, states, _, trace, extraction = frozen_cut(scenario, record)
            assert trace == cut['trace'] and hashlib.sha256(scenario.y.tobytes()).hexdigest() == cut['y_sha256']
            model = scenario.model
            for query in cut['arms']['512' if large else '128']['queries']:
                j, i = query['child'], query['cell']
                if selection == 'true-child' and j != cut['true_index']:
                    continue
                state, cell = states[j], cells[i]
                p = cell.patterns[0]
                indices, mu, var = cell.moments(model)
                residual, variance = scenario.y - state.mean, state.variance.copy()
                residual[indices] += mu; variance[indices] -= var
                variance = np.maximum(variance, scenario.noise_var)
                llr = 2 * model.amplitudes[p] * residual[model.positions[p]] / variance[model.positions[p]]
                incumbent_ids = [model.split(w)[1] for w in query['words']]
                result = solve_cell(model.code, llr, cell.path, seconds=seconds, incumbents=incumbent_ids,
                                    engine=engine, presolve=presolve)
                truth = [w for w in labels if cell.contains(model, w)]
                witnesses = []
                for w in truth:
                    signs = 1 - 2 * model.code.encode(bits(model.split(w)[1], model.b)).astype(int)
                    witnesses.append(dict(word=w, log_leaf=float(-np.logaddexp(0., -signs * llr).sum())))
                word = model.word(p, bits(result['best_payload'], model.b)) if result['best_payload'] is not None else None
                row = dict(seed=cut['seed'], snr=cut['snr'], frame=cut['frame'], child=j, cell=i, result=result,
                           y_sha256=cut['y_sha256'], llr_sha256=hashlib.sha256(llr.tobytes()).hexdigest(),
                           word=word, word_is_true=word in labels, truth_witnesses=witnesses,
                           baseline_log_mass=query['log_mass_lower'], baseline_best=max(query['leaf_log_mass']),
                           extraction_seconds=extraction)
                handle.write(json.dumps(row, allow_nan=False) + '\n'); handle.flush(); count += 1
                print(dict(child=j, cell=i, status=result['status'], seconds=result['seconds'], true=row['word_is_true'],
                           best=result['best_log_leaf'], upper=result['max_log_leaf_upper'], nodes=result['nodes']), flush=True)
    (out / 'complete.json').write_text(json.dumps(dict(status='finished', records=count)) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--lists', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--large', action='store_true')
    parser.add_argument('--seconds', type=float, default=10.)
    parser.add_argument('--selection', choices=('all', 'true-child'), default='all')
    parser.add_argument('--engine', choices=('scipy', 'highs-start'), default='scipy')
    parser.add_argument('--no-presolve', action='store_true')
    args = parser.parse_args()
    panel(args.source, args.lists, args.out, large=args.large, seconds=args.seconds, selection=args.selection,
          engine=args.engine, presolve=not args.no_presolve)
