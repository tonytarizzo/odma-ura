"""Compare payload-bit and parity-coordinate search for the same joint multiset beam guide."""

import argparse
from collections import Counter
import hashlib
import heapq
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from baselines.polar import PolarCode, append_crc
from framework.polar_tractable import ParityReference, PolarModel, PolarScenario, Work, independent, sparse_readout
from diagnose_beam import coefficient_bound


def parity_split(coefficients, character, value):
    """Restrict q.v=value by eliminating q's highest variable; all character dependencies remain exact."""
    pivot = 1 << (character.bit_length()-1)
    result = {}
    for key, coefficient in coefficients.items():
        changed = bool(key & pivot)
        target = key ^ character if changed else key
        result[target] = result.get(target, 0.) + coefficient * (-1 if changed and value else 1)
    return result, pivot


def payload_from_path(path):
    payload = 0
    for character, value in reversed(path):
        pivot = 1 << (character.bit_length()-1)
        if value ^ ((character & payload).bit_count() & 1):
            payload |= pivot
    return payload


def short_checks(keys):
    """All distinct three/four-character dependencies, using pair XORs rather than payload enumeration."""
    index, pairs, checks = {g:i for i,g in enumerate(keys)}, {}, set()
    for i,g in enumerate(keys):
        for j in range(i):
            target = g ^ keys[j]
            if target in index:
                checks.add(tuple(sorted((i,j,index[target]))))
            for pair in pairs.get(target, ()):
                checks.add(tuple(sorted((i,j,*pair))))
            pairs.setdefault(target, []).append((i,j))
    return sorted(checks)


def packed_check_bound(coefficients, checks):
    """Each disjoint violated parity check forces at least twice its smallest coefficient as loss."""
    costs = []
    for check in checks:
        values = coefficients[list(check)]
        if np.count_nonzero(values < 0) % 2:
            costs.append((float(np.min(np.abs(values))),check))
    used, penalty, count = set(), 0., 0
    for cost,check in sorted(costs, key=lambda item:(-item[0],item[1])):
        if not used.intersection(check):
            used.update(check)
            penalty += 2*cost
            count += 1
    return float(np.abs(coefficients).sum()-penalty), count


def polar_lp_graph(code):
    """Sparse XOR-polytope relaxation, with exact CRC/frozen constraints on integral assignments."""
    from scipy.sparse import coo_matrix
    variables, operations = code.payload_bits, []

    def xor_node(left, right):
        nonlocal variables
        if left == -1:
            return right
        if right == -1:
            return left
        if left == right:
            return -1
        output = variables
        variables += 1
        operations.append((left,right,output))
        return output

    crc = append_crc(np.eye(code.payload_bits,dtype=np.uint8),code.crc_bits)[:,code.payload_bits:]
    data = list(range(code.payload_bits))
    for column in crc.T:
        node = -1
        for bit in np.flatnonzero(column):
            node = xor_node(node,int(bit))
        data.append(node)
    symbols = [-1]*code.n
    for position,node in zip(code.information,data):
        symbols[int(position)] = node
    width = 1
    while width < code.n:
        for start in range(0,code.n,2*width):
            for offset in range(width):
                i,j = start+offset,start+offset+width
                symbols[i] = xor_node(symbols[i],symbols[j])
        width *= 2
    rows,columns,values,rhs = [],[],[],[]
    for nodes in operations:
        for coefficients,bound in (((1,-1,-1),0),((-1,1,-1),0),((-1,-1,1),0),((1,1,1),2)):
            row = len(rhs)
            rows.extend([row]*3); columns.extend(nodes); values.extend(coefficients); rhs.append(bound)
    matrix = coo_matrix((values,(rows,columns)),shape=(len(rhs),variables)).tocsr()
    return matrix,np.array(rhs),np.array(symbols),operations


def factor_lp_panel(out, seed, frames):
    from scipy.optimize import linprog
    from rollback_frames import geometry, make_frame
    model,_ = geometry(seed)
    started = time.perf_counter()
    matrix,rhs,symbols,_ = polar_lp_graph(model.code)
    setup_seconds = time.perf_counter()-started
    records = [json.loads(line) for line in (out/f"constraints_{seed}.jsonl").read_text().splitlines()]
    for frame in range(frames):
        s,labels = make_frame(model,seed,frame)
        previous = next(row for row in records if row['frame']==frame)
        assert hashlib.sha256(s.y.tobytes()).hexdigest() == previous['y_sha256']
        centered = s.y-(s.k-1)*model.mean
        local = model.amplitudes*centered[model.positions]
        selected = previous['pattern_ids'][:4]
        # The best supplied word is found by SCL on these probes; selection uses no truth.
        best_pattern = model.split(previous['top32'][0][0])[0]
        selected = list(dict.fromkeys([*selected,best_pattern]))
        outputs = []
        for pattern in selected:
            objective = np.zeros(matrix.shape[1])
            active = symbols >= 0
            np.add.at(objective,symbols[active],2*local[pattern,active])
            started = time.perf_counter()
            result = linprog(objective,A_ub=matrix,b_ub=rhs,bounds=(0.,1.),method='highs',options={'time_limit':30.})
            row = dict(pattern=pattern,status=int(result.status),seconds=time.perf_counter()-started)
            if result.success:
                bound = float(local[pattern].sum()-result.fun)
                payload = np.rint(result.x[:model.b]).astype(np.uint8)
                word = model.word(pattern,payload)
                _,values = model.symbols(word)
                score = float(centered[model.positions[pattern]] @ values)
                fractional = int((np.minimum(result.x,1-result.x)>1e-7).sum())
                row.update(bound=bound,pruned=bound<previous['threshold']-1e-8,
                    fractional_variables=fractional,rounded_word=word,rounded_score=score,
                    rounded_true=word in labels,integral_valid=bool(fractional==0 and abs(bound-score)<1e-7))
            outputs.append(row)
        record = dict(seed=seed,frame=frame,variables=matrix.shape[1],inequalities=matrix.shape[0],
            nonzeros=matrix.nnz,setup_seconds=setup_seconds,threshold=previous['threshold'],roots=outputs)
        with (out/f"factor_lp_{seed}.jsonl").open('a') as handle:
            handle.write(json.dumps(record)+'\n')
        print(record,flush=True)


def joint_children(s, work, states, width, *, mode="parity", node_limit=2000000, key_limit=4000000, tolerance=1e-10):
    if mode not in ("payload", "parity") or not states or len({len(w) for w in states}) != 1:
        raise ValueError("Require one depth of joint states and a declared coordinate rule")
    start = time.perf_counter()
    model, depth = work.model, len(states[0])
    remaining = s.k-depth-1
    if remaining < 0:
        raise ValueError("No remaining user")
    variance = s.noise_var+remaining/model.n
    keys = sorted(model.groups)
    roots, bases, heap, retained = [], [], [], {}
    serial = popped = leaves = live_keys = peak_keys = 0
    for parent, words in enumerate(states):
        centered = s.y-sum((work.atom(w) for w in words), np.zeros(model.n))-remaining*model.mean
        local = model.amplitudes*centered[model.positions]/variance
        coefficients = np.stack([local[:, model.groups[g]].sum(1) for g in keys], axis=1)
        roots.append(coefficients)
        orbit = math.lgamma(depth+2)-sum(math.lgamma(c+1) for c in Counter(words).values())
        bases.append(orbit-(centered@centered+1)/(2*variance))
        upper = np.abs(coefficients).sum(1)
        if 0 in model.groups:
            upper += coefficients[:, keys.index(0)]-np.abs(coefficients[:, keys.index(0)])
        for pattern in range(model.p):
            heap.append((-(bases[-1]+upper[pattern]), serial, parent, pattern, (1 << model.b)-1, (), None))
            serial += 1
    heapq.heapify(heap)
    setup_seconds, peak_nodes = time.perf_counter()-start, len(heap)
    threshold, reason = -np.inf, "bound"
    while heap and -heap[0][0] >= threshold-tolerance:
        if popped >= node_limit or live_keys > key_limit:
            reason = "node_cap" if popped >= node_limit else "frontier_key_cap"
            break
        _, _, parent, pattern, free, path, coefficients = heapq.heappop(heap)
        popped += 1
        if coefficients is None:
            coefficients = dict(zip(keys, roots[parent][pattern]))
        else:
            live_keys -= len(coefficients)
        if free:
            active = [g for g in coefficients if g and coefficients[g] != 0.]
            character = (max(active, key=lambda g: (abs(coefficients[g]), -g)) if mode == "parity" and active
                         else 1 << (free.bit_length()-1))
            assert character & free == character
            for value in (0, 1):
                child, pivot = parity_split(coefficients, character, value)
                upper = bases[parent]+coefficient_bound(child)
                if upper >= threshold-tolerance:
                    heapq.heappush(heap, (-upper, serial, parent, pattern, free ^ pivot, path+((character,value),), child))
                    serial += 1
                    live_keys += len(child)
        else:
            leaves += 1
            payload = payload_from_path(path)
            word = (pattern << model.b) | payload
            child = tuple(sorted((*states[parent], word)))
            if child not in retained:
                residual = s.y-sum((work.atom(w) for w in child), np.zeros(model.n))-remaining*model.mean
                orbit = math.lgamma(depth+2)-sum(math.lgamma(c+1) for c in Counter(child).values())
                score = orbit-residual@residual/(2*variance)
                assert abs(score-(bases[parent]+coefficients.get(0,0.)-math.log(1+Counter(states[parent])[word]))) < 1e-8
                retained[child] = score
                ordered = sorted(retained, key=lambda w: (-retained[w], w))[:width]
                retained = {w: retained[w] for w in ordered}
                if len(retained) == width:
                    threshold = retained[ordered[-1]]
        peak_nodes = max(peak_nodes, len(heap))
        peak_keys = max(peak_keys, live_keys)
    ordered = sorted(retained, key=lambda w: (-retained[w], w))
    scores = np.array([retained[w] for w in ordered])
    frontier = -heap[0][0] if heap else None
    complete = bool(not heap or frontier < threshold-tolerance)
    return ordered, scores, dict(mode=mode, complete=complete, reason=reason, nodes=popped, created=serial, leaves=leaves,
        peak_nodes=peak_nodes, peak_frontier_keys=peak_keys, root_bytes=sum(c.nbytes for c in roots),
        threshold=float(threshold) if np.isfinite(threshold) else None, frontier_upper=frontier,
        gap=float(max(0.,frontier-threshold)) if frontier is not None and np.isfinite(threshold) else None,
        setup_seconds=setup_seconds, seconds=time.perf_counter()-start, parent_count=len(states),
        pattern_roots=len(states)*model.p, cached_waveform_bytes=sum(a.nbytes for a in work.atoms.values()))


def run(scenario, *, width=32, mode="parity", node_limit=2000000):
    work, states, trace = Work(scenario.model), [()], []
    for _ in range(scenario.k):
        states, scores, info = joint_children(scenario, work, states, width, mode=mode, node_limit=node_limit)
        trace.append(info)
        if not info["complete"]:
            raise RuntimeError(f"Joint guide unresolved at depth {len(trace)}: {info}")
    counts, _ = sparse_readout(states, np.exp(scores-logsumexp(scores)), scenario.k)
    return counts, dict(trace=trace, target="physical count posterior conditioned on the same guide beam", mode=mode)


def fixture(seed, db, frame):
    root = ROOT/f"jobs/035_polar_decoders/results_all_decoders/B14_n256_balanced_iid_D2_s{seed}"
    with np.load(root/"encoder.npz") as z:
        model = PolarModel(PolarCode(6,32,8,16),z["positions"],z["amplitudes"],256)
    with np.load(root/f"inputs/iid_K26_EbN0{db}.npz") as z:
        s = PolarScenario(model,z["y"][frame],26,float(z["noise_var"]))
        truth = list(map(int,z["message_ids"][frame]))
    return s, truth


def small_panel(out):
    for seed, db, frame in ((3202,4,0),(3202,4,2),(3203,4,0),(3203,10,0)):
        s, truth = fixture(seed,db,frame)
        results = {}
        for mode in ("payload","parity"):
            counts, meta = run(s,mode=mode)
            results[mode] = dict(output=sorted(counts.items()), misses=26-(Counter(counts)&Counter(truth)).total(), **meta)
        assert results["payload"]["output"] == results["parity"]["output"]
        row = dict(seed=seed,db=db,frame=frame,y_sha256=hashlib.sha256(s.y.tobytes()).hexdigest(),arms=results)
        with (out/"small.jsonl").open("a") as handle:
            handle.write(json.dumps(row)+"\n")
        print(seed,db,frame, {mode:(sum(b["nodes"] for b in a["trace"]),sum(b["seconds"] for b in a["trace"]))
                            for mode,a in results.items()},flush=True)


def large_panel(out, seed, frames, node_limit):
    from rollback_frames import geometry, make_frame
    model, balance = geometry(seed)
    for frame in range(frames):
        s, labels = make_frame(model,seed,frame)
        rows = {}
        # Probe the unpeeled observation. Neither arm is given truth, active patterns, or an SIC initialization.
        for mode in ("payload","parity"):
            work = Work(model)
            states, scores, info = joint_children(s,work,[()],32,mode=mode,node_limit=node_limit)
            discovered = {w for state in states for w in state}
            true_scores = {w:float((s.y-99*model.mean) @ model.waveform(w)) for w in labels}
            proposed_scores = {w:float((s.y-99*model.mean) @ model.waveform(w)) for w in discovered}
            rows[mode] = dict(states=states,guide_scores=scores.tolist(),new_true=len(discovered & set(labels)),
                best_true_correlation=max(true_scores.values()),
                proposed_correlations=proposed_scores,true_correlations=true_scores,**info)
        row = dict(seed=seed,frame=frame,balance=balance,y_sha256=hashlib.sha256(s.y.tobytes()).hexdigest(),arms=rows)
        with (out/f"large_{seed}.jsonl").open("a") as handle:
            handle.write(json.dumps(row)+"\n")
        print(seed,frame,{m:{k:a[k] for k in ("complete","nodes","leaves","gap","new_true","seconds")}
                         for m,a in rows.items()},flush=True)


def constraint_panel(out, seed, frames):
    from rollback_frames import geometry, make_frame
    model, balance = geometry(seed)
    keys = sorted(g for g in model.groups if g)
    started = time.perf_counter()
    checks = short_checks(keys)
    pivots = {}
    for check in checks:
        independent(sum(1 << i for i in check),pivots)
    construction = dict(checks=dict(Counter(map(len,checks))),rank=len(pivots),
        full_dependency_dimension=len(keys)-model.b,covered_characters=len(set(i for c in checks for i in c)),
        seconds=time.perf_counter()-started)
    # Freeze a cheap valid-word lower bound before inspecting labels: one shared unpeeled context, 105 patterns.
    model.code.list_size = 128
    for frame in range(frames):
        s, labels = make_frame(model,seed,frame)
        centered = s.y-(s.k-1)*model.mean
        started = time.perf_counter()
        local = model.amplitudes*centered[model.positions]
        coeff = np.stack([local[:,model.groups[g]].sum(1) for g in keys],axis=1)
        constant = local[:,model.groups[0]].sum(1) if 0 in model.groups else np.zeros(model.p)
        simple = constant+np.abs(coeff).sum(1)
        checked = np.array([constant[p]+packed_check_bound(coeff[p],checks)[0] for p in range(model.p)])
        bound_seconds = time.perf_counter()-started
        selected = np.argsort(-simple,kind="stable")[:105]
        started = time.perf_counter()
        work, candidates, sources = Work(model), {}, {}
        for pattern in selected:
            llr = 2*local[pattern]/(s.noise_var+(s.k-1)/model.n)
            payloads,_ = model.code.decode_list(llr)
            words = {model.word(pattern,v) for v in payloads}
            reference = ParityReference(model,pattern,centered,1.,work)
            basis = {(int(pattern) << model.b)|v for v in reference.candidates(1,32)}
            for name,pool in (("scl",words),("basis",basis)):
                sources.setdefault(name,set()).update(pool)
            for word in words|basis:
                p,values = model.symbols(word)
                candidates[word] = float(centered[model.positions[p]] @ values)
        discovery_seconds = time.perf_counter()-started
        ordered = sorted(candidates,key=lambda w:(-candidates[w],w))
        threshold = candidates[ordered[31]]
        true_scores = {w:float(centered[model.positions[model.split(w)[0]]] @ model.symbols(w)[1]) for w in labels}
        row = dict(seed=seed,frame=frame,balance=balance,construction=construction,
            y_sha256=hashlib.sha256(s.y.tobytes()).hexdigest(),bound_seconds=bound_seconds,
            discovery_seconds=discovery_seconds,pattern_ids=selected.tolist(),candidate_count=len(candidates),
            source_counts={name:len(pool) for name,pool in sources.items()},
            source_true={name:len(pool & set(labels)) for name,pool in sources.items()},
            top32=[[w,candidates[w]] for w in ordered[:32]],top32_true=len(set(ordered[:32]) & set(labels)),
            threshold=threshold,best_true=max(true_scores.values()),true_above_threshold=sum(v>=threshold for v in true_scores.values()),
            true_correlations=true_scores,candidates=sorted(candidates.items()),
            simple_bound_max=float(simple.max()),check_bound_max=float(checked.max()),
            patterns_unresolved_simple=int((simple>=threshold).sum()),patterns_unresolved_checked=int((checked>=threshold).sum()),
            max_check_reduction=float((simple-checked).max()),mean_check_reduction=float((simple-checked).mean()))
        with (out/f"constraints_{seed}.jsonl").open("a") as handle:
            handle.write(json.dumps(row)+"\n")
        print(seed,frame,{k:row[k] for k in ("construction","candidate_count","source_true","top32_true",
            "true_above_threshold","threshold","simple_bound_max","check_bound_max","patterns_unresolved_checked",
            "bound_seconds","discovery_seconds")},flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--study",choices=("small","large","constraints","factor_lp"),required=True)
    parser.add_argument("--seed",type=int,default=4501)
    parser.add_argument("--frames",type=int,default=2)
    parser.add_argument("--nodes",type=int,default=4000)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    target=args.out/("small.jsonl" if args.study=="small" else f"{args.study}_{args.seed}.jsonl")
    if target.exists():
        raise FileExistsError(target)
    if args.study=="small":
        small_panel(args.out)
    elif args.study=="large":
        large_panel(args.out,args.seed,args.frames,args.nodes)
    elif args.study=="constraints":
        constraint_panel(args.out,args.seed,args.frames)
    else:
        factor_lp_panel(args.out,args.seed,args.frames)
