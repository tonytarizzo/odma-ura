"""Exact affine-character contraction of the polar/CRC graph, with approximate BP guidance."""

from collections import Counter
import time

import numpy as np

from framework.polar_tractable import integer
from diagnose_cell_affine_basis import affine_cell
from diagnose_cell_bp import ParityGraph, belief_propagation, polar_graph, project_payload
from diagnose_cell_likelihood import affine_scl


def quotient_graph(code,constraints=()):
    graph,symbols,operations=polar_graph(code,constraints)
    keys=[1<<(code.payload_bits-1-j) for j in range(code.payload_bits)]
    for a,b,out in operations:
        if out!=len(keys):raise AssertionError('Native circuit is not topologically indexed')
        keys.append(keys[a]^keys[b])
    cell=affine_cell(keys,code.payload_bits,constraints)
    classes={key:j for j,key in enumerate(sorted(set(cell.keys)-{0}))}
    mapping=np.array([classes.get(key,-1) for key in cell.keys],dtype=int)
    phases=(cell.signs<0).astype(np.uint8)
    checks={};removed=0
    for nodes,rhs in graph.groups:
        for row,value in zip(nodes,rhs):
            counts=Counter(int(mapping[node]) for node in row if mapping[node]>=0)
            reduced=tuple(sorted(node for node,count in counts.items() if count%2))
            target=int(value)^int(np.bitwise_xor.reduce(phases[row]))
            if not reduced:
                if target:raise ValueError('Contradictory contracted constraint')
                removed+=1;continue
            if reduced in checks and checks[reduced]!=target:raise ValueError('Inconsistent duplicate check')
            checks[reduced]=target
    quotient=ParityGraph.build(len(classes),list(checks),list(checks.values()))
    output_mapping=np.array([mapping[node] if node>=0 else -1 for node in symbols])
    output_phases=np.array([phases[node] if node>=0 else 0 for node in symbols],dtype=np.uint8)
    return dict(graph=quotient,keys=tuple(classes),payload_mapping=mapping[:code.payload_bits],
        payload_phases=phases[:code.payload_bits],output_mapping=output_mapping,output_phases=output_phases,
        original_mapping=mapping,original_phases=phases,free_bits=cell.free.bit_count(),
        stats=dict(original_variables=graph.variables,variables=quotient.variables,original_edges=graph.edges,
            edges=quotient.edges,constant_nodes=int(np.count_nonzero(mapping<0)),
            merged_nodes=int(np.count_nonzero(mapping>=0))-quotient.variables,removed_trivial_checks=removed,
            unique_checks=len(checks),original_checks=sum(len(nodes) for nodes,_ in graph.groups)))


def quotient_guided_words(code,llr,constraints,data,width=128,iterations=50,damping=.5,cap=30.,
                          checkpoints=(5,20,50),list_provider=affine_scl):
    tick=time.perf_counter();graph=data['graph'];mapping=data['output_mapping'];phases=data['output_phases']
    active=mapping>=0;prior=np.zeros(graph.variables)
    np.add.at(prior,mapping[active],llr[active]*(1.-2.*phases[active]))
    if graph.variables:
        snapshots,stats=belief_propagation(graph,prior,iterations,damping,cap,checkpoints)
    else:
        snapshots={step:dict(llr=np.empty(0),violations=0,maximum_message_change=0.) for step in checkpoints}
        stats=dict(iterations=0,edge_message_updates=0,damping=damping,message_cap=cap,exact_on_loopy_graph=False)
    words={};rows=[];work=Counter()
    for step,snapshot in snapshots.items():
        posterior=snapshot['llr'];payload=data['payload_phases'].copy();pm=data['payload_mapping'];pa=pm>=0
        payload[pa]^=(posterior[pm[pa]]<0).astype(np.uint8)
        projected=project_payload(code,payload,constraints);words[integer(projected)]=projected
        guide=np.asarray(llr).copy();guide[active]=(1.-2.*phases[active])*posterior[mapping[active]]
        payloads,_,meta=list_provider(code,guide,constraints,width);work.update(meta['work'])
        for payload in payloads:words[integer(payload)]=payload
        rows.append(dict(step=step,violations=snapshot['violations'],maximum_message_change=snapshot['maximum_message_change'],
            projected_word=integer(projected),list_words=[integer(row) for row in payloads]))
    return np.array(list(words.values()),dtype=np.uint8),dict(seconds=time.perf_counter()-tick,bp=stats,
        scl_work=dict(work),checkpoints=rows,candidate_count=len(words),proposal_only=True,
        physical_mass_from_modified_llrs=False,quotient=data['stats'])
