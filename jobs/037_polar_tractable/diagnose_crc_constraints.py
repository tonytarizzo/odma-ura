"""Local discovery diagnostic: force existing CRC bits during SCL, without changing the encoder or peeling."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from baselines.polar import append_crc
from rollback_frames import geometry, make_frame


def constrained_list(code, llr):
    """SCL with dynamic frozen CRC bits. All payload positions precede the existing appended CRC positions."""
    llr = np.asarray(llr,dtype=float)
    if llr.shape != (code.n,) or not np.isfinite(llr).all():
        raise ValueError("Require finite LLR per code symbol")
    indices = {int(position):i for i,position in enumerate(code.information)}
    crc = append_crc(np.eye(code.payload_bits,dtype=np.uint8),code.crc_bits)[:,code.payload_bits:]

    def visit(alpha, metrics, history, start):
        width,paths = alpha.shape[1],alpha.shape[0]
        if width == 1:
            index = indices.get(start,-1)
            if 0 <= index < code.payload_bits:
                both = metrics[:,None]+np.logaddexp(0.,-alpha*np.array([1.,-1.]))
                selected = np.argsort(both.ravel(),kind="stable")[:code.list_size]
                origins = selected//2
                bits = (selected%2).astype(np.uint8)[:,None]
                history = history[origins].copy()
                history[:,index] = bits[:,0]
                return bits,both.ravel()[selected],origins,history
            bits = (np.zeros((paths,1),dtype=np.uint8) if index < 0
                    else ((history@crc[:,index-code.payload_bits])%2)[:,None])
            return bits,metrics+np.logaddexp(0.,-(1.-2.*bits[:,0])*alpha[:,0]),np.arange(paths),history
        half = width//2
        a,b = alpha[:,:half],alpha[:,half:]
        f = np.logaddexp(0.,a+b)-np.logaddexp(a,b)
        left,left_metrics,origins,left_history = visit(f,metrics,history,start)
        a,b = a[origins],b[origins]
        right_alpha = b+(1.-2.*left)*a
        right,final_metrics,right_origins,right_history = visit(right_alpha,left_metrics,left_history,start+half)
        beta = np.concatenate((left[right_origins]^right,right),axis=1)
        return beta,final_metrics,origins[right_origins],right_history

    encoded,metrics,_,payloads = visit(llr[None,:],np.zeros(1),np.zeros((1,code.payload_bits),dtype=np.uint8),0)
    if not np.array_equal(encoded,code.encode(payloads)):
        raise AssertionError("Dynamic CRC constraints changed the encoded word")
    selected = np.argsort(metrics,kind="stable")
    return payloads[selected],metrics[selected]


def panel(out, seed, frames, patterns):
    model,balance = geometry(seed)
    model.code.list_size = 128
    for frame in range(frames):
        s,labels = make_frame(model,seed,frame)
        centered = s.y-(s.k-1)*model.mean
        local = model.amplitudes*centered[model.positions]
        # All large-fixture generator rows are distinct, with one constant row.
        assert len(model.groups)==model.code.n and len(model.groups[0])==1
        simple = np.abs(local).sum(1)+local[:,model.groups[0]].sum(1)-np.abs(local[:,model.groups[0]]).sum(1)
        selected = np.argsort(-simple,kind="stable")[:patterns]
        results = {}
        for name,decoder in (("native",model.code.decode_list),("constrained",lambda llr:constrained_list(model.code,llr))):
            started = time.perf_counter(); candidates = {}; sizes = []
            for pattern in selected:
                llr = 2*local[pattern]/(s.noise_var+(s.k-1)/model.n)
                payloads,metrics = decoder(llr)
                sizes.append(len(payloads))
                for payload in payloads:
                    word = model.word(pattern,payload)
                    _,values = model.symbols(word)
                    candidates[word] = float(centered[model.positions[pattern]]@values)
            seconds = time.perf_counter()-started
            ordered = sorted(candidates,key=lambda w:(-candidates[w],w))
            results[name] = dict(seconds=seconds,candidate_count=len(candidates),true_count=len(set(candidates)&set(labels)),
                top32_true=len(set(ordered[:32])&set(labels)),top32=ordered[:32],list_sizes=sizes,
                candidates=sorted(candidates.items()))
        assert set(w for w,v in results['native']['candidates']) <= set(w for w,v in results['constrained']['candidates'])
        row = dict(seed=seed,frame=frame,balance=balance,y_sha256=hashlib.sha256(s.y.tobytes()).hexdigest(),
            pattern_ids=selected.tolist(),truth=labels,arms=results)
        with (out/f"crc_{seed}.jsonl").open('a') as handle:
            handle.write(json.dumps(row)+'\n')
        print(seed,frame,{name:{k:a[k] for k in ('seconds','candidate_count','true_count','top32_true')}
                         for name,a in results.items()},flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=4501)
    parser.add_argument('--frames',type=int,default=2)
    parser.add_argument('--patterns',type=int,default=105)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    if (args.out/f'crc_{args.seed}.jsonl').exists():
        raise FileExistsError(args.out/f'crc_{args.seed}.jsonl')
    panel(args.out,args.seed,args.frames,args.patterns)
