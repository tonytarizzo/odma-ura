"""Local readback of the unequal-power Gaussian drivers, with paired shortlist controls."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "jobs/046_unknown_load"))
import fast_scl as scl
from baselines.odma_polar import ODMAPolarBaseline
from baselines.polar import _RELIABILITY

OUT = ROOT / "results/dec52_blind_noise/group_check"
scl.BINARY = OUT / "min.so"
# Same 48 paired public banks and frames as the earlier 250-user comparison.
SEEDS = [4810000+i for i in range(1,63) if i not in (3,8,13,18,21,24,29,34,39,42,45,50,55,60)]
LEVELS = {150:(.87,1.13), 250:(.64,.92,1.44), 300:(.5,.92,1.58)}


def build():
    source = scl.SOURCE.read_text()
    changes = {
        "return std::log1p(std::exp(-std::abs(x)));":"return 0.;",
        "(std::max(0., x+y) + correction(x+y)) - (std::max(x,y) + correction(x-y))":
            "std::copysign(std::min(std::abs(x),std::abs(y)),x*y)",
        "return branch[i] == branch[j] ? i < j : branch[i] < branch[j];":
            """if(branch[i]!=branch[j]) return branch[i]<branch[j];
                bool ai=branch[i]>branch[i^1], aj=branch[j]>branch[j^1];
                return ai==aj ? i<j : ai<aj;"""}
    for old,new in changes.items():
        if source.count(old)!=1:
            raise RuntimeError("Review changes to the 046 kernel")
        source = source.replace(old,new)
    path = OUT / "min.cpp"
    path.write_text(source)
    flags = ["-O3","-std=c++17","-ffp-contract=off","-shared","-fPIC"]
    if sys.platform == "darwin":
        sdk = subprocess.check_output(["xcrun","--show-sdk-path"],text=True).strip()
        flags += ["-nostdinc++","-isystem",sdk+"/usr/include/c++/v1"]
    binary = OUT / f"min-{os.getpid()}.so"
    subprocess.run([os.environ.get("CXX","c++"),*flags,path,"-o",binary],check=True)
    binary.replace(scl.BINARY)


def word(bits):
    return int.from_bytes(np.packbits(bits).tobytes(),"big") >> (-len(bits)%8)


def decode(model, y, k, var, arm):
    code, pos = model.polar, model.positions
    n, size = code.n, code.list_size
    amp = np.sqrt(model.pattern_energy/n)
    accepted, rounds = [], []
    u, met = np.empty((size,n),np.uint8), np.empty(size)
    bits = code.payload_bits
    fn, syndrome = scl._kernel(), scl._syndromes(bits,16)
    for it in range(50):
        slack = (10 if arm=="adapt" else 20) if it==0 else (0 if arm in ("adapt","first20") else 20)
        width = k+slack-len(accepted)
        if width<=0:
            break
        ranks = np.abs(y)[pos].sum(1)
        cand = np.argsort(-ranks,kind="stable")[:width]
        energy = np.bincount(pos[cand].ravel(),weights=np.repeat(amp[cand]**2,n),minlength=len(y))
        passes = 0
        for p in cand:
            at, a = pos[p], amp[p]
            scale = 1. if len(model.power_levels)==2 else a
            llr = 2*scale*y[at]/(var+energy[at]-a*a)
            paths = fn(llr,code.frozen.view(np.uint8),n,size,0,u,met)
            data = u[:paths,code.information]
            valid = np.flatnonzero(np.bitwise_xor.reduce(data*syndrome,axis=1)==0)
            if len(valid):
                payload = data[valid[0],:bits]
                accepted.append((int(p)<<bits)|word(payload))
                passes += 1
                y[at] -= a*(1.-2.*code.encode(payload))
                energy[at] -= a*a
        rounds.append(passes)
        # The scripts test equality only after the entire pass. Overshoot is possible.
        if not passes or len(accepted)==k:
            break
    return accepted, rounds


def run(task):
    k, seed, arm, dbs = task
    bank = 5219100+k if arm.startswith("fixed") else seed
    prefix = 13 if arm.endswith("13") else 14
    n = 512 if k==150 else 256
    model = ODMAPolarBaseline(100,30000,bank,prefix_bits=prefix,code_length=n,power_levels=LEVELS[k])
    model.polar.information = _RELIABILITY[_RELIABILITY<n][-model.polar.k:]
    if arm.startswith(("groups","fixed")):
        count = model.num_patterns
        j = np.arange(1,count+1)
        idx = (j>=count/2).astype(int) if k==150 else np.where(j<count/3,0,np.where(j>2*count/3,2,1))
        model.pattern_energy = np.array(LEVELS[k])[idx]
    bits = np.random.default_rng([46101,seed]).integers(2,size=(k,100),dtype=np.uint8)
    truth = [word(x) for x in bits]
    z = np.random.default_rng([46102,seed]).standard_normal(30000)
    tags = model._prefix_indices(bits)
    signs = (1.-2.*model.polar.encode(bits[:,prefix:]))*np.sqrt(model.pattern_energy[tags,None]/n)
    mask = (1<<model.polar.payload_bits)-1
    for db in dbs:
        path = OUT / f"{k}-{seed}-{arm}-{db}.json"
        if path.exists():
            continue
        var = 1/(200*10**(db/1000))
        y = z*np.sqrt(var)
        for s,at in zip(signs,model.positions[tags]):
            y[at] += s
        ans, rounds = decode(model,y,k,var,arm)
        suffixes = {w&mask for w in ans}
        row = dict(k=k,seed=seed,bank=bank,arm=arm,db=db,miss=sum(w not in ans for w in truth),
                   capped=sum(w not in ans[:k] for w in truth),suffix=sum((w&mask) not in suffixes for w in truth),
                   false=(Counter(ans)-Counter(truth)).total(),rounds=rounds,action=ans)
        path.write_text(json.dumps(row))
        print(path.name,row["miss"],row["false"],len(ans),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arms = ["groups","groups13","fixed","fixed13","adapt","first20","keep20"]
    p.add_argument("--arms",nargs="+",choices=arms,default=["groups"])
    p.add_argument("--db",nargs="+",type=int,default=[270,280,290,295,300,310,315,320,330,350],help="centidB")
    p.add_argument("--k",type=int,choices=LEVELS,default=250)
    p.add_argument("--workers",type=int,default=3)
    args = p.parse_args()
    if any(a.endswith("13") for a in args.arms) and args.k!=150:
        p.error("The 13-bit comparison is specific to 150 users")
    OUT.mkdir(exist_ok=True,parents=True)
    build()
    seeds = SEEDS[:24] if args.k==150 else SEEDS
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(run,[(args.k,s,a,args.db) for a in args.arms for s in seeds]))
