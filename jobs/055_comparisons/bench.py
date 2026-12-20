"""Local comparison panels. Keep the paper operating point, interpretation controls and transfer separate."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from common import ROOT, score, s

OUT = ROOT/"results/dec55"
# Seeds match Job 054 and the subsequent 100-user paper checks.
PANELS = {
    "li16": (6001001,6003001,100,16,[-8.,-7.5,-7.,-6.,-4.]),
    "li8": (5970301,5980001,100,8,[-5.6,-4.,-3.5,-3.,-2.,0.]),
    "li50": (6001001,6003001,100,50,[-8.1]),
    "li8low": (5970201,5980001,50,8,[-5.9,-4.,-2.,0.]),
    "li8high": (5970501,5980001,200,8,[-5.3,0.]),
    "li8long": (5970501,5980001,200,8,[-5.3,0.,3.]),
    "yan": (6011001,6013001,300,1,[9.2,9.6,10.,10.4,11.6,13.2]),
    "real": (5150001,5150001,300,1,[2.8,3.,3.4]),
}


def run(scenario, *, method):
    """The two selected operating policies. Both return complete message counts and receiver metadata."""
    if method=="li":
        import li
        transfer = scenario.y.shape[1]==8
        _,meta = li.run(scenario,scalar=transfer,step=.7 if transfer else 1.)
        return Counter(meta["ca"]),meta
    if method=="yan":
        import yan
        _,meta = yan.run(scenario)
        return Counter(meta["verified"]),meta
    raise ValueError(method)


def li_case(b, seed, k, db, m, control):
    import li
    frame, words = li.transmit(b,seed,k,db,m)
    start = perf_counter()
    # The eight-antenna transfer uses a damped scalar Onsager update after finite-array stability checks.
    output, meta = li.run(frame,approx="printed" if control else "shared",scalar=m==8,step=.7 if m==8 else 1.)
    elapsed = perf_counter()-start
    pairs = {a>>68 for a in words}
    ids = meta["ids"]
    def found(options):
        return sum(any((p<<16|int(o)) in pairs for o in row) for p,row in zip(ids,options))
    stats = dict(pilot=len(set(ids)&{a>>84 for a in words}), coarse=found([v[:1] for v in meta["coarse"]]),
                 retained=found(meta["coarse"]), mp=found([[o] for o in meta["mp"]]), joint=found([[o] for o in meta["joint"]]))
    if control:
        signed = li.coarse(frame,li.amp(frame,scalar=m==8,step=.7 if m==8 else 1.)[1],"signed") if ids else []
        stats.update(signed=found(signed))
    stats.update(ca=meta["ca"],list_score=score(words,meta["ca"]))
    verified = meta["verified"]
    return words, output, elapsed, dict(**stats,verified=verified,checked=score(words,verified))


def execute(panel, i, control=False, levels=None):
    start,bank,k,m,grid = PANELS[panel]
    offset = i*2 if panel=="real" else i
    seed,public = start+offset,bank+offset
    if i<0:
        raise ValueError(i)
    prefix = panel+("-control" if control else "")
    if panel.startswith("li"):
        import li, soft
        soft.build()
        b = li.bank(public,pilot=400 if panel=="li8long" else 200)
        run = li_case
        files = ('li.py','soft.py','common.py')
    else:
        import yan
        b = yan.bank(public)
        run = yan.real_case if panel=="real" else yan.native_case
        files = ('yan.py','gf64.py','gf64.cpp','common.py')
    release = sha256(b"".join(Path(__file__).with_name(f).read_bytes() for f in files)).hexdigest()
    root = OUT/prefix/release
    root.mkdir(parents=True,exist_ok=True)
    for db in grid if levels is None else levels:
        path = root/f"{seed}_{db}.json"
        if path.exists():
            validate(json.loads(path.read_text()),seed,public,k,m,db)
            continue
        words,output,seconds,meta = run(b,seed,k,db,m,control)
        row = dict(panel=prefix,seed=seed,bank=public,m=m,db=db,seconds=seconds,action=sorted(output),**score(words,output),**meta)
        validate(row,seed,public,k,m,db)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(row,allow_nan=False))
        temp.replace(path)
        print(prefix,i,db,round(seconds,2),row["miss"],row["false"],flush=True)


def validate(row,seed,public,k,m,db):
    truth = s.words(seed,k,100)
    if (row["seed"],row["bank"],row["m"],row["db"])!=(seed,public,m,db):
        raise ValueError("Frame mismatch")
    if any(row[key]!=v for key,v in score(truth,row["action"]).items()) or len(row["action"])!=row["length"]:
        raise ValueError("Output mismatch")
    if "ca" in row and score(truth,row["ca"])!=row["list_score"]:
        raise ValueError("List mismatch")
    if "verified" in row and (score(truth,row["verified"])!=row["checked"] or not set(row["verified"])<=set(row["action"])):
        raise ValueError("Verification mismatch")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel",choices=PANELS)
    parser.add_argument("start",type=int)
    parser.add_argument("stop",type=int)
    parser.add_argument("--step",type=int,default=1)
    parser.add_argument("--control",action="store_true")
    parser.add_argument("--db",nargs="+",type=float)
    args = parser.parse_args()
    for i in range(args.start,args.stop,args.step):
        execute(args.panel,i,args.control,args.db)
