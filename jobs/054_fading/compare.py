"""Job 054 paired controls. Public design varies independently of observations unless a fixed bank is specified."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

import fading as f
import paper
import study
import summary

OUT = f.OUT/"comparison"
ORIGINAL = f.ROOT/"results/dec51_stalls/cluster/records/shelf.diverse.blind-91f247cd4f828037-85b0dd9365"
MARKERS = {100:-5.3,150:-5.,200:-4.6,250:-4.,300:-3.}
PILOT = {1:.25,8:.25,50:.30}
FORMATS = {"paper":(1024,True),"1024b":(1024,False),"512q":(512,True),"512b":(512,False),
           "256q":(256,True),"256b":(256,False)}
VARIANTS = {"script":dict(scale="script"),"tin":dict(scale="tin"),"direct":dict(refit=False),
            "pilot20":dict(fraction=.20),"pilot30":dict(fraction=.30)}
GRIDS = {
    100:(-5.9,-5.6,-5.3,-5.,-4.7,-4.4,-4.1),
    150:(-5.8,-5.5,-5.25,-5.,-4.75,-4.5,-4.1),
    200:(-5.6,-5.3,-5.,-4.8,-4.6,-4.4,-4.1,-3.8),
    250:(-5.2,-4.9,-4.6,-4.3,-4.,-3.7,-3.4),
    300:(-4.25,-4.,-3.75,-3.5,-3.25,-3.,-2.75,-2.5,-2.25),
}


def reference_params(arm,m):
    params = dict(VARIANTS.get(arm,{}))
    return FORMATS.get(arm,FORMATS["paper"]),params.pop("fraction",PILOT[m]),params


def plan(panel):
    # Each entry is n, K, M, transmit dB, law, designs. Reuse noise and channel draws within a seed.
    if panel == "directions":
        return 5440000,12,[(3200,k,m,-3.-10*np.log10(m/8),law,("half",)) for k in (250,320)
                           for m in (4,8,16) for law in ("fixed_norm","rayleigh")]
    if panel == "checks":
        return 5441000,16,[(3200,k,8,db,"rayleigh",("crc","tag16","tag17","half"))
                           for k,db in ((5,3.),(200,-4.6),(300,-3.5),(320,-3.))]
    if panel == "quiet":
        return 5442000,12,[(n,k,8,db,law,("half","q32","q0")) for n,k,db,law in (
            (3200,5,-3.,"rayleigh"),(3200,200,-4.6,"rayleigh"),(3200,320,-3.,"rayleigh"),
            (3200,250,-3.,"corr70"),(30000,250,-5.,"rayleigh"))]
    if panel == "budget":
        return 5441000,16,[(n,k,m,db,law,("cap17","cap18")) for n,k,m,db,law,_ in plan("checks")[2]]
    if panel == "dimensions":
        return 5443000,12,[(n,250,1,db,law,("half","equal")) for n in (15000,30000)
                           for db,law in ((3.,"unit"),(3.,"phase"),(13.5,"rayleigh"))]
    if panel == "real_grid":
        return 5444000,16,[(15000,250,1,db,"unit",("half","shelf")) for db in (3.,4.,5.,6.,7.,8.,10.)]
    if panel == "array":
        return 5440000,12,[(3200,k,4,-3.+10*np.log10(2.),law,("matched",)) for k in (250,320)
                           for law in ("fixed_norm","rayleigh")]
    if panel == "reference":
        return 5450000,16,[(3200,k,8,db,"rayleigh",("paper","half","equal")) for k,db in MARKERS.items()]
    if panel == "formats":
        return 5451000,10,[(3200,k,8,db,"rayleigh",tuple(FORMATS)) for k,db in ((100,-5.3),(250,-4.))]
    if panel == "formats_long":
        return 5452000,12,[(n,250,8,-4.,"rayleigh",("256b","512q")) for n in (15000,30000)]
    if panel == "lengths":
        return 5452000,12,[(n,250,8,db,"rayleigh",("paper","half","equal"))
                           for n in (3200,15000,30000) for db in (-5.,-4.)]
    if panel == "long_grid":
        return 5452000,12,[(n,250,8,db,"rayleigh",("paper","half","equal"))
                           for n in (15000,30000) for db in (-6.75,-6.25,-5.75,-5.5)]
    if panel == "occupied":
        return 5452000,12,[(n,250,8,-4.,"rayleigh",("half512",)) for n in (3200,15000,30000)]
    if panel == "occupied_load":
        return 5450000,16,[(3200,k,8,MARKERS[k],"rayleigh",("half512",)) for k in (100,250,300)]
    if panel == "occupied_floor":
        return 5450000,16,[(3200,250,8,-4.,"rayleigh",("scaled512",))]
    if panel == "fifty":
        return 5453000,12,[(3200,200,50,-12.4,"rayleigh",("paper","half","equal","scatter"))]
    if panel == "fifty_controls":
        return 5453000,12,[(3200,200,50,-12.4,"rayleigh",("floor","narrow","scatter_half"))]
    if panel == "bridge":
        return None,32,[(n,250,1,db,"unit",("half","shelf")) for n in (15000,30000) for db in (2.15,2.7)]
    if panel == "bridge_pilot":
        return None,32,[(15000,250,1,2.15,"unit",("paper","256b"))]
    if panel == "bridge_known":
        return None,32,[(15000,250,1,2.15,"unit",("unit_soft","unit_cancel","unit_shelf"))]
    if panel in {f"grid{k}" for k in GRIDS}:
        k = int(panel[4:])
        return 5460000+10*k,16,[(3200,k,8,db,"rayleigh",("paper","half")) for db in GRIDS[k]]
    if panel in {f"equal{k}" for k in GRIDS}:
        k = int(panel[5:])
        base,count,points = plan(f"grid{k}")
        return base,count,[(*point,("equal",)) for *point,_ in points]
    if panel == "installed":
        return 5455000,16,[(3200,k,8,db,"rayleigh",("paper","half")) for k,db in ((200,-4.6),(250,-4.),(300,-3.))]
    if panel == "sensitivity":
        return 5450000,16,[(3200,300,8,-3.,"rayleigh",tuple(VARIANTS))]
    raise ValueError(panel)


def options(arm,n,m):
    q = round(1024*n/30000)
    r = 18
    profile = "half"
    params = dict(passes=20)
    if arm in ("tag16","tag17"):
        r = int(arm[-2:])
    elif arm in ("q0","q32"):
        q = int(arm[1:])
    elif arm in ("equal","shelf"):
        profile = arm
    elif arm in ("cap17","cap18"):
        params.update(common_budget=True)
        r = int(arm[-2:])
    elif arm=="matched":
        params.update(limit=4096)
    elif arm=="scaled512":
        params.update(floor=(.46+.034*(m-1))/2)
    elif arm in ("unit_soft","unit_cancel","unit_shelf"):
        if m!=1:
            raise ValueError("A known unit channel is a single-antenna diagnostic")
        # Supply the same gain on every possible prefix, including inactive ones. Keep the original discovery gate.
        profile = "shelf" if arm=="unit_shelf" else "half"
        params.update(oracle=dict.fromkeys(range(f.P),np.array([1.,0.])),nominal=arm!="unit_soft")
    elif arm in ("floor","narrow","scatter","scatter_half"):
        params.update(scatter=arm.startswith("scatter"),limit=4096 if arm=="floor" else 1024,floor=1.78)
        profile = "half" if arm=="scatter_half" else "equal"
    elif arm not in ("half","half512","crc"):
        raise ValueError(arm)
    return q,profile,r,params


def evaluate(seed,public,points):
    grouped = defaultdict(list)
    reference = defaultdict(list)
    for n,k,m,db,law,arms in points:
        for arm in arms:
            if arm in FORMATS or arm in VARIANTS:
                reference[m,n,arm].append((k,db,law))
                continue
            q,profile,r,params = options(arm,n,m)
            grouped[n,q,512 if arm in ("half512","scaled512") else f.L].append((k,m,db,law,arm,profile,r,params))
    rows = []
    rng = np.random.default_rng([54400,seed])
    for (n,q,length),work in grouped.items():
        start = perf_counter()
        b = f.geometry(public,quiet=q,n=n,spread="rotate",tagged=True,r=18,length=length)
        setup = perf_counter()-start
        for i in rng.permutation(len(work)):
            k,m,db,law,arm,profile,r,params = work[i]
            bank = replace(b,energy=f.energies(profile),r=r)
            if arm=="crc":
                bank = replace(bank,checks=None,r=f.BITS)
            row = study.measure(f,bank,setup,seed,public,k,m,db,law,arm,receiver=params)
            row["bits"] = bank.sites.shape[1]
            rows.append(row)
        del b,bank
    if reference:
        antenna = None
        for (m,n,arm),work in sorted(reference.items()):
            (bits,qpsk),fraction,params = reference_params(arm,m)
            # The one-antenna bridge transports the complete M8 pilot design into the old real dimensions.
            design_m = 8 if m==1 else m
            if antenna!=m:
                antenna = m
                start = perf_counter()
                pilots = paper.dictionary(public,800,1200) if design_m==8 else paper.dictionary(public,600,1000)
                pilot_time = perf_counter()-start
            start = perf_counter()
            book = paper.geometry(public,m=design_m,n=n,length=bits,qpsk=qpsk,fraction=fraction,pilots=pilots)
            setup = pilot_time+perf_counter()-start
            for k,db,law in work:
                row = paper.measure(book,seed,public,k,m,db,law=law,**params)
                rows.append(dict(row,arm=arm,setup=setup))
    return rows


def check(rows,seed,public,points):
    expected = Counter((n,k,m,db,law,a) for n,k,m,db,law,arms in points for a in arms)
    if Counter((r["n"],r["k"],r["m"],r["db"],r["law"],r["arm"]) for r in rows)!=expected:
        raise ValueError("Wrong or missing panel members")
    for r in rows:
        k = r["k"]
        labels = f.words(seed,k)
        truth,got = Counter(labels),Counter(r["action"])
        scores = (got.total(),(truth-got).total(),(got-truth).total(),sum(w not in got for w in labels))
        if scores != (r["length"],r["miss"],r["false"],r["membership"]) or (seed,public)!=(r["seed"],r["bank"]):
            raise ValueError("Mismatched output or scores")
        if not (0<r["seconds"]<np.inf and 0<r["setup"]<np.inf and all(type(w) is int and 0<=w<1<<100 for w in got)):
            raise ValueError("Invalid result")
        if not r["rounds"] or sum(c for c,_ in r["rounds"])!=r["calls"] or any(a>c or a<0 for c,a in r["rounds"]):
            raise ValueError("Inconsistent search effort")
        added = 0 if r.get("veto") else sum(a for _,a in r["rounds"])
        if added!=r["length"] or not 0<=r["first_ok"]<=min(r["rounds"][0][1],r["length"]):
            raise ValueError("Invalid cancellation trace")
        if r["arm"] in FORMATS or r["arm"] in VARIANTS:
            fmt,share,params = reference_params(r["arm"],r["m"])
            detected = set(r["detected"])
            if (r["bits"],r["qpsk"])!=fmt or r["fraction"]!=share:
                raise ValueError("Wrong reference configuration")
            if not r["qpsk"]:
                expected_gain = 4*np.sqrt((1-share)/r["bits"])/(.01*10**(-r["db"]/10))
                if not np.isclose(r.get("soft_gain",np.nan),expected_gain,rtol=1.e-13):
                    raise ValueError("Unverified real-axis likelihood scaling")
            if (r["refit"],r["scale"],r["width"],r["sent"])!=(params.get("refit",True),params.get("scale","single"),128,k):
                raise ValueError("Unexpected paper receiver or energy")
            if len(detected)!=4*int(np.ceil((k+np.ceil(k/10))/4)) or len(detected)!=len(r["detected"]):
                raise ValueError("Wrong gOMP candidate count")
            remaining = len(detected)
            for tried,accepted in r["rounds"]:
                if tried!=remaining:
                    raise ValueError("Incorrect SIC candidate count")
                remaining -= accepted
            if len(r["rounds"])>50 or any(not a for _,a in r["rounds"][:-1]) or not all(0<=p<f.P for p in detected):
                raise ValueError("Invalid gOMP or SIC trace")
            if not {w>>85 for w in got}<=detected or len({w>>85 for w in got})!=r["length"]:
                raise ValueError("Invalid decoded prefix")
            if sum((w>>85) not in detected for w in labels)!=r["lost_pilots"]:
                raise ValueError("Wrong pilot loss count")
            continue
        if not (0<r["noise_ratio"]<np.inf and r["length"]<=f.MAX_K and len(r["rounds"])<=20
                and 0<=r["tested"]<=32*r["calls"] and 0<=r["estimate"]<=f.MAX_K and np.isfinite(r["raw"])):
            raise ValueError("Invalid blind receiver result")
        if r["arm"].startswith("unit_") and r["law"]!="unit":
            raise ValueError("Unit link diagnostic used with fading")
        if r.get("bits",256)!=(512 if r["arm"] in ("half512","scaled512") else 256):
            raise ValueError("Wrong occupied data length")
        _,profile,bits,params = options(r["arm"],r["n"],r["m"])
        allowance = 640 if params.get("common_budget") else 640*2**(bits-16)
        if r["arm"]!="crc" and (len({w>>85 for w in got})!=r["length"] or not 0<=r["spent"]<=allowance):
            raise ValueError("Repeated tag prefix or check budget overrun")
        energy = f.energies(profile)[[w>>85 for w in labels]].sum()
        if abs(energy-r["sent"])>1.e-9:
            raise ValueError("Energy mismatch")
    return rows


def trial(args):
    path,seed,public,points = args
    if path.exists():
        check(json.loads(path.read_text()),seed,public,points)
        return seed,0.
    rows = check(evaluate(seed,public,points),seed,public,points)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows,allow_nan=False))
    tmp.replace(path)
    return seed,round(sum(r["seconds"] for r in rows),2)


def tasks(panel):
    dest = OUT/panel
    base,count,points = plan(panel)
    if panel in ("bridge","bridge_pilot","bridge_known"):
        seeds = sorted(int(path.stem) for path in ORIGINAL.glob("*.jsonl"))
        if len(seeds)!=count:
            raise ValueError("Expected the 32 completed Job 051 K250 draws")
    else:
        seeds = range(base+1,base+count+1)
    return [(dest/f"{s}.json",s,base if panel=="installed" else s,points) for s in seeds]


def load(panel,partial=False):
    rows = []
    for path,seed,public,points in tasks(panel):
        if not partial or path.exists():
            rows.extend(check(json.loads(path.read_text()),seed,public,points))
    return rows


def show(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["n"],r["k"],r["m"],round(r["db"],3),r["law"],r["arm"]].append(r)
    print("n K M dB law arm frames | miss% false% combined% severe# exhausted# initial noiseMAE% countMAE seconds")
    for key,g in sorted(groups.items()):
        a = [summary.node(r) for r in g]
        def mean(name):
            return np.mean([v[name] for v in a]) if a[0][name] is not None else np.nan
        print(*key,len(g),"|",*np.round([100*mean(x) for x in ("miss","false","combined")],3),
              sum(x["severe"] for x in a),sum(bool(x["exhausted"]) for x in a),
              *np.round([np.mean([r["first_ok"] for r in g]),100*mean("noise_mae"),mean("raw_mae"),mean("seconds")],2))


def build_worker():
    import pbs
    with TemporaryDirectory(prefix="ura54-") as tmp:
        pbs.build(tmp)


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("panels",nargs="+")
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--show",action="store_true")
    parser.add_argument("--summarize",action="store_true",help="Require complete panels, score and save paired statistics")
    args = parser.parse_args()
    for panel in args.panels:
        if not args.show and not args.summarize:
            (OUT/panel).mkdir(parents=True,exist_ok=True)
            with ProcessPoolExecutor(args.workers,initializer=build_worker) as pool:
                for s,t in pool.map(trial,tasks(panel)):
                    print(panel,s,t,flush=True)
        rows = load(panel,args.show and not args.summarize)
        if args.summarize:
            summary.summarize(rows,OUT/panel,verbose=False)
        show(rows)
