"""Independent reconstruction of Özates, Kazemi & Duman, GLOBECOM 2024, Algorithm 1 (arXiv:2406.06284).

Transposed conjugate pilot dictionary is dense. With independently placed pilots it is not a single partial FFT.
Build the private length-1024 kernel with pbs.build before decoding. Never call Job 046's 512-leaf kernel at 1024.
"""
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix

import fading as f
from baselines.polar import PolarCode


# TS 38.212 Table 5.3.1.2-1, 101 most reliable channels for the 85+16 reference code.
INFO = np.sort(np.fromstring("""
952 495 703 935 978 883 762 503 925 878 735 993 885 939 994 980 926 764 941 967
886 831 947 507 889 984 751 942 996 971 890 509 949 973 1000 892 950 863 759 1008
510 979 953 763 974 954 879 981 982 927 995 765 956 887 985 997 986 943 891 998 766
511 988 1001 951 1002 893 975 894 1009 955 1004 1010 957 983 958 987 1012 999 1016
767 989 1003 990 1005 959 1011 1013 895 1006 1014 1017 1018 991 1020 1007 1015 1019 1021 1022 1023
""",sep=" ",dtype=int))


@lru_cache
def code(length):
    if length not in (256,512,1024):
        raise ValueError("Use 256, 512 or 1024 coded bits")
    c = PolarCode(85,min(512,length),16,128)
    if length==1024:
        c.n = length
        c.information = INFO
        c.frozen = np.ones(length,bool)
        c.frozen[INFO] = False
    return c


def decode(llr,width):
    n = len(llr)
    c = code(n)
    if not 1<=width<=128 or llr.shape!=(n,) or not np.isfinite(llr).all():
        raise ValueError("Invalid reference decoder input")
    if not hasattr(f.fast_scl,"wide"):
        raise RuntimeError("Build the private 1024-leaf kernel with pbs.build first")
    u,metric = np.empty((width,n),np.uint8),np.empty(width)
    size = f.fast_scl.wide(np.ascontiguousarray(llr,float),c.frozen.view(np.uint8),n,width,1,u,metric)
    info = u[:size,c.information]
    passed = np.flatnonzero(np.bitwise_xor.reduce(info*f.fast_scl._syndromes(85,16),axis=1)==0)
    if not len(passed):
        return None
    row = passed[metric[passed].argmin()]
    return int.from_bytes(np.packbits(info[row,:85]),"big")>>3


@dataclass(frozen=True)
class Book:
    pilots: np.ndarray
    data: np.ndarray
    n: int
    length: int
    qpsk: bool
    fraction: float

    @property
    def span(self):
        return self.pilots.shape[1]


def dictionary(seed,active,span):
    if not 1<=active<=span<=f.P:
        raise ValueError("Invalid pilot support")
    rng = np.random.default_rng([54471,seed])
    rows = rng.choice(f.P,active,replace=False)
    phases = np.exp(2j*np.pi*np.arange(f.P)/f.P)/np.sqrt(active)
    result = np.zeros((f.P,span),complex)
    # Sampling and sorting the support is equivalent to a uniform binary pilot-pattern column.
    for start in range(0,f.P,512):
        p = np.arange(start,start+512)[:,None]
        sites = np.sort(np.argpartition(rng.random((len(p),span)),active-1,axis=1)[:,:active],axis=1)
        result[p,sites] = phases[p*rows % f.P]
    return result


def geometry(seed,*,m=8,n=3200,length=1024,qpsk=True,fraction=.30,pilots=None):
    if m not in (8,50) or not 0<fraction<1 or length not in (256,512,1024):
        raise ValueError("Unsupported paper configuration")
    active,span = (800,1200) if m==8 else (600,1000)
    if pilots is None:
        pilots = dictionary(seed,active,span)
    if pilots.shape!=(f.P,span):
        raise ValueError("Pilot dimension mismatch")
    count = length//(1+qpsk)
    rng = np.random.default_rng([54472,seed])
    data = np.array([np.sort(rng.choice(n-span,count,replace=False)) for _ in range(f.P)],np.int32)
    return Book(pilots,data,n,length,qpsk,fraction)


def data_matrix(b,labels):
    p = np.array([w>>85 for w in labels],int)
    raw = np.frombuffer(b"".join((w & ((1<<85)-1)).to_bytes(11,"big") for w in labels),np.uint8)
    suffix = np.unpackbits(raw.reshape(-1,11),axis=1)[:,3:]
    x = 1.-2.*code(b.length).encode(suffix)
    if b.qpsk:
        x = (x[:,::2]+1j*x[:,1::2])/np.sqrt(2.)
    size = b.data.shape[1]
    x *= np.sqrt((1.-b.fraction)/size)
    return csr_matrix((x.ravel(),b.data[p].ravel(),np.arange(len(labels)+1)*size),shape=(len(labels),b.n-b.span))


def pilot_matrix(b,p):
    return np.sqrt(b.fraction)*b.pilots[p].conj().T


def transmit(b,seed,k,db,m=8,law="rayleigh"):
    labels = f.words(seed,k)
    h = f.complex_view(f.channels(seed,k,m,law))
    n0 = .01*10**(-db/10)
    y = np.sqrt(n0/2)*f.complex_view(np.random.default_rng([46102,seed]).standard_normal((2*m,b.n)).T)
    p = np.array([w>>85 for w in labels],int)
    y[:b.span] += pilot_matrix(b,p)@h
    y[b.span:] += data_matrix(b,labels).T@h
    return f.Frame(b,f.iq(y)), labels, n0


def ridge(x,y,n0):
    xh = x.conj().T
    gram = xh@x
    gram.flat[::len(gram)+1] += n0
    return np.linalg.solve(gram,xh@y)


def detect(b,y,k,n0,slack):
    # Eq. (7) can omit the common positive pilot amplitude when ranking.
    batch = int(np.ceil((k+slack)/4))
    seen = np.zeros(f.P,bool)
    p = np.empty(0,int)
    residual = y
    for _ in range(4):
        score = np.linalg.norm(b.pilots@residual,axis=1)
        score[seen] = -np.inf
        selected = np.argpartition(-score,batch-1)[:batch]
        seen[selected] = True
        p = np.r_[p,selected[np.argsort(-score[selected])]]
        a = pilot_matrix(b,p)
        h = ridge(a,y,n0)
        residual = y-a@h
    return p,h


def soft_factor(b,variance,scale):
    # E|Z|² = variance. Each real component has variance/2. QPSK splits its energy over both axes.
    symbol = np.sqrt((1.-b.fraction)/b.data.shape[1])
    if scale=="script":
        if not b.qpsk:
            raise ValueError("Supplied-script scaling is specific to QPSK")
        return 2.*symbol/variance
    return (2*np.sqrt(2.) if b.qpsk else 4.)*symbol/variance


def run(scenario,*,k,n0,slack=None,width=128,refit=True,scale="single",iterations=50):
    """Supplied load and complex noise power. No other latent variables enter Algorithm 1."""
    b = scenario.bank
    y = f.complex_view(scenario.y)
    if not (0<k<=600 and n0>0 and len(y)==b.n and scale in ("single","tin","script")):
        raise ValueError("Invalid reference problem")
    if slack is None:
        slack = int(np.ceil(k/10))
    if not 0<=slack<1000 or not 1<=iterations<=50:
        raise ValueError("Invalid iteration budget")
    p,h = detect(b,y[:b.span],k,n0,slack)
    detected = p.tolist()
    answers,rounds = [],[]
    residual = y.copy()
    for step in range(iterations):
        if not len(p):
            break
        a = pilot_matrix(b,p)
        if step:
            h = ridge(a,residual[:b.span],n0)
        variance = n0
        if scale=="tin":
            variance += max(k-len(answers)-1,0)*(1-b.fraction)/(b.n-b.span)
        factor = soft_factor(b,variance,scale)
        added = []
        for j,prefix in enumerate(p):
            z = (residual[b.span+b.data[prefix]]@h[j].conj())*factor
            llr = z.view(float) if b.qpsk else z.real
            suffix = decode(llr,width)
            if suffix is not None:
                added.append(j)
                answers.append((int(prefix)<<85)|suffix)
        rounds.append((len(p),len(added)))
        if not added:
            break
        x = np.vstack((a[:,added],data_matrix(b,answers[-len(added):]).toarray().T))
        gains = ridge(x,residual,n0) if refit else h[added]
        residual -= x@gains
        p = np.delete(p,added)
    return Counter(answers),dict(rounds=rounds,detected=detected,calls=sum(n for n,_ in rounds))


def measure(b,seed,public,k,m,db,*,law="rayleigh",**params):
    """Membership misses and false fraction are scored on full messages, outside the receiver."""
    from time import perf_counter
    frame,labels,n0 = transmit(b,seed,k,db,m,law)
    t = perf_counter()
    action,meta = run(frame,k=k,n0=n0,**params)
    elapsed = perf_counter()-t
    truth = Counter(labels)
    first = list(action)[:meta["rounds"][0][1]]
    return dict(seed=seed,bank=public,n=b.n,k=k,m=m,db=db,law=law,length=action.total(),action=sorted(action.elements()),
                miss=(truth-action).total(),false=(action-truth).total(),membership=sum(w not in action for w in labels),
                first_ok=sum(w in truth for w in first),sent=float(k),
                lost_pilots=sum((w>>85) not in meta["detected"] for w in labels),fraction=b.fraction,qpsk=b.qpsk,
                bits=b.length,refit=params.get("refit",True),scale=params.get("scale","single"),width=params.get("width",128),
                soft_gain=float(soft_factor(b,n0,params.get("scale","single"))),seconds=elapsed,**meta)


def calibration():
    """Development runs used to freeze the reference, separate from compare.py validation."""
    from dataclasses import replace
    import json
    from tempfile import TemporaryDirectory
    import pbs
    dest = f.OUT/"comparison"/"pilot_search"
    dest.mkdir(parents=True,exist_ok=True)
    design = [(250,-4.,x,"single",True) for x in (.2,.25,.3,.35,.4,.45,.15)]
    design += [(250,-4.,x,scale,refit) for x in (.25,.35) for scale,refit in
               (("tin",True),("script",True),("single",False))]
    other = [(k,db,x,"single",True) for k,db in ((100,-5.3),(200,-4.6),(300,-3.)) for x in (.2,.25,.3,.35,.4)]
    large = [(200,-12.4,x,"single",True) for x in (.2,.25,.3,.35,.4,.45,.5)]
    with TemporaryDirectory() as tmp:
        pbs.build(tmp)
        for start,m,points in ((5447002,8,design),(5447004,8,other),(5447006,50,large)):
            for seed in (start,start+1):
                book = None
                for k,db,share,scale,refit in points:
                    path = dest/f"{seed}_{m}_{k}_{share}_{scale}_{int(refit)}.json"
                    if not path.exists():
                        if book is None:
                            book = geometry(seed,m=m)
                        row = measure(replace(book,fraction=share),seed,seed,k,m,db,scale=scale,refit=refit)
                        path.write_text(json.dumps(row,allow_nan=False))
                    r = json.loads(path.read_text())
                    truth,got = Counter(f.words(seed,k)),Counter(r["action"])
                    if (seed,m,k,db,share,scale,refit)!=(r["seed"],r["m"],r["k"],r["db"],r["fraction"],r["scale"],r["refit"]):
                        raise ValueError("Wrong calibration row")
                    if (r["miss"],r["false"],r["length"])!=((truth-got).total(),(got-truth).total(),got.total()):
                        raise ValueError("Wrong score")
                    print(seed,m,k,db,share,scale,refit,r["lost_pilots"],r["miss"],r["false"],round(r["seconds"],1))
                del book


if __name__=="__main__":
    calibration()
