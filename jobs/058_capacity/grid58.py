"""Targeted confirmations. Every new transmitter is fixed before traffic is drawn."""
from dataclasses import replace
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(HERE.parent/"057_design"))
from grid57 import Panel, gaussian, arrays, scalar, anchor

OUT = ROOT/"results/dec58_capacity"
PRIOR = "161ac02c94c0e7226d17e58de7ca3291ac5407540f0ec03bcf91aea6406d2a9f"


def panels():
    # A fresh head-to-head around the two published light-load operating points.
    for k in (10,50,100):
        first = 88200000+100*k
        x = (-.35,-.10,.10,.25,.40,.60,.90,1.30) if k<100 else (-.20,.05,.25,.40,.55,.75,1.,1.35)
        grid = dict(log13=x,log12=x,abs13=x)
        if k in (50,100):
            grid["author"] = x
        yield Panel(f"g{k}",(100,30000,1),k,32,first,first,grid,"compact")
        shelf = dict(equal053=(.05,.25,.40,.55,.70,.95,1.3))
        if k==100:
            shelf["half053"] = (.45,.65,.85,1.,1.25,1.6)
        yield Panel(f"g{k}",(100,30000,1),k,32,first,first,shelf,"shelf")

    # Reuse the 057 joint and paper controls for the transition into dense traffic.
    for p in gaussian():
        if p.kind!="gaussian":
            continue
        if p.k==0:
            yield replace(p,grid=dict.fromkeys(("log12","log13"),(0.,4.)),kind="compact",archive="")
        if p.k==150:
            yield replace(p,grid=dict(log13=(.5,.8,.98,1.2,1.5,2.,3.)),kind="compact",archive=p.name)
        energy = {150:(.35,.55,.75,.98,1.25,1.6),200:(.95,1.2,1.4,1.6,1.77,2.15),
                  250:(2.1,2.4,2.7,3.05,3.65),320:(3.2,3.6)}
        if p.k in energy:
            grid = dict(equal053=energy[p.k])
            if p.k!=320:
                grid["half053"] = energy[p.k]
            yield replace(p,grid=grid,kind="shelf",archive=p.name)

    for p in arrays():
        if p.name not in {"m4k100","m4k200","m4k320","b128k100","b128k200","b128k320"}:
            continue
        four = p.key[2]==4
        if p.k<320:
            grid = dict(guard=(-1.5,-.8,-.2,.4,1.,1.8,2.8,3.8) if four else (-6.,-5.5,-5.1,-4.7,-4.2,-3.8,-3.2,-2.6))
            if four:
                grid["cap200"] = (-2.5,-2.,-1.5,-1.,-.5,0.,.5,1.,1.7,2.5)
            grid["refit"] = (-2.5,-2.,-1.5,-1.,-.5,0.,.75,1.5,2.) if four else (-6.5,-5.8,-5.4,-5.,-4.5,-4.,-3.5,-3.)
        else:
            grid = dict(guard=(1.5,2.,2.5,3.,3.5,4.,5.5,7.) if four else (-3.7,-3.2,-2.9,-2.7,-2.4,-2.,-1.5,-.8))
            grid["fixed"] = grid["refit"] = (3.,8.) if four else (-2.7,-1.,1.,4.)
        yield replace(p,grid=grid,archive=p.name)

    # New banks for the volatile 128-bit 2% comparison.
    yield Panel("confirm128",(128,3200,8),320,32,88300000,88301000,
                dict.fromkeys(("finite","new"),(-2.95,-2.70,-2.45,-2.20,-1.95,-1.65)),repeats=2)
    for p in anchor():
        if p.k<10:
            continue
        grid = dict(flat=(-6.5,-5.9,-5.4,-5.,-4.65,-4.4,-4.15,-3.9,-3.45) if p.k<250 else (-5.8,-5.3,-4.95,-4.65,-4.4,-4.15,-3.9,-3.45))
        if p.k in (100,200,320):
            grid["narrow"] = grid["flat"]
        yield replace(p,grid=grid,archive=p.name)
    yield Panel("confirm8",(100,3200,8),320,24,88302000,88303000,
                dict.fromkeys(("flat","strict","flat19"),(-4.55,-4.32,-4.15,-4.,-3.85,-3.6)),repeats=2)

    for p in scalar():
        grid = (9.5,18.) if p.k<10 else (8.,9.,10.,11.,14.,16.,17.,18.,20.,23.)
        yield replace(p,grid=dict(early=grid),archive=p.name)
    yield Panel("s10check",(100,30000,1),10,64,88400000,88401000,
                dict.fromkeys(("original","early"),(9.,10.,11.,15.,17.,18.,20.,23.)),repeats=2)
    yield from feedback()


def cost(p):
    if p.kind=="shelf":
        factor = 4 if p.k<=100 else 12 if p.k<=150 else 35 if p.k==200 else 65 if p.k==250 else 110
    elif p.kind=="compact":
        factor = 2
    elif p.kind=="coupled":
        factor = 2 if p.k<=50 else 4 if p.k==100 else 10 if p.k==150 else 18
        # Both recorded lists share a first pass. Allow an extra full decode at half the dense grid.
        return factor*len(p.grid["coupled"])*(1.5 if p.k>=150 else 1.)
    elif p.kind=="adaptive":
        factor = 36*max(.38,p.k/320)
    elif p.key[2]==1:
        factor = 6 if p.k>=100 else 3
    else:
        factor = (30 if p.key[0]==128 else 21)*max(.38,p.k/320)
    return factor*sum(map(len,p.grid.values()))


def jobs():
    for p in panels():
        size = 4 if cost(p)<160 else 2 if cost(p)<550 else 1
        for i in range(0,p.frames,size):
            yield p,list(range(i,min(i+size,p.frames)))


def feedback():
    """Additional receivers on the exact observations of earlier panels, without rerunning the controls."""
    for p in gaussian():
        if p.kind!="gaussian" or p.k not in (0,150,200):
            continue
        xs = {0:(0.,4.),150:(.30,.45,.55,.65,.75,.85,.98,1.25),200:(1.2,1.4,1.6,1.77,1.95,2.15,2.4)}[p.k]
        grid = dict.fromkeys(("coupled","resumed"),xs) if p.k else dict(coupled=xs)
        yield replace(p,grid=grid,kind="coupled",archive=p.name if p.k else "")
    for k,xs in [(10,(-.35,-.1,.1,.4,.9)),(50,(-.1,.05,.1,.15,.25,.4,.6)),(100,(.05,.15,.25,.3,.4,.55,.75))]:
        first = 88200000+100*k
        grid = dict.fromkeys(("coupled","resumed"),xs) if k>=50 else dict(coupled=xs)
        yield Panel(f"g{k}",(100,30000,1),k,32,first,first,grid,"coupled")

    for p in arrays():
        if p.key!=(100,3200,4) or p.k not in (100,200,320):
            continue
        xs = {100:(-.8,-.2,.3,.7,1.6,2.4,3.1),200:(-.5,.0,.4,.7,1.2,2.,2.8,3.6),
              320:(1.3,1.6,1.8,2.,2.3,2.7,3.,3.6,4.)}[p.k]
        yield replace(p,kind="adaptive",grid=dict(adapt_split=xs),archive=p.name)
    for p in anchor():
        if p.k not in (100,200,320):
            continue
        grid = dict(adapt_flat=(-6.6,-6.2,-5.9,-5.6,-5.2,-4.9,-4.5,-4.,-3.6))
        if p.k==320:
            grid = dict(adapt_flat=(-5.1,-4.95,-4.75,-4.65,-4.55,-4.4,-4.15,-3.9,-3.6),
                        adapt_wide=(-5.15,-5.,-4.9,-4.75,-4.6,-4.2,-3.85,-3.6,-3.35))
        yield replace(p,kind="adaptive",grid=grid,archive=p.name)
