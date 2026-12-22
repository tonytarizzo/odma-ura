"""All frame and bank identities are fixed here. Grids change with load, transmitter settings never do."""
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/"results/dec57_design/cluster"
LOADS = (10,50,100,150,200,250,300,320)
PAPER = {50:(12,512,(1.,),.25),100:(13,512,(1.,),.40),150:(13,512,(.87,1.13),.98),
         200:(14,512,(.73,1.27),1.77),250:(14,256,(.64,.92,1.44),2.70),300:(14,256,(.50,.92,1.58),3.65)}


@dataclass(frozen=True)
class Panel:
    name: str
    key: tuple
    k: int
    frames: int
    first: int
    public: int
    grid: dict
    kind: str = "array"
    repeats: int = 1
    archive: str = ""

    @property
    def real(self):
        return self.kind=="real"

    def seeds(self,i):
        return self.first+i,self.public+i//self.repeats


def around(center,*offsets):
    return tuple(round(center+d,3) for d in offsets)


def gaussian():
    # The decoder pass also returns its intermediate decisions. These never require a second full decode.
    for k,ours,dec in [(10,1.,.85),(25,1.,.95),(50,1.,1.),(100,1.15,1.3),(150,1.4,1.55),(200,1.65,2.05),
                       (225,1.85,2.35),(250,2.1,2.65),(275,2.45,3.10),(300,2.92,3.6),(320,3.4,4.1)]:
        key = (100,30000,1)
        seed = 81000000+100*k
        count = 32 if k<50 else 24 if k in (250,300,320) else 16
        main = around(ours,-.8,-.4,-.2,0,.2,.45,.95)
        grid = dict(joint=main,dec38=around(dec,-.7,-.35,-.1,.15,.45,1.))
        if k==250:
            grid.update(peel=(1.9,2.1,2.3,2.55,3.,4.),tin=(2.1,2.5,3.,3.5,4.,5.,7.),sc=(2.1,3.,4.,5.,6.,7.,9.,12.))
        yield Panel(f"g{k}",key,k,count,seed,seed,grid,"gaussian")
        if k in PAPER:
            center = PAPER[k][-1]
            yield Panel(f"g{k}",key,k,count,seed,seed,dict(author=around(center,-.35,0,.2,.4,.6,.9,1.5)),"author")
        # Real-channel transfers are diagnostic. Their original publications used fading.
        if k in LOADS:
            yield Panel(f"g{k}",key,k,count,seed,seed,dict(yan=around(ours,-.5,0,.6,1.5,3.,6.,10.),
                        li=(0.,3.,6.,12.)),"real")
    yield Panel("g0",(100,30000,1),0,32,81000000,81000000,dict(joint=(0.,4.)),"gaussian")


def scalar():
    for k in LOADS:
        seed = 82000000+100*k
        grid = dict(pair=(6.,8.5,9.5,10.5,12.,14.,16.,17.,18.,20.,23.),
                    yan=(6.,8.5,9.5,10.5,12.,14.,16.,17.,18.,20.,23.))
        grid.update(pilot=(6.,9.,12.,16.,19.,23.),li=(6.,12.,18.,23.))
        yield Panel(f"s{k}",(100,30000,1),k,24 if k in (10,300,320) else 16,seed,seed+50,grid,repeats=2)
    for k in (0,1):
        grid.update(pilot=(6.,9.,12.,16.,19.,23.),li=(6.,12.,18.,23.))
        yield Panel(f"s{k}",(100,30000,1),k,64,82000000+100*k,82050000,dict(pair=(9.5,18.)),repeats=4)


def anchor():
    # Reuse the exact 054/055 frames and 056 original-power replays. Supplement their upper grid for 2%.
    centers = ((-6.1,-3.7),(-5.6,-4.1),(-5.65,-4.1),(-5.45,-4.),(-5.35,-4.),(-5.15,-3.65),(-4.92,-3.7),(-4.74,-3.55))
    for i,(k,n,(x,y)) in enumerate(zip(LOADS,(12,12,16,16,16,20,24,32),centers),1):
        extra = {10:(-4.,-3.5,-2.5),50:(-4.5,-4.1,-3.5),100:(-4.45,-4.05,-3.5),150:(-4.35,-3.95,-3.45),
                 200:(-4.3,-3.95,-3.45),250:(-3.8,-3.5,-3.),300:(-3.8,-3.5),320:(-3.8,-3.55,-3.25,-2.8)}
        both = around(x,-.8,-.45,-.2,0,.25,.55)+around(y,-.55,-.3,.05,.55)
        grid = dict(new=extra[k],strict=sorted(set(both)),finite=sorted(set(both)))
        yield Panel(f"m8k{k}",(100,3200,8),k,n,5970001+i*100,5980001,grid,archive=f"load{k}")
    for k in (0,1):
        yield Panel(f"m8k{k}",(100,3200,8),k,32,83000000+100*k,83050000,
                    dict.fromkeys(("new","strict","finite"),(-6.,-3.)),repeats=4)


def arrays():
    # Companion slices. Keep the 055 deployment, loads, messages and noise on previously measured comparisons.
    import study57 as t
    previous = {p.name:p for p in t.prior.panels()}
    for m in (4,12,16,50):
        for i,k in enumerate(LOADS):
            name = f"m{m}k{k}"
            p = previous.get(name)
            seed = 84000000+10000*m+100*k
            if m==4:
                x = (.0,.1,.3,.5,.7,.95,1.6,2.)[i]
                grid = dict(split=around(x,-1.,-.4,0,.5,1.,1.6,2.2,3.,4.),
                            finite=around(x,-1.,-.4,0,.5,1.,1.6,2.2,3.,4.))
                pilot = (-3.,-2.,-1.,0.,1.,2.,4.,7.,11.) if k<=150 else (0.,3.,6.,9.,12.,16.)
                li = (-4.,-1.,2.,6.,12.)
            elif m in (12,16):
                x = (-8.2 if m==12 else -9.5)+(.0,.1,.2,.3,.45,.55,.7,.8)[i]
                grid = dict(new=around(x,-.6,-.25,0,.3,.65,1.,1.45,2.))
                pilot = around(x,-.5,0,.5,1.,1.5,2.,3.,5.)
                li = (-10.,-8.,-7.,-6.,-4.,-1.,4.) if k<=150 else (-8.,-5.,-2.,2.,7.,12.)
            else:
                x = -13.45+.0015*k
                grid = dict(shared=around(x,-.7,-.35,-.1,.15,.4,.7,1.05,1.5))
                pilot = around(x,-.45,-.1,.25,.6,.95,1.35,2.)
                li = (-13.5,-12.8,-12.,-11.,-10.,-8.) if k<=150 else (
                    (-10.,-9.,-8.,-7.,-6.,-3.,2.) if k==250 else (-9.,-4.,1.,8.))
            if not p:
                grid.update(pilot=pilot,li=li)
            elif name=="m50k200":
                grid.update(li=(-11.25,-10.6,-10.3,-9.8))
            if m==4 and k in (100,200,320):
                grid["original"] = grid["split"]
                if k<=200:
                    grid["limited"] = grid["limited_old"] = (-2.8,-2.,-1.5,-1.,-.5,0.,.5,1.2,2.)
            if m==50 and k==300:
                grid["ridge"] = grid["shared"]
            if p:
                yield Panel(name,p.key,k,p.frames,p.first,p.public,grid,archive=name)
            else:
                yield Panel(name,(100,3200,m),k,24 if (m,k)==(4,320) else 12 if k==320 else 8,seed,seed+50,grid,repeats=2)

    for tag in ("n4000","n6400","b64","b128"):
        for k in (100,200,320):
            name = f"{tag}k{k}"
            p = previous.get(tag+("k100" if k==100 else ""))
            x = {100:-5.75,200:-5.5,320:-4.9}[k]
            if tag=="b128":
                x = {100:-4.9,200:-4.5,320:-3.6}[k]
            grid = dict(new=around(x,-.9,-.45,0,.5,1.,1.6,2.3,3.2))
            if tag=="b128":
                if k==320:
                    grid["new"] = (-4.5,-4.05,-3.8,-3.55,-3.25,-3.,-2.7,-2.4,-1.9,-1.)
                grid["finite"] = grid["new"]
                if k==320:
                    grid["even"] = grid["new"]
                if k<=200:
                    grid["limited"] = around(x,-2.,-1.25,-.8,-.4,0,.6,1.2,2.)
            if k==320:
                seed = 85000000+1000*int(tag[1:])
                grid.update(pilot=(-6.5,-5.5,-5.,-4.,-3.,-1.,1.,4.,9.,14.),li=(-6.,-5.,-1.,3.,8.,12.))
                yield Panel(name,p.key,k,24 if tag=="b128" else 12,seed,seed+50,grid,repeats=2)
            else:
                yield Panel(name,p.key,k,p.frames,p.first,p.public,grid,archive=p.name)


def ablations():
    # Independent observations. Each ladder uses a common waveform until the explicitly named transmitter change.
    grid = (-4.9,-4.75,-4.6,-4.4,-4.1,-3.85,-3.6,-3.3)
    arms = ("new","no_fit","no_retry","no_review","plain","one_fit","flat","narrow","strict","strict_wide","finite")
    yield Panel("steps8",(100,3200,8),320,24,86000000,86000500,dict.fromkeys(arms,grid) | dict(sc=grid+(-2.8,-2.,-1.,0.,1.5,3.)),repeats=3)
    grid = (-13.2,-12.95,-12.7,-12.4,-12.1,-11.8)
    yield Panel("steps50",(100,3200,50),300,12,86001000,86001500,
                dict.fromkeys(("plain","screen","no_retry","new","ridge","shared"),grid) | dict(sc=grid+(-11.,-10.)),repeats=2)
