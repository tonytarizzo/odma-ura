"""Local screening runs. Redirect stdout to a JSONL file outside the submission directory."""
from argparse import ArgumentParser
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import grid58 as g


def real(mode,tmp):
    if mode in ("spread","curve","author"):
        import gm58 as model
        model.setup(tmp)
        if mode=="spread":
            for i in range(8):
                for k,db in ((50,.5),(100,.65)):
                    seed = 88000000+100*k+i
                    grid = dict.fromkeys(("plain","short","wide","shaped"),(db,))
                    p = g.Panel(f"g{k}",(100,30000,1),k,8,seed-i,seed-i,grid,"compact")
                    for r in model.campaign(p,seed,tmp):
                        yield seed,k,i,r
        else:
            for i in range(16):
                for k,db in ((50,.25),(100,.40)):
                    seed = 81000000+100*k+i
                    grid = dict(log13=(-.1,.05,.15,.25,.40,.55,.75),abs13=(db,),log12=(db,))
                    if mode=="author":
                        grid = dict(author=grid["log13"])
                    p = g.Panel(f"g{k}",(100,30000,1),k,16,seed-i,seed-i,grid,"compact")
                    for r in model.campaign(p,seed,tmp):
                        yield seed,k,i,r
        return
    import reweight58 as rw
    rw.old.install(tmp)
    points = {"equal":((50,.60),(100,.75),(50,.25),(100,.4),(150,.98),(200,1.77)),
              "knee":((150,.65),(200,1.25),(225,2.3),(250,3.05)),
              "half":((100,.75),(150,.98),(200,1.45),(250,2.30))}
    for i in range(8 if mode=="equal" else 4):
        for k,db in points[mode]:
            seed = 81000000+100*k+i
            for r in rw.evaluate(seed,k,[db],.5 if mode=="half" else 0.):
                yield seed,k,i,r


def array(tmp,mode):
    import arrays58 as a
    a.t.job.pbs.build(tmp)
    panels = {p.name:p for p in g.arrays()}
    if mode=="transfer":
        for name,db in (("m4k100",-1.),("m4k200",-1.),("b128k100",-5.3),("b128k200",-5.)):
            p = panels[name]
            arms = ["guard","refit"]+(["cap200"] if name.startswith("m4") else [])
            for i in range(p.frames):
                selected = arms+(["fixed"] if i==0 else [])
                q = replace(p,grid=dict.fromkeys(selected,(db,)))
                for r in a.evaluate(q,i):
                    yield p.seeds(i)[0],p.k,i,dict(r,name=name)
        return
    for i in range(0,12,2):
        for name,db in (("m4k320",3.),("b128k320",-2.7)):
            p = replace(panels[name],grid=dict.fromkeys(("fixed","refit","guard"),(db,)))
            for r in a.evaluate(p,i):
                yield p.seeds(i)[0],p.k,i,dict(r,name=name)


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices="spread curve author equal knee half array transfer".split())
    mode = cli.parse_args().mode
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        rows = array(tmp,mode) if mode in ("array","transfer") else real(mode,tmp)
        for seed,k,i,r in rows:
            print(json.dumps(dict(seed=seed,k=k,i=i,**r),allow_nan=False,default=lambda v:v.item()),flush=True)
