"""Paired full receiver trials. Baseline and updates use the same public seed, messages, channels and IQ noise."""
from collections import Counter
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from time import perf_counter
import json
from functools import lru_cache

import numpy as np

import array54 as a
import bench54 as b
import service54 as d
from probe54 import OUT
from summary import crossing,report


def settings(name):
    if name=="sites":
        return 5923000,24,[("anchor",320,x) for x in (-4.6,-4.35)],["adaptive","finish"]
    if name=="range":
        return 5922000,3,[("large",300,x) for x in (-12.7,-12.1,-11.5)]+[("large",200,-12.4)],["finish"]
    if name=="width":
        seed,n,grid,_ = settings("retry")
        return seed,n,grid,["width"]
    if name=="powers":
        return 5920000,10,[("anchor",100,-5.7),("anchor",250,-5.1),("anchor",320,-4.55)],["finish","compact","middle"]
    if name=="robust":
        return 5921000,8,[("four",100,-.5),("four",320,3.),("dense",310,-4.)],["finish","revised"]
    if name=="confirm":
        grid = [("anchor",320,[-4.85,-4.6,-4.35,-4.1]),("sixteen",320,[-9.1,-8.85,-8.65,-8.4]),
                ("anchor",250,[-5.35,-5.1,-4.85,-4.6])]
        return 5910000,12,[(s,k,x) for s,k,levels in grid for x in levels],["adaptive","finish"]
    if name=='retry':
        return 5902000,8,[('sixteen',320,-8.65),('anchor',320,-4.6),('anchor',250,-5.),('four',320,3.)],['adaptive','finish','polar']
    if name=='directions':
        return 5901000,6,[('sixteen',320,-8.5),('anchor',320,-4.6),('four',320,2.),('anchor',100,-5.4)],['adaptive','bp','tilt']
    if name=='pilot':
        return 5801000,6,[('anchor',320,-4.3),('four',320,3.),('anchor',100,-5.5),('sixteen',320,-8.5)],['base','half','fixed']
    if name=='energy':
        return 5802000,16,[('anchor',320,x) for x in (-4.8,-4.5,-4.25,-4.,-3.7)],['base','fixed']
    if name=='transfer':
        return 5803000,10,[('anchor',100,-5.4),('anchor',250,-4.9),('four',320,3.),('sixteen',320,-8.5),
                            ('dense',310,-3.5)],['base','fixed']
    if name=='quiet':
        return 5804000,8,[('anchor',320,-4.4),('anchor',250,-4.9),('anchor',320,-5.)],['fixed','q32','q0','light']
    if name=='dual':
        return 5805000,8,[('anchor',320,-4.5),('four',320,2.)],['fixed','dual']
    if name=='sparse':
        return 5806000,16,[('anchor',k,-4.) for k in (0,1,10)],['base','fixed']
    if name=='guard':
        return 5807000,8,[('anchor',8,3.),('anchor',10,8.),('anchor',320,-4.5),('four',320,3.)],['base','fixed','guarded']
    if name=='power':
        return 5808000,8,[('anchor',100,-5.4),('anchor',250,-4.9),('anchor',320,-4.3)],['equal','narrow','guarded']
    if name=='installed':
        return 5809000,24,[('anchor',320,-4.25)],['base','guarded']
    if name=='headroom':
        return 5840000,6,[('anchor',k,db) for k,db in [(1,8.),(8,2.),(32,1.),(100,3.),(320,-3.)]],['base','guarded']
    if name=='cold':
        return 5841000,16,[('anchor',k,db) for k,db in [(0,8.),(1,8.),(8,3.),(10,8.),(16,4.),(32,2.)]],['base','adaptive']
    if name=='spread':
        return 5842000,12,[('anchor',320,-4.5),('anchor',100,-5.4),('anchor',250,-4.9)],['narrow','adaptive']
    if name in ('narrow_bank','narrow_curve'):
        base,n,points,_ = settings("installed" if name=='narrow_bank' else "energy")
        return base,n,points,['narrow']
    if name=='replay':
        base,n,points,_ = settings("energy")
        return base,n,points,['guarded']
    raise KeyError(name)


@lru_cache
def design(service,arm):
    p = b.g.receiver(b.locked(service))
    if arm=='revised':
        if service=='four':
            return replace(p,length=512,spread=1.5,cutoff=b.g.gate(4,512))
        if service=='dense':
            return replace(p,spread=.75)
        raise ValueError("No offline variant")
    if arm in ("compact","middle"):
        return replace(p,spread=.5 if arm=="compact" else .625)
    if arm in ('equal','narrow'):
        return replace(p,spread=0. if arm=='equal' else .5)
    return replace(p,quiet=int(arm[1:])) if arm.startswith('q') else p


def installation(panel,seed):
    if panel=='sites':
        return 5924000+(seed-5923001)//6
    return 5830000+(seed-5809001)//8 if panel in ('installed','narrow_bank') else seed


def trial(task):
    name,point,i = task
    base,_,_,arms = settings(name)
    service,k,db = point
    seed = base+i
    public = installation(name,seed)
    path = OUT/name/f'{service}_{k}_{db}_{seed}.json'
    bank = None
    rows = []
    for arm in np.random.default_rng(seed).permutation(arms):
        plan = design(service,arm)
        if bank is None or bank.quiet!=plan.quiet or bank.sites.shape!=(1<<plan.j,plan.length):
            start = perf_counter()
            bank = d.geometry(plan,public)
            setup = perf_counter()-start
        mode = None if arm=='base' else arm if arm in ('half','guarded','dual','adaptive') else 'fixed'
        if name=='power':
            mode = 'guarded'
        if name=='directions':
            mode = arm
        if name in ('spread','narrow_bank','narrow_curve'):
            mode = 'adaptive'
        light = plan.quiet if arm=='light' else 0
        book = replace(bank,energy=d.energy(plan))
        elapsed = setup
        if light:
            start = perf_counter()
            plan,book = replace(plan,quiet=0),a.light_bank(book,public)
            elapsed += perf_counter()-start
        obs,truth,v = d.transmit(plan,book,seed,k,db)
        start = perf_counter()
        retry = arm in ('finish','polar','compact','middle','revised','width')
        if retry:
            mode = 'bp' if arm=='polar' else 'adaptive'
        result,meta = d.run(obs,combine=mode,review=arm!='base' or name=='pilot',light=light,resume='width' if arm=='width' else retry)
        seconds = perf_counter()-start
        extra = meta.pop('extra',[])
        initial = result-Counter(extra)
        first = list(result)[:meta['rounds'][0][1]]
        copies = Counter(truth)
        assert 0<=meta['spent']<=(2520 if arm=='dual' else plan.allowance)+1.e-8 and result.total()<=320
        assert all(n<=2 for n in Counter(x>>plan.payload for x in result).values())
        assert not extra or initial.total()>=64
        rows.append(dict(seed=seed,bank=public,service=service,k=k,db=db,arm=arm,seconds=seconds,setup=elapsed,
                         first=len(set(first)&set(truth)),miss=(copies-result).total(),false=(result-copies).total(),
                         lost=(copies-initial).total(),wrong=(initial-copies).total(),length=result.total(),
                         collisions=k-len({x>>plan.payload for x in truth}),noise=meta['vhat']/v,action=list(result),
                         review=extra,plan=b.identity(plan),**meta))
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(rows,allow_nan=False))
    tmp.replace(path)
    return path.name


def read(name):
    base,n,points,arms = settings(name)
    data = []
    for service,k,db in points:
        for seed in range(base+1,base+n+1):
            path = OUT/name/f'{service}_{k}_{db}_{seed}.json'
            rows = json.loads(path.read_text())
            if Counter(r['arm'] for r in rows)!=Counter(arms):
                raise ValueError(f'Unpaired arms in {path}')
            for r in rows:
                arm = r['arm']
                if (r['service'],r['k'],r['db'],r['seed'])!=(service,k,db,seed):
                    raise ValueError(f'Mismatched observation in {path}')
                if r.get('bank',seed)!=installation(name,seed):
                    raise ValueError(f'Wrong installation in {path}')
                if name=='pilot' and 'action' not in r:
                    continue  # Original development summaries pre-date action logging.
                p = design(service,arm)
                if arm=='light':
                    p = replace(p,quiet=0)
                sent = Counter(d.words(seed,k,p.service.bits))
                action,extra = Counter(r['action']),Counter(r['review'])
                primary = action-extra
                before = {x>>p.payload for x in primary}
                scores = ((sent-action).total(),(action-sent).total(),(sent-primary).total(),(primary-sent).total())
                if scores!=(r['miss'],r['false'],r['lost'],r['wrong']) or r['length']!=action.total() or r['plan']!=b.identity(p):
                    raise ValueError(f'Invalid scores or plan in {path}')
                if (action.total()>320 or primary+extra!=action or len(before)!=primary.total()
                        or any(x<0 or x>=2**p.service.bits or action[x]!=1 for x in action)
                        or (extra and (len(before)<64 or not {x>>p.payload for x in extra}<=before))
                        or len({x>>p.payload for x in extra})!=extra.total()):
                    raise ValueError(f'Invalid reports in {path}')
                if (not 0<=r['spent']<=(2520 if arm=='dual' else p.allowance)+1.e-8
                        or not 0<=r.get('wide',0)<=min(256,r['calls']) or not 0<=r['tested']<=32*r['calls']+(224 if arm=='width' else 96)*r.get('wide',0)
                        or sum(c for c,_ in r['rounds'])!=r['calls'] or len(r['rounds'])>33 or len(sent)!=k):
                    raise ValueError(f'Invalid search accounting or repeated message in {path}')
            data.extend(rows)
    return data


def score(r,initial=False):
    k = r['k']
    m,f = (r['lost'],r['wrong']) if initial else (r['miss'],r['false'])
    return m/max(k,1)+f/max(k-m+f,1)


def energy(data):
    grid = sorted({r['db'] for r in data})
    n = len({r['seed'] for r in data})
    weights = np.vstack([np.ones(n),np.random.default_rng(5802999).multinomial(n,np.full(n,1/n),size=4000)])/n
    curves,strict = {},{}
    for label,arm,initial in [('base','base',False),('soft','fixed',True),('both','fixed',False)]:
        rows = [[r for r in data if r['db']==x and r['arm']==arm] for x in grid]
        matrix = np.array([[score(r,initial) for r in group] for group in rows])
        curves[label] = crossing(grid,(weights@matrix.T)[:,:,None],[.10])
        if not initial:
            rates = np.array([[[r['miss']/r['k'],r['false']/max(1,r['length'])] for r in group] for group in rows])
            strict[label] = crossing(grid,np.einsum('bs,dsc->bdc',weights,rates))
    results = [report(key,c) for key,c in curves.items()]+[report('base-both',curves['base'],curves['both'])]
    return results+[report('5/2 '+key,c) for key,c in strict.items()]+[report('5/2 base-both',strict['base'],strict['both'])]


def chart(panel):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    grid = sorted({r['db'] for r in panel})
    db = {r['arm']:r['db'] for r in energy(panel)}
    fig,(left,right) = plt.subplots(1,2,figsize=(10,4.25),gridspec_kw={'width_ratios':[1.32,1]})
    fig.subplots_adjust(left=.08,right=.98,bottom=.17,top=.73,wspace=.24)
    fig.text(.025,.91,'When several packets overlap, can they help each other?',size=16,weight='bold',color='#183549')
    fig.text(.025,.845,'320 devices   /   8 antennas   /   3,200 complex uses   /   16 paired frames per energy',color='#546778')
    for ax,title in [(left,'Combined error  (%)'),(right,'Frames losing at least half the reports')]:
        ax.set_title(title,loc='left',size=11,color='#183549',weight='bold')
        ax.spines[['top','right','left']].set_visible(False)
        ax.grid(axis='y',color='#dfe7e9')
        ax.set_axisbelow(True)
        ax.set_xlabel('Transmit $E_b/N_0$  (dB)',color='#183549')
        ax.tick_params(length=0,pad=6,colors='#445968')
    left.axhline(10,color='#83959e',ls='--',lw=1)
    left.set_yscale('log')
    left.set_yticks([3,5,10,20,40,70],labels=['3','5','10','20','40','70'])
    left.minorticks_off()
    left.set_xticks(grid)
    right.set_xticks(range(len(grid)),labels=[f'{x:.2f}' for x in grid])
    right.set_ylim(0,16)
    right.set_yticks(range(0,17,4))
    styles = [('base','base','Baseline','#445c89'),('fixed','both','Joint correction + review','#008271')]
    for i,(arm,key,label,color) in enumerate(styles):
        groups = [[r for r in panel if r['db']==x and r['arm']==arm] for x in grid]
        errors = [100*np.mean([score(r) for r in g]) for g in groups]
        x = np.linspace(grid[0],grid[-1],441)
        left.plot(x,np.interp(x,grid,errors),color=color,lw=2,label=f'{label}   {db[key]:.2f} dB at 10%')
        left.plot(grid,errors,'o',color=color,ms=5)
        left.plot(db[key],10,'D',mfc='white',mec=color,mew=1.5)
        bars = right.bar(np.arange(len(grid))+.36*(i-.5),[sum(2*r['miss']>=r['k'] for r in g) for g in groups],.35,color=color)
        right.bar_label(bars,color=color,size=9,padding=3)
    left.legend(loc='upper right',frameon=False,fontsize=8)
    fig.savefig(OUT/'energy.png',dpi=180)
    plt.close(fig)


def confirmation(panel):
    for name,k in sorted({(r["service"],r["k"]) for r in panel}):
        group = [r for r in panel if (r["service"],r["k"])==(name,k)]
        both = [dict(r,arm="base" if r["arm"]=="adaptive" else "fixed") for r in group]
        print(name,k)
        for d in energy(both):
            if d["arm"]=="soft":
                continue
            print(d["arm"].replace("base","prior").replace("both","retry"),*[round(d[x],4) for x in
                  ("db","linear_lo","linear_hi","lo95","hi95","censored")])
        control = [r for r in group if r["arm"]=="adaptive"]
        retry = [r for r in group if r["arm"]=="finish"]
        if any((x["seed"],x["db"])!=(y["seed"],y["db"]) for x,y in zip(control,retry,strict=True)):
            raise ValueError("Unpaired decisions")
        print("fewer/same/more misses",dict(Counter(int(np.sign(y["miss"]-x["miss"])) for x,y in zip(control,retry))))
        print("false counts",sum(x["false"] for x in control),sum(x["false"] for x in retry),
              "seconds",np.round([np.mean([x["seconds"] for x in data]) for data in (control,retry)],2),
              "wide calls",sum(r["wide"] for r in retry),"added",sum(r["added"] for r in retry))


def retry_chart(panel):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,3,figsize=(10.8,4.3))
    fig.subplots_adjust(left=.069,right=.98,bottom=.245,top=.724,wspace=.23)
    fig.text(.035,.911,"A second look after cancellation stops",fontsize=17,weight="bold",color="#183549")
    fig.text(.035,.84,"12 matched frames per energy    /    100 bits    /    3,200 complex uses    /    cold start",color="#546778")
    for ax,(name,k) in zip(axes,[("anchor",250),("anchor",320),("sixteen",320)],strict=True):
        rows = [r for r in panel if (r["service"],r["k"])==(name,k)]
        grid = sorted({r["db"] for r in rows})
        m = design(name,"finish").service.m
        ax.set_title(f"{m} antennas, {k} users",loc="left",weight="bold",color="#183549",size=11)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#dfe7e9")
        ax.tick_params(length=0,pad=5,colors="#445968",labelsize=9)
        ax.set_yscale("log")
        ax.set_ylim(4,55)
        ax.set_yticks([5,10,20,40],labels=[5,10,20,40])
        ax.minorticks_off()
        ax.set_xticks(grid)
        ax.axhline(10,color="#9f714b",ls="--",lw=1.)
        for arm,label,col in [("adaptive","Previous","#415b86"),("finish","With retry","#008271")]:
            err = np.array([np.mean([score(r) for r in rows if r["arm"]==arm and r["db"]==x]) for x in grid])
            xs = np.linspace(grid[0],grid[-1],301)
            ax.plot(xs,100*np.interp(xs,grid,err),color=col,label=label,lw=1.9)
            ax.plot(grid,100*err,"o",color=col,ms=4)
            db = crossing(grid,err[None,:,None],[.1])[1][0]
            if np.isfinite(db):
                ax.plot(db,10,"D",mfc="white",mec=col,ms=5,mew=1.4)
    axes[0].set_ylabel("Combined error (%)")
    axes[1].set_xlabel("Transmit $E_b/N_0$ (dB)")
    fig.legend(*axes[0].get_legend_handles_labels(),frameon=False,loc="lower left",bbox_to_anchor=(.02,.002),ncol=2)
    fig.text(.48,.041,"Diamonds show interpolated 10% crossings on a coarse grid.",size=9,color="#546778")
    fig.savefig(OUT/"retry.png",dpi=160)
    plt.close(fig)


def show(name):
    base,n,points,arms = settings(name)
    panel = read(name)
    for service,k,db in points:
        data = [r for r in panel if (r['service'],r['k'],r['db'])==(service,k,db)]
        for arm in arms:
            rows = [r for r in data if r['arm']==arm]
            avg = lambda key: np.mean([r[key] for r in rows])
            error = np.mean([score(r) for r in rows])
            print(f"{service:8} {k:3} {db:5} {arm:8} {len(rows):2} error {100*error:6.2f} first {avg('first'):5.1f} "
                  f"stall {sum(2*r['miss']>=k>0 for r in rows):2} extra {avg('lost')-avg('miss'):.2f} "
                  f"wrong {avg('false'):.2f} time {avg('seconds'):.2f}s")
    if name=="confirm":
        confirmation(panel)
        retry_chart(panel)
    if name=='energy':
        chart(panel)
        for row in energy(panel):
            print(row['arm'],{k:round(float(v),4) for k,v in row.items() if k!='arm'})
    if name=='replay':
        original = [r for r in read('energy') if r['arm']=='fixed']
        print('Bypasses',sum(r['skipped'] for r in panel),'changed reports',
              sum(x['action']!=y['action'] for x,y in zip(original,panel,strict=True)))
    if name=='narrow_curve':
        controls = [r for r in read('energy') if r['arm']=='fixed']
        if any((r['seed'],r['db'])!=(s['seed'],s['db']) for r,s in zip(controls,panel,strict=True)):
            raise ValueError('Unpaired power comparison')
        paired = [dict(r,arm='base') for r in controls]+[dict(r,arm='fixed') for r in panel]
        for x in energy(paired):
            if x['arm']!='soft':
                print(x['arm'].replace('base','installed powers').replace('both','narrow powers'),float(x['db']))
    if name in ('installed','sites'):
        for public in sorted({r['bank'] for r in panel}):
            for arm in arms:
                rows = [r for r in panel if r['arm']==arm and r['bank']==public]
                print(public,arm,'mean error',np.mean([score(r) for r in rows]),'severe',sum(2*r['miss']>=r['k'] for r in rows))
    if name=='quiet':
        for _,k,db in points:
            for arm in arms:
                rows = [r for r in panel if (r['arm'],r['k'],r['db'])==(arm,k,db)]
                print(k,db,arm,'count MAE',np.mean([abs(r['raw']-k) for r in rows]),
                      'noise MAE',np.mean([abs(r['noise']-1) for r in rows]))


def paired_task(task):
    import final54 as c
    path = OUT/"paired"/f"{task[0]}.json"
    if not path.exists():
        rows = c.simulate(task)
        data = json.dumps(rows,allow_nan=False)
        c.check(rows,task)
        temp = path.with_suffix(".tmp")
        temp.write_text(data)
        temp.replace(path)
    return task[0]


def paired(workers,read_only):
    import final54 as c
    import assess54
    import pbs
    import summary
    dest = OUT/"paired"
    grid = {100:(-5.95,-5.65,-5.4,-5.),150:(-5.85,-5.5,-5.25,-4.9),200:(-5.6,-5.3,-5.,-4.7),
            250:(-5.4,-5.1,-4.9,-4.6),300:(-5.2,-4.95,-4.7,-4.4,-4.)}
    tasks = [(s,u,"anchor",points[0][1],dict(final=grid[points[0][1]])) for s,u,points in pbs.schedule()]
    original = assess54.matched(b.read("paper_match"))
    if not read_only:
        dest.mkdir(exist_ok=True,parents=True)
        with ProcessPoolExecutor(workers,initializer=b.compare.build_worker) as pool:
            for seed in pool.map(paired_task,tasks):
                print(seed,flush=True)
    rows = [r for task in tasks for r in c.check(json.loads((dest/f"{task[0]}.json").read_text()),task)]
    for r in original:
        if r['arm']=='paper':
            rows.append(r)
        elif r['arm']=='rule':
            if r['plan']!=b.identity(c.design("anchor","base")):
                raise ValueError("Different historical transmitter")
            rows.append(dict(r,m=8,n=3200,arm="base",receiver=c.receiver("base"),extra=[]))
    nodes,_,results = summary.summarize(rows,dest,verbose=False)
    c.plot(nodes,results,dest)
    for r in results:
        if r["target"]=="sum10":
            print(r["k"],r["arm"],*[round(r[x],4) for x in ("db","linear_lo","linear_hi","lo95","hi95")])


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('panels',nargs='+')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--read',action='store_true')
    args = parser.parse_args()
    for name in args.panels:
        if name=="paired":
            paired(args.workers,args.read)
            continue
        base,n,points,arms = settings(name)
        if not args.read:
            (OUT/name).mkdir(parents=True,exist_ok=True)
            with ProcessPoolExecutor(args.workers,initializer=b.compare.build_worker) as pool:
                for result in pool.map(trial,[(name,point,i) for i in range(1,n+1) for point in points]):
                    print(result,flush=True)
        show(name)
