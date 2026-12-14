"""Verify independent staged receipts against complete cold catalogue actions on fresh frames."""
from frames import OUT,catalogue,frame,read


def check():
    cases=[('A',984001),('B',984101),('extra',997001),('extra',997101)]
    # Include a physical case where the joined challenge changes the counted result.
    cases+=next(([('A',s)] for s in range(984001,984065)
                 if (lambda a:a['join']['misses']<a['paid']['misses'])(read(OUT/'joined_transfer/A'/f'{s}.json')['arms'])),[])
    for group,seed in cases:
        s,_,_=frame(seed);r=read(OUT/'joined_transfer'/group/f'{seed}.json')
        out,m=catalogue('DEC-39',s)
        assert m['complete'] and m['catalogue_id']=='DEC-39' and out==dict(r['arms']['join']['action'])
        assert m['constituent_challenge']['issued'] and set(out)<=set(m['bank'])
        if group in ('A','B'):
            out,m=catalogue('DEC-36',s,terminal_policy='scan_rate')
            base=read(OUT/group/f'frame_{seed}.json')['arms']['held_scan_rate']
            assert out==dict(base['action'])
        print(seed,group,'complete catalogue replay matched',flush=True)


if __name__=='__main__':check()
