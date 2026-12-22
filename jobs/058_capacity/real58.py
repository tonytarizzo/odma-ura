"""Keep legacy C++ receivers with conflicting module names in separate interpreters."""
import json
from pathlib import Path
import sys

from grid58 import Panel


def evaluate(panel,indices,tmp):
    if panel.kind in ("compact","coupled"):
        import gm58
        gm58.setup(tmp)
        return [list(gm58.campaign(panel,panel.seeds(i)[0],tmp)) for i in indices]
    if panel.kind!="shelf":
        raise ValueError(panel.kind)
    import reweight58 as rw
    rw.old.install(tmp)
    widths = {"equal053":0.,"half053":.5}
    return [[r for arm,xs in panel.grid.items() for r in rw.evaluate(panel.seeds(i)[0],panel.k,xs,widths[arm])] for i in indices]


if __name__=="__main__":
    path = Path(sys.argv[1])
    p,ids = json.load(sys.stdin)
    rows = evaluate(Panel(**p),ids,path.parent)
    path.write_text(json.dumps(rows,allow_nan=False,default=lambda x:x.item()))
