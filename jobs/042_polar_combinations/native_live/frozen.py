"""Reproduce a native panel using its declared source files, excluding unrelated later studies."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from frames import ROOT,digest,read
import native_panel


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('panel');p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1)
    a=p.parse_args();f=read(native_panel.OUT/a.panel/'panel.json');seeds=f['seeds']
    # Native collection always verifies every digest declared at freeze. Later unrelated directories/files need not exist.
    def declared():return {path:digest(ROOT/path) for path in f['sources']}
    with patch.object(native_panel,'sources',declared):
        native_panel.collect(a.panel,seeds[0],seeds[-1],f['kinds'],f['db'],a.worker,a.workers)
