from dataclasses import replace
from pathlib import Path
import unittest

import cluster59 as job
from readback59 import aligned,comparisons


class Confirmation(unittest.TestCase):
    def test_identity(self):
        p = job.groups()["g175"][0]
        aligned(p,job.groups()["g175"][1])
        for q in (replace(p,public=p.public+1),replace(p,first=p.first+1),replace(p,repeats=2)):
            with self.assertRaises(ValueError):
                aligned(p,q)

    def test_tasks(self):
        files = [job.c.path(Path("."),p,i) for p,ids in job.jobs() for i in ids]
        self.assertEqual(len(files),len(set(files)))
        self.assertEqual(len(files),sum(p.frames for p in job.panels()))
        self.assertEqual(len(job.release()),64)
        for group in job.groups().values():
            comparisons(group[0],{a for p in group for a in p.grid})

    def test_coverage(self):
        for q in job.anchor():
            if not q.k: continue
            for arm in ("adapt_wide","adapt_flat"):
                runs = [p for p in (*job.earlier(),*job.panels()) if p.name==q.name and arm in p.grid]
                self.assertEqual(len(runs),1)
                aligned(q,runs[0])
        for p in job.panels():
            if p.name.startswith("long"):
                for arm in p.grid:
                    self.assertEqual(job.array.plan(p.key,arm).length,512)

    def test_independent_confirmation(self):
        known = {p.seeds(i)[1] for p in job.earlier() for i in range(p.frames)}
        for p in job.panels():
            if p.name.startswith(("four","long","peak")):
                books = {p.seeds(i)[1] for i in range(p.frames)}
                self.assertFalse(known & books)
                self.assertEqual(len(books),p.frames)
