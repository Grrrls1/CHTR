"""Supplement on validation IDs only. Never writes the main protocol or decision."""
from multiprocessing import get_context
import os
from pathlib import Path
import sys
import evaluate_book_geometry as g


if __name__ == '__main__':
    g.out = Path(sys.argv[1])/'sensitivity'
    g.split = 'val'
    g.groups = ['A','XY1','XY3','W125','W500']
    g.GROUPS.update(XY1=(1,0), XY3=(3,0), W125=(0,.125), W500=(0,.5))
    g.exp = g.Experiment(g.RUN, gpu=False)
    g.identity = g.c.digest([g.exp.identity,g.GROUPS,g.old.sha256_file(Path(g.__file__))])
    (g.out/'val').mkdir(parents=True, exist_ok=True)
    ids = g.c.read_json(g.RUN/'manifests/BOOK/val100.json')['ids']
    with get_context('fork').Pool(int(os.environ.get('SLURM_CPUS_PER_TASK',1))) as pool:
        rows = pool.map(g.worker, ids, chunksize=1)
    g.c.write_csv(g.out/'val.csv',[x for r in rows for x in r.values()])
