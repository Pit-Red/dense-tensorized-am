# Running on a Slurm cluster

The generation experiments (`configs/gen_*.yaml`) run as many independent
workers pulling grid points from a shared queue on disk. Everything below
runs from the repository root on a login node.

## Once

```bash
git clone <this repository> ~/dense-tensorized-am
cd ~/dense-tensorized-am
cp cluster/slurm/site.example.sh cluster/slurm/site.sh
$EDITOR cluster/slurm/site.sh               # account, partitions, storage
bash cluster/slurm/setup.sh                 # runtime, data, tests
```

`site.sh` is not tracked; `env.sh` reads it and fills in defaults for
everything it leaves unset (see the comments there). `setup.sh` creates
`results/` and `logs/` (in `DTAM_STORAGE` if set, linked into the
repository), builds the Python runtime (a venv by default, or a container
image), downloads MNIST and Fashion-MNIST into `data/`, and runs the cluster
tests inside the runtime. Rerunnable; `FORCE=1` rebuilds the runtime.

To copy an existing `generation.db` so finished points are skipped:

```bash
scp generation.db cluster:dense-tensorized-am/
```

## Each run

```bash
bash cluster/slurm/submit.sh configs/gen_paper_mnist_large.yaml -n 128 -t 06:00:00
```

0. **check** (login node): counts the points already done, in
   `generation.db` or finished in the queue but not yet merged. If none is
   open it stops without submitting anything; otherwise it caps `-n` at the
   number of open points. Run it alone with
   `source cluster/slurm/env.sh && run_py -m src.cluster todo CONFIG`;
1. **plan** (login node): the points not yet in `generation.db`, most
   expensive first, written to `results/queue/<name>/<hash>/plan.json`;
2. **workers**: a job array of up to `-n` tasks, each a worker that claims
   the most expensive free point, runs it, writes its record, repeats;
3. **merge**: a job that runs after the workers (`afterany`) and writes every
   record into `generation.db`.

| option | default | meaning |
|---|---|---|
| `-n N` | 64 | workers (array tasks) |
| `-c C` | 1 | cores per worker = BLAS threads |
| `-t TIME` | 04:00:00 | time limit per worker |
| `-m MEM` | 4G | memory per core (1.6G peak at K = 1000, chi_max 128) |
| `--nodes N` | – | whole nodes instead: `DTAM_NODE_CORES` / C workers each |
| `--retry-failed` | – | rerun points whose last attempt failed |
| `--dry-run` | – | print the `sbatch` lines only |

Watch and inspect:

```bash
squeue --me
source cluster/slurm/env.sh && run_py -m src.cluster status CONFIG
tail -f logs/dtam-work-<jobid>_<task>.out
```

**Resuming** is the same command again. A point that was running when its
worker hit the time limit loses its heartbeat and is taken by a new worker
after 10 minutes; finished points are never rerun. `merge` is idempotent and
can be run by hand at any time, also while workers run.

Then copy `generation.db` back with `bash cluster/slurm/pull_db.sh` (ssh host
`DTAM_HOST`, default `cluster`). Notebooks fetch any missing result artifact
from the same host on demand (`src/generative/remote.py`).

## Other jobs

- `backfill.sh` writes MPS checkpoints for finished points that lack one.
- `energies.sbatch` computes the energy distributions of single points.
- `points.sbatch` / `points_node.sbatch` run one module call per task, as a
  job array or packed onto a whole node.

## How the parallelism works

- **The unit is one grid point.** All cutoffs of one width share a stage-1
  init; the first worker that needs it builds it and caches it in the queue
  (`inits/`), the others take other points meanwhile. A (beta, K, seed) group
  that took ~1 h serially at K = 8000 (13 min init + 3 x 15-19 min builds)
  finishes in about init + one build.
- **Largest first.** The plan is sorted by cost (K x chi_max^2), so the long
  points start immediately and the short ones fill the gaps at the end.
- **No database on compute nodes.** SQLite's locking is not reliable on
  parallel file systems with concurrent writers; workers write one JSON file
  per point and only `plan` / `merge` touch `generation.db`, from one process.
- **Disk.** A cached init (up to ~200 MB at chi_max 128) is deleted as soon
  as every point needing it is finished, so only inits in progress take
  space.
- **Claims** are files created atomically (`O_EXCL`), refreshed every minute
  while a worker runs; see `src/cluster/queue.py`.

**Sizing.** The run takes about max(total work / N, longest point). One-core
workers give the best throughput; `-c 2..4` only shortens the slowest
points. `--nodes` suits runs large enough to fill whole nodes.
