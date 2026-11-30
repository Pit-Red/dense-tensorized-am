# dense_tensorized_am

Dense Associative Memory (Krotov & Hopfield 2016) with its energy written as a
matrix product state over the neurons. Truncating the bond dimension `chi_max`
compresses the memory; the experiments ask whether the compressed model,
started from noise, still copies its stored patterns or generates new ones,
and what the entanglement entropy of the energy MPS says about the data.

## Layout

| path | contents |
|---|---|
| `src/energy/` | DenseAM, circle (grey-state) AM, separation functions; `tensorized/` holds the energy MPS |
| `src/tn/` | tensor-train construction, truncation and log-domain contraction |
| `src/dynamics/` | zero-temperature descent and asynchronous updates |
| `src/metrics/` | attractors, entanglement entropy, generalisation, precision/recall |
| `src/patterns/` | MNIST, Fashion-MNIST, synthetic patterns |
| `src/generative/` | the generation experiment: config, runner, evaluation, paper figures |
| `src/cluster/` | queue-based execution on a Slurm cluster |
| `configs/` | one YAML per experiment (`gen_paper_*`) |
| `notebooks/` | the paper (`paper_*`) and appendix (`appendix_*`, `entanglement_entropy_vs_K`) figures |
| `figures/` | the figures those notebooks write |
| `cluster/slurm/` | Slurm job scripts, see its README |
| `references/` | reference implementations of Hopfield and DenseAM |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate          # .venv/bin/activate.fish for fish
pip install -r requirements.txt
```

## Running

```bash
pytest                                                            # the test suite
python -m src.generative.runner configs/gen_paper_mnist.yaml --workers 4
```

A run writes one row per grid point to `generation.db` and its samples and
fixed points to `results/generation/<name>/<hash>/`. The large sweeps
(`gen_paper_*_large*`) were run on a Slurm cluster:

```bash
bash cluster/slurm/setup.sh                                       # once
bash cluster/slurm/submit.sh configs/gen_paper_mnist_large.yaml -n 128 -t 06:00:00
python -m src.cluster {plan,work,merge,status} CONFIG             # the pieces
```

The notebooks read `generation.db` and the result artifacts; each has its
settings in the first cell.
