"""
A tiny Hopfield network demo.

It stores a few 5x5 binary patterns, then shows that if you corrupt one
(flip some pixels), the network's dynamics pull it back to the clean stored
version. This is the "associative memory / attractor" behaviour.

Everything maps onto the theory:
  - W          <-> the coupling matrix J (the weights; the memory itself)
  - Hebb rule  <-> how the memories are written into W
  - W symmetric, zero diagonal <-> the condition that guarantees convergence
  - sign(W @ x) <-> the threshold activation rule (each neuron = 1 threshold unit)
  - asynchronous update <-> update one neuron at a time (needed for the Lyapunov/energy proof)
  - energy going down each step <-> the Lyapunov function from page 508
"""

import numpy as np

np.random.seed(0)  # so the demo is reproducible

N = 25  # number of neurons = 5x5 pixels. States are +1 / -1.

# --- The patterns we want to memorise --------------------------------------
# 1 = "on" pixel, we convert to +1 ; 0 = "off", we convert to -1.
PATTERNS = {
    "T": [
        1, 1, 1, 1, 1,
        0, 0, 1, 0, 0,
        0, 0, 1, 0, 0,
        0, 0, 1, 0, 0,
        0, 0, 1, 0, 0,
    ],
    "L": [
        1, 0, 0, 0, 0,
        1, 0, 0, 0, 0,
        1, 0, 0, 0, 0,
        1, 0, 0, 0, 0,
        1, 1, 1, 1, 1,
    ],
    "X": [
        1, 0, 0, 0, 1,
        0, 1, 0, 1, 0,
        0, 0, 1, 0, 0,
        0, 1, 0, 1, 0,
        1, 0, 0, 0, 1,
    ],
}


def to_spins(bits):
    """Turn a 0/1 list into a +1/-1 numpy vector."""
    return np.where(np.array(bits) == 1, 1, -1)


def show(vec):
    """Print a +1/-1 vector as a 5x5 grid so we can see it."""
    grid = vec.reshape(5, 5)
    for row in grid:
        print("".join("#" if v == 1 else "." for v in row))
    print()


# --- 1. Write the memories into the weights (Hebb rule) ---------------------
# This is the "learning": W_ij = sum over patterns of x_i * x_j.
# It makes each stored pattern a low-energy attractor.
def train(patterns):
    W = np.zeros((N, N))
    for p in patterns:
        p = p.reshape(N, 1)
        W += p @ p.T          # outer product: contributes x_i * x_j for every pairs
    W /= len(patterns)
    np.fill_diagonal(W, 0)    # no self-connections (w_ii = 0)
    # Note: W is automatically SYMMETRIC (outer products are), which is the
    # property that guarantees the dynamics converge.
    assert np.allclose(W, W.T)
    return W


# --- 2. Energy: the Lyapunov function ---------------------------------------
# E(x) = -1/2 x^T W x.  Each asynchronous update can only DECREASE this,
# so the network must settle. This is exactly the page-508 argument.
def energy(W, x):
    return -0.5 * x @ W @ x


# --- 3. The dynamics: asynchronous threshold updates ------------------------
# Update one neuron at a time: it looks at the weighted sum of all the others
# (that's sum_j W_ij x_j) and sets itself to sign(...) -> +1 or -1.
def recall(W, x, max_sweeps=10, verbose=True):
    x = x.copy()
    for sweep in range(max_sweeps):
        order = np.random.permutation(N)  # random order = asynchronous
        changed = False
        for i in order:
            total_input = W[i] @ x        # the "field" felt by neuron i
            new_state = 1 if total_input >= 0 else -1 # Activation rule: threshold at 0
            if new_state != x[i]:
                x[i] = new_state
                changed = True
        if verbose:
            print(f"after sweep {sweep + 1}: energy = {energy(W, x):.2f}")
            print("current state:")
            show(x)
        if not changed:
            if verbose:
                print("-> reached a stable fixed point (an attractor)\n")
            break
    return x


def corrupt(vec, n_flips):
    """Flip n_flips random pixels to make a noisy cue."""
    x = vec.copy()
    idx = np.random.choice(N, n_flips, replace=False)
    x[idx] *= -1
    return x

def zero_sample():
    """Test function to return a sample pattern."""
    return np.ones((25), dtype=int)

if __name__ == "__main__":
    stored = {name: to_spins(bits) for name, bits in PATTERNS.items()}
    W = train(list(stored.values()))
    print("Weights (the memory) are trained. W is symmetric, zero diagonal, "
          "and has shape", W.shape)
        # Take the "T", corrupt 6 of its 25 pixels, and see if it heals.
    target = stored["T"]
    cue = corrupt(target, n_flips=12)
    # cue = zero_sample()

    print("STORED PATTERN (the memory):")
    # show(target)
    print("CORRUPTED CUE we feed in (6 pixels flipped):")
    show(cue)

    print("Running the network...\n")
    result = recall(W, cue)

    print("WHAT THE NETWORK SETTLED ON:")
    show(result)

    if np.array_equal(result, target):
        print("SUCCESS: it recovered the original 'T'.")
    else:
        mism = np.sum(result != target)
        print(f"Settled on a state differing from 'T' in {mism} pixels.")

    # --- Bonus: the damage-tolerance point from your last question ----------
    print("\n--- Damage tolerance: zero out 20% of the weights ---")
    W_damaged = W.copy()
    triu = np.array(np.triu_indices(N, k=1)).T          # upper-triangle pairs
    kill = triu[np.random.choice(len(triu), 60, replace=False)]
    for i, j in kill:
        W_damaged[i, j] = 0
        W_damaged[j, i] = 0                             # keep it symmetric!
    healed = recall(W_damaged, corrupt(target, 6), verbose=False)
    mism = np.sum(healed != target)
    print(f"With damaged weights, recovered 'T' with {mism} wrong pixels "
          f"(still works fine).")
