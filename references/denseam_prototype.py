"""
Dense Associative Memory on T / L / X, using the update rule EXACTLY as stated in
Krotov et al., "Modern Methods in Associative Memory" (arXiv:2507.06211).

Energy (discrete case, Eq. in the paper):
    E = - sum_{mu=1}^K  F( sum_{i=1}^D  xi_i^mu * sigma_i )

Asynchronous update rule (the paper's Eq.):
    sigma_i <- Sign[ sum_{mu=1}^K  xi_i^mu * f( sum_{j != i} xi_j^mu * sigma_j ) ]
with the activation  f(.) = F'(.)  (derivative of the separation function F).

Key features that make this the CLASSICAL Krotov-Hopfield form (vs. the earlier
synchronous softmax shortcut):
  * asynchronous: neurons updated one at a time, in random order
  * leave-one-out field: neuron i is excluded from its own input (sum_{j != i})
  * f = F', so energy and update use the SAME separation function F
Here F(a) = (1/beta) exp(beta a)  =>  f(a) = exp(beta a)   (exponential DenseAM).
"""

import numpy as np

np.random.seed(0)
N = 25   # D in the paper's notation (number of feature neurons)

PATTERNS = {
    "T": [1,1,1,1,1, 0,0,1,0,0, 0,0,1,0,0, 0,0,1,0,0, 0,0,1,0,0],
    "L": [1,0,0,0,0, 1,0,0,0,0, 1,0,0,0,0, 1,0,0,0,0, 1,1,1,1,1],
    "X": [1,0,0,0,1, 0,1,0,1,0, 0,0,1,0,0, 0,1,0,1,0, 1,0,0,0,1],
}

def to_spins(bits):
    return np.where(np.array(bits) == 1, 1.0, -1.0)

def show(vec):
    for row in vec.reshape(5, 5):
        print("".join("#" if v >= 0 else "." for v in row))
    print()

# --- Separation function F and its derivative f = F' (exponential DenseAM) ---
BETA = 0.5

def F(a):                    # separation function (used in the ENERGY)
    return np.exp(BETA * a) / BETA

def f(a):                    # activation = F'(a)  (used in the UPDATE)
    return np.exp(BETA * a)

def energy(Xi, sigma):
    # E = - sum_mu F( xi^mu . sigma )
    overlaps = Xi @ sigma
    # stable: F(a) = (1/beta) exp(beta a); factor out the max for the sum
    m = overlaps.max()
    return -(np.exp(BETA * (overlaps - m)).sum() / BETA) * np.exp(BETA * m)

# --- The paper's asynchronous update rule ------------------------------------
def recall(Xi, sigma, max_sweeps=20, verbose=False):
    sigma = sigma.copy()
    K = Xi.shape[0]
    for sweep in range(max_sweeps):
        changed = False
        for i in np.random.permutation(N):                 # asynchronous, random order
            # leave-one-out overlap for each stored pattern:  sum_{j != i} xi_j^mu sigma_j
            o_loo = Xi @ sigma - Xi[:, i] * sigma[i]        # shape (K,)
            # field_i = sum_mu xi_i^mu * f(o_loo_mu)
            m = o_loo.max()                                  # numerical stability
            fvals = np.exp(BETA * (o_loo - m))               # f up to the positive factor exp(beta m)
            field_i = np.dot(Xi[:, i], fvals)                # sign unaffected by dropping exp(beta m)>0
            new = 1.0 if field_i >= 0 else -1.0
            if new != sigma[i]:
                sigma[i] = new
                changed = True
        if verbose:
            print(f"  sweep {sweep+1}: energy = {energy(Xi, sigma):.4g}")
        if not changed:
            if verbose:
                print("  -> stable fixed point reached")
            break
    return sigma

def corrupt(vec, n_flips, rng):
    x = vec.copy()
    idx = rng.choice(N, n_flips, replace=False)
    x[idx] *= -1
    return x

if __name__ == "__main__":
    stored = {k: to_spins(v) for k, v in PATTERNS.items()}
    Xi = np.array(list(stored.values()))     # (K, D) = (3, 25); rows are xi^mu
    rng = np.random.default_rng(1)

    target = stored["T"]
    cue = corrupt(target, n_flips=15, rng=rng)

    print("STORED T:");                 show(target)
    print("CORRUPTED CUE (8 flips):");  show(cue)
    print(f"Recall with F(a)=(1/b)exp(b a), f=F'=exp(b a), beta={BETA}, "
          f"asynchronous, leave-one-out:")
    result = recall(Xi, cue, verbose=True)
    print("\nRECOVERED:");              show(result)
    print("SUCCESS" if np.array_equal(result, target)
          else f"differs in {int((result != target).sum())} pixels")

    # sanity: every stored pattern must be a fixed point
    print("\nFixed-point check (each stored pattern should be stable):")
    for name, p in stored.items():
        out = recall(Xi, p, verbose=False)
        print(f"  {name}: {'stable' if np.array_equal(out, p) else 'NOT stable'}")
