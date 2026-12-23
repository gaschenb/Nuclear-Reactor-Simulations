"""Monte Carlo ensembles of the stochastic lattice model.

Each member is an independent realisation of the continuous-time Markov chain of cell damage
(its own random stream) and, optionally, of uncertain damage-progression parameters sampled
from log-normal / normal distributions. Members run in parallel processes.

The outcome statistics are estimated from the members: probabilities of each end state with
Wilson 95 % intervals, and empirical distributions of the times of the first failure, first
melt, relocation and lower-head failure.
"""
from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field

import numpy as np

# uncertain inputs: name -> (kind, spread). "log": multiplicative log-normal with sigma = spread;
# "abs": additive normal with sigma = spread (K)
UNCERTAIN = {
    "clad_fail_rate": ("log", 0.5),
    "damage_rate": ("log", 0.5),
    "melt_rate": ("log", 0.5),
    "reloc_tau": ("log", 0.4),
    "T_clad_fail": ("abs", 25.0),
    "T_damage": ("abs", 40.0),
    "T_liquefy": ("abs", 40.0),
}

# plant and physics inputs, all multiplicative, for best-estimate-plus-uncertainty runs
PLANT = {
    "decay_mult": ("log", 0.04),        # ANS-5.1 decay heat
    "h_gap": ("log", 0.25),             # pellet-clad gap conductance (stored heat)
    "cool_mult": ("log", 0.20),         # steam cooling and film boiling
    "eccs_mult": ("log", 0.10),         # injection flow
    "alpha_D": ("log", 0.10),
    "alpha_mod": ("log", 0.10),
    "alpha_void": ("log", 0.10),
}
INPUT_SETS = {"damage": UNCERTAIN, "plant": PLANT, "all": {**UNCERTAIN, **PLANT}}

EVENTS = ("first cladding failure", "first loss", "first molten", "first relocation",
          "lower-head failure")
EVENT_LABELS = {"first cladding failure": "clad failure", "first loss": "loss of rod geometry",
                "first molten": "first melt", "first relocation": "relocation",
                "lower-head failure": "vessel breach"}


def sample_overrides(rt, rng, scale=1.0, inputs="damage", z=None):
    """One draw of the uncertain inputs. z: standard normal values to use instead of rng."""
    out = {}
    for j, (k, (kind, s)) in enumerate(INPUT_SETS[inputs].items()):
        v = getattr(rt, k)
        d = (rng.normal() if z is None else z[j]) * s * scale
        out[k] = float(v * math.exp(d) if kind == "log" else v + d)
    return out


def latin_hypercube(n, d, seed=0):
    """n x d standard normal values, one in each of n equally likely strata of every input
    (McKay et al. 1979)."""
    from scipy.stats import norm
    rng = np.random.default_rng(seed)
    u = (np.argsort(rng.random((n, d)), axis=0) + rng.random((n, d))) / n
    return norm.ppf(np.clip(u, 1e-12, 1 - 1e-12))


SERIES = ("frac_intact", "H2", "T_clad_max", "T_fuel_max", "P_total", "p", "release", "frac_molten",
          "frac_relocated")


def _member(args):
    key, params, seed, uncertain, nx, nz, inputs, z = args
    from .simulator import Simulator, SCENARIOS
    from .reactors import REACTORS
    sc = SCENARIOS[key] if isinstance(key, str) else key
    ov = None
    if uncertain > 0:
        rt = REACTORS[sc.reactor]
        ov = sample_overrides(rt, np.random.default_rng(10_000 + seed), uncertain, inputs, z)
    sim = Simulator(sc, params=params, seed=seed, nx=nx, nz=nz, overrides=ov)
    r = sim.run()
    s = r.summary
    step = max(1, len(r.t) // 400)
    fuel = r.snapshots[-1].fields
    Tf_peak = np.nanmax(np.stack([sn.fields["T_fuel"] for sn in r.snapshots]), axis=0)
    out = dict(seed=seed, overrides=ov or {}, times=dict(s["times"]),
               peak_power=s["peak_power"], peak_fuel_T=s["peak_fuel_T"], peak_clad_T=s["peak_clad_T"],
               H2_kg=s["H2_kg"], molten_max=s["molten_max"], relocated=s["relocated"],
               failed=s["failed_or_worse"], damaged=s["damaged_or_worse"], release=s["release"], peak_enthalpy=s["peak_enthalpy"], ECR_max=s["ECR_max"],
               vessel_failed=s["vessel_failed"], t=r.t[::step], runtime=r.runtime,
               nx=r.nx, nz=r.nz, fuel_mask=r.fuel_mask, cell_times=r.cell_times.astype(np.float32),
               state_end=fuel["state"].astype(np.float32), Tf_peak=Tf_peak.astype(np.float32))
    out["series"] = {k: np.asarray(r.series[k])[::step] for k in SERIES if k in r.series}
    out["frac_intact"], out["H2"] = out["series"]["frac_intact"], out["series"]["H2"]
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(c - h, 0.0), min(c + h, 1.0)


# ------------------------------------------------------------------ sensitivity
def spearman(x, y):
    """Rank correlation; tied values share their average rank."""
    from scipy.stats import rankdata
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return float("nan")
    return float(np.corrcoef(rankdata(x[ok]), rankdata(y[ok]))[0, 1])


def prcc(X, y):
    """Partial rank correlation of y with each column of X: the correlation that is left after the
    linear effect of the other columns (in ranks) is taken out of both. Returns (coefficients,
    p-values); NaN for constant columns or when there are too few samples."""
    from scipy.stats import rankdata, t as student
    X, y = np.asarray(X, float), np.asarray(y, float)
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    X, y = X[ok], y[ok]
    r, p = np.full(X.shape[1], np.nan), np.full(X.shape[1], np.nan)
    use = [j for j in range(X.shape[1]) if len(y) and np.ptp(X[:, j]) > 0]
    dof = len(y) - 1 - len(use)
    if dof < 3 or np.ptp(y) == 0:
        return r, p
    R = np.column_stack([rankdata(X[:, j]) for j in use])
    ry = rankdata(y)
    for i, j in enumerate(use):
        A = np.column_stack([np.ones(len(y)), np.delete(R, i, 1)])
        res = [v - A @ np.linalg.lstsq(A, v, rcond=None)[0] for v in (R[:, i], ry)]
        den = math.sqrt(float(res[0] @ res[0]) * float(res[1] @ res[1]))
        c = float(np.clip(res[0] @ res[1] / den, -1, 1)) if den > 1e-9 else float("nan")
        r[j] = c
        p[j] = 2 * student.sf(abs(c) * math.sqrt(dof / max(1 - c * c, 1e-15)), dof)
    return r, p


# ------------------------------------------------------------------ tolerance limits
def wilks_order(n, prob=0.95, conf=0.95):
    """Largest k such that the k-th highest of n independent runs is an upper limit for at least a
    fraction prob of the population, with confidence conf (Wilks 1941). 0: n is too small."""
    from scipy.stats import binom
    k = 0
    while k < n and binom.cdf(n - k - 1, n, prob) >= conf:
        k += 1
    return k


def wilks_size(prob=0.95, conf=0.95, order=1):
    """Number of runs needed to use the order-th highest value: 59, 93, 124 ... for 95/95."""
    n = order
    while wilks_order(n, prob, conf) < order:
        n += 1
    return n


@dataclass
class EnsembleResult:
    scenario: str
    members: list = field(default_factory=list)
    inputs: str = "damage"
    sampling: str = "random"

    @property
    def n(self):
        return len(self.members)

    def probability(self, what):
        """P(outcome) with a Wilson 95 % interval. what: 'clad failure', 'melt', 'relocation',
        'vessel breach' or any key of EVENTS."""
        alias = {"clad failure": "first cladding failure", "damage": "first loss",
                 "melt": "first molten", "relocation": "first relocation",
                 "vessel breach": "lower-head failure"}
        key = alias.get(what, what)
        k = sum(1 for m in self.members if key in m["times"])
        return wilson(k, self.n)

    def times(self, what):
        alias = {"clad failure": "first cladding failure", "damage": "first loss",
                 "melt": "first molten", "relocation": "first relocation",
                 "vessel breach": "lower-head failure"}
        key = alias.get(what, what)
        return np.sort([m["times"][key] for m in self.members if key in m["times"]])

    def table(self):
        rows = []
        for ev in EVENTS:
            p, lo, hi = self.probability(ev)
            t = self.times(ev)
            med = f"{np.median(t) / 3600:.2f} h" if len(t) else "—"
            spread = f"{np.percentile(t, 5) / 3600:.2f}–{np.percentile(t, 95) / 3600:.2f} h" if len(t) > 2 else "—"
            rows.append((EVENT_LABELS[ev], f"{p:.2f} [{lo:.2f}, {hi:.2f}]", med, spread))
        return rows

    def metric(self, name):
        return np.array([m[name] for m in self.members], float)

    def input_matrix(self):
        """(names, n x d matrix) of the sampled inputs."""
        names = list(INPUT_SETS[self.inputs])
        return names, np.array([[m["overrides"].get(k, np.nan) for k in names] for m in self.members], float)

    def sensitivity(self, y):
        """[(input, Spearman rho, partial rank correlation, its p-value)], strongest first.
        y: a metric name or one value per member."""
        y = self.metric(y) if isinstance(y, str) else np.asarray(y, float)
        names, X = self.input_matrix()
        if not len(y):
            return []
        pr, pv = prcc(X, y)
        rows = [(k, spearman(X[:, j], y), float(pr[j]), float(pv[j])) for j, k in enumerate(names)]
        return sorted(rows, key=lambda r: -max(abs(v) if np.isfinite(v) else -1.0 for v in (r[2], r[1] * 1e-3)))

    def tolerance_limit(self, name, prob=0.95, conf=0.95):
        """Upper prob/conf tolerance limit of a metric from order statistics, as (limit, order).
        None with too few members. Needs independent members, so not Latin hypercube ones."""
        if self.sampling != "random":
            return None
        v = np.sort(self.metric(name) if isinstance(name, str) else np.asarray(name, float))
        k = wilks_order(len(v), prob, conf) if np.isfinite(v).all() else 0
        return (float(v[len(v) - k]), k) if k else None


def run_ensemble(key, n=16, params=None, uncertain=1.0, seed0=0, workers=None, nx=None, nz=None,
                 inputs="damage", sampling="random",
                 progress=None, cancelled=None, on_member=None):
    """Run n members of scenario `key` (a key or a Scenario). uncertain scales the parameter
    spreads (0 = only the stochastic damage chain varies), inputs picks the set that is sampled
    ("damage", "plant" or "all") and sampling is "random" or "lhs". progress(i, n) and on_member(member)
    after each member."""
    if inputs not in INPUT_SETS or sampling not in ("random", "lhs"):
        raise ValueError(f"inputs must be one of {', '.join(INPUT_SETS)}; sampling 'random' or 'lhs'")
    Z = latin_hypercube(n, len(INPUT_SETS[inputs]), seed0) if sampling == "lhs" else [None] * n
    args = [(key, params, seed0 + i, uncertain, nx, nz, inputs, Z[i]) for i in range(n)]
    res = EnsembleResult(key if isinstance(key, str) else key.key, inputs=inputs, sampling=sampling)
    workers = workers or max(1, min(n, (os.cpu_count() or 2) - 1))
    if workers == 1:
        for i, a in enumerate(args):
            if cancelled is not None and cancelled():
                break
            res.members.append(_member(a))
            if on_member:
                on_member(res.members[-1])
            if progress:
                progress(i + 1, n)
        return res
    ex = ProcessPoolExecutor(max_workers=workers)
    try:
        futs = [ex.submit(_member, a) for a in args]
        for i, f in enumerate(as_completed(futs)):
            if cancelled is not None and cancelled():
                break
            res.members.append(f.result())
            if on_member:
                on_member(res.members[-1])
            if progress:
                progress(i + 1, n)
    finally:
        # on cancel (or an exception from progress) drop the queued members without waiting
        ex.shutdown(wait=len(res.members) == n, cancel_futures=True)
    res.members.sort(key=lambda m: m["seed"])
    return res
