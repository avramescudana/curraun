"""
Gauge-invariant longitudinal field correlators along light-like (eikonal) jet paths, for many start times
in one Glasma evolution:

    C_F(tau_s, tau) = < tr F_z(tau_s, x0) W F_z(tau, x0 + tau - tau_s) W^dagger >_{x0},    F = E, B.

The jet starts at the site x0 at tau_s and moves along +x one lattice site per lattice time unit. At
tau = tau_s + d it sits at x0 + d; W is the product of the x-links from x0 to x0 + d, each taken at the time
the jet crosses it (light-like staircase). The average runs over all N^2 start sites.

Differences from JetFieldsCorrelators (qhat_correlators.py):
  - the second field sits at x0 + (tau - tau_s), not at x0 + tau, so start times tau_s > 0 are correct;
  - all start times in one evolution (one Wilson line per start time);
  - the same units on the CPU and with CUDA (GeV^4, the 1/g^2 included);
  - an Apple GPU version (MY_NUMBA_TARGET="mlx", float32, EikonalCorrelatorsMLX).

Check: a random gauge transformation of the whole lattice leaves C unchanged to machine precision.
"""

import numpy as np

from curraun.numba_target import myjit, my_parallel_loop, use_cuda, use_mlx
import curraun.lattice as l
import curraun.su as su
from curraun.qhat_correlators import compute_E, compute_B

if use_cuda:
    import numba.cuda as cuda

HBARC = 0.197326        # GeV fm

FIELDS = ("E", "B")


class EikonalCorrelators:
    """
    Correlators for the start times start_steps (lattice time units, >= 1), recorded for d = 0 .. n_lags - 1.
    Call `measure(T)` once per lattice time unit, after the evolution has reached the integer time T.
    Results (lattice units, before the 1/g^2) in `self.C[field][k, d]`; use `correlators_GeV4`.
    """

    def __init__(self, s, start_steps, n_lags):
        self.s = s
        self.n = s.n
        nn = s.n ** 2
        self.start_steps = np.asarray(start_steps, dtype=np.int64)
        K = len(self.start_steps)
        self.K = K
        self.n_lags = n_lags

        self.F = {f: np.zeros((nn, 3, su.GROUP_ELEMENTS), dtype=su.GROUP_TYPE) for f in FIELDS}
        self.Fform = {f: np.zeros((K, nn, su.GROUP_ELEMENTS), dtype=su.GROUP_TYPE) for f in FIELDS}
        self.W = np.zeros((K, nn, su.GROUP_ELEMENTS), dtype=su.GROUP_TYPE)
        self.out = {f: np.zeros((K, nn), dtype=su.GROUP_TYPE_REAL) for f in FIELDS}
        self.sums = {f: np.zeros(K, dtype=np.float64) for f in FIELDS}
        self.lag = np.full(K, -1, dtype=np.int64)              # d = T - T_s for the started paths, -1 before
        self.C = {f: np.full((K, n_lags), np.nan) for f in FIELDS}

        if use_cuda:
            self.d_F = {f: cuda.to_device(a) for f, a in self.F.items()}
            self.d_Fform = {f: cuda.to_device(a) for f, a in self.Fform.items()}
            self.d_W = cuda.to_device(self.W)
            self.d_out = {f: cuda.to_device(a) for f, a in self.out.items()}
            self.d_sums = {f: cuda.to_device(a) for f, a in self.sums.items()}
        else:
            self.d_F, self.d_Fform, self.d_W, self.d_out, self.d_sums = self.F, self.Fform, self.W, self.out, self.sums

    def measure(self, T):
        n, nn = self.n, self.n ** 2
        compute_E(self.s, self.d_F["E"])
        compute_B(self.s, self.d_F["B"])

        for k in np.nonzero(self.start_steps == T)[0]:          # paths that start now
            my_parallel_loop(store_kernel, nn, self.d_F["E"], self.d_F["B"], self.d_Fform["E"], self.d_Fform["B"], self.d_W, k)
        started = self.start_steps <= T
        if not started.any():
            return
        self.lag[started] = T - self.start_steps[started]
        lag = self.lag.copy()
        lag[lag >= self.n_lags] = -1                               # recorded long enough
        if (lag < 0).all():
            return
        d_lag = cuda.to_device(lag) if use_cuda else lag

        my_parallel_loop(update_kernel, nn, self.s.d_u0, self.d_W, d_lag, n)
        for f in FIELDS:
            my_parallel_loop(corr_kernel, nn, self.d_F[f], self.d_Fform[f], self.d_W, d_lag, n, self.d_out[f])
            my_parallel_loop(sum_kernel, self.K, self.d_out[f], d_lag, nn, self.d_sums[f])
            if use_cuda:
                self.d_sums[f].copy_to_host(self.sums[f])
            for k in np.nonzero(lag >= 0)[0]:
                self.C[f][k, lag[k]] = self.sums[f][k] / nn


class EikonalCorrelatorsMLX:
    """
    Same as EikonalCorrelators on the Apple GPU (MY_NUMBA_TARGET="mlx", float32), vectorized over the start
    times. The stored fields and Wilson lines are kept in the frame of the jet: path k is indexed by its current
    position y = x0 + d, so all paths move together, one site along x per lattice time unit:
        Fform'(y) <- Fform'(y - 1),    W'(y) <- W'(y - 1) U_x(y - 1),
        C(tau_s, tau) = sum_y Re tr[ Fform'(y) (W'(y) F(y) W'(y)^dagger)^dagger ] / N^2.
    """

    def __init__(self, s, start_steps, n_lags):
        self.s = s
        self.n = s.n
        self.start_steps = np.asarray(start_steps, dtype=np.int64)
        self.K = len(self.start_steps)
        self.n_lags = n_lags
        self.tracked = np.zeros(0, dtype=np.int64)            # start indices k of the paths on the GPU, in order
        self.Fform = {f: None for f in FIELDS}                # (paths, n, n, [4 | 3, 3])
        self.W = None
        self.C = {f: np.full((self.K, n_lags), np.nan) for f in FIELDS}

    def measure(self, T):
        import mlx.core as mx
        import curraun.mlx_ops as ops
        from curraun.core import get_mlx
        m = get_mlx(self.s)
        F = {"E": ops.ez(m), "B": ops.bz(m)}

        if len(self.tracked):                                 # move the paths one site along x
            ux = mx.roll(m.u0[:, :, 0], 1, axis=0)            # U_x(y - 1)
            self.W = ops.qmul(mx.roll(self.W, 1, axis=1), ux[None])
            for f in FIELDS:
                self.Fform[f] = mx.roll(self.Fform[f], 1, axis=1)

        new = np.nonzero(self.start_steps == T)[0]
        if len(new):                                          # paths that start now
            unit = ops.unit((len(new), self.n, self.n))
            self.W = unit if self.W is None else mx.concatenate([self.W, unit], axis=0)
            for f in FIELDS:
                start = mx.broadcast_to(F[f][None], (len(new),) + F[f].shape)
                self.Fform[f] = start if self.Fform[f] is None else mx.concatenate([self.Fform[f], start], axis=0)
            self.tracked = np.concatenate([self.tracked, new])
        if not len(self.tracked):
            return

        lag = T - self.start_steps[self.tracked]
        sums = {f: mx.sum(ops.qdot(self.Fform[f], ops.act(self.W, F[f][None])), axis=(1, 2)) for f in FIELDS}
        mx.eval(self.W, *self.Fform.values(), *sums.values())
        for f in FIELDS:
            self.C[f][self.tracked, lag] = np.array(sums[f], dtype=np.float64) / self.n ** 2

        keep = lag < self.n_lags - 1                          # paths recorded long enough are dropped
        if not keep.all():
            idx = mx.array(np.nonzero(keep)[0])
            self.W = self.W[idx]
            for f in FIELDS:
                self.Fform[f] = self.Fform[f][idx]
            self.tracked = self.tracked[keep]


@myjit
def store_kernel(xi, E, B, Eform, Bform, W, k):
    su.store(Eform[k, xi], E[xi, 2])
    su.store(Bform[k, xi], B[xi, 2])
    su.store(W[k, xi], su.unit())


@myjit
def update_kernel(xi, u0, W, lag, n):
    # W(x0 -> x0 + d) = W(x0 -> x0 + d - 1) U_x(x0 + d - 1), the link at the current time
    for k in range(lag.shape[0]):
        d = lag[k]
        if d > 0:
            xs = l.shift(xi, 0, d - 1, n)
            su.store(W[k, xi], su.mul(W[k, xi], u0[xs, 0]))


@myjit
def corr_kernel(xi, F, Fform, W, lag, n, out):
    for k in range(lag.shape[0]):
        d = lag[k]
        if d >= 0:
            xs = l.shift(xi, 0, d, n)
            transported = l.act(W[k, xi], F[xs, 2])
            out[k, xi] = su.tr(su.mul(Fform[k, xi], su.dagger(transported)))


@myjit
def sum_kernel(k, out, lag, nn, sums):
    total = 0.0
    if lag[k] >= 0:
        for xi in range(nn):
            total += out[k, xi]
    sums[k] = total


# ---------------------------------------------------------------- parameters and events

def parameters(N=512, L=1.0, DTS=8, Qs=2.0, NS=50, UV=1000.0, factor=0.8, m_factor=0.1, tau_max=0.45):
    """MV parameters as in 'Electric field correlators along eikonal jet trajectory': g^2 mu = Qs / factor,
    running coupling at Qs, IR regulator m = m_factor g^2 mu. Lengths in fm, energies in GeV."""
    g2mu = Qs / factor
    G = np.pi * np.sqrt(1 / np.log(Qs / 0.2))
    MU = g2mu / G ** 2
    M = m_factor * G ** 2 * MU
    return dict(N=N, L=L, DTS=DTS, Qs=Qs, NS=NS, UV=UV, G=G, MU=MU, M=M, tau_max=tau_max)


def start_times(p, tau_s_max, stride=1):
    """Start times every `stride` lattice time units, from a up to tau_s_max (fm)."""
    a = p["L"] / p["N"]
    return np.arange(1, int(round(tau_s_max / a)) + 1, stride) * a


def simulate_event(p, starts_fm, seed=None, gauge_transform=None, progress=False):
    """One event. Returns tau_s [fm], u = tau - tau_s [fm], {"E": C_E, "B": C_B} with C[k, j] in GeV^4
    (NaN where tau_s + u > tau_max)."""
    import curraun.core as core
    import curraun.mv as mv
    import curraun.initial as initial
    initial.DEBUG = False

    N, L, DTS = p["N"], p["L"], p["DTS"]
    a = L / N
    E0 = N / L * HBARC
    s = core.Simulation(N, 1.0 / DTS, p["G"])
    if seed is not None:
        mv.set_seed(seed)
    va = mv.wilson(s, mu=p["MU"] / E0, m=p["M"] / E0, uv=p["UV"] / E0, num_sheets=p["NS"])
    vb = mv.wilson(s, mu=p["MU"] / E0, m=p["M"] / E0, uv=p["UV"] / E0, num_sheets=p["NS"])
    initial.init(s, va, vb)
    if gauge_transform is not None:
        gauge_transform(s)
    if use_cuda:
        s.copy_to_device()

    T_max = int(round(p["tau_max"] / a))
    T_s = np.array([max(int(round(t / a)), 1) for t in starts_fm])     # the fields are defined from tau = a
    corr = (EikonalCorrelatorsMLX if use_mlx else EikonalCorrelators)(s, T_s, T_max + 1)
    for step in range(T_max * DTS):
        core.evolve_leapfrog(s)
        if (step + 1) % DTS:                                            # once per lattice time unit
            continue
        T = (step + 1) // DTS
        corr.measure(T)
        if progress and T % 25 == 0:
            print(f"  tau = {T * a:.3f} fm", flush=True)

    units = E0 ** 4 / p["G"] ** 2
    return T_s * a, np.arange(T_max + 1) * a, {f: corr.C[f] * units for f in FIELDS}


def simulate_events(p, starts_fm, seeds, progress=True):
    """Average over events (one per seed). Returns tau_s, u, {"E": mean, "B": mean}, {"E": standard error, ...}."""
    runs = []
    for i, seed in enumerate(seeds):
        if progress:
            print(f"N = {p['N']}: event {i + 1} / {len(seeds)}", flush=True)
        tau_s, u, C = simulate_event(p, starts_fm, seed=seed)
        runs.append(C)
    mean = {f: np.mean([r[f] for r in runs], axis=0) for f in FIELDS}
    error = {f: (np.std([r[f] for r in runs], axis=0, ddof=1) / np.sqrt(len(runs)) if len(runs) > 1
                 else np.full_like(mean[f], np.nan)) for f in FIELDS}
    return tau_s, u, mean, error


def random_gauge_transform(seed):
    """A random time-independent gauge transformation of the whole state, SU(2) on the CPU (for checks)."""
    def transform(s):
        rng = np.random.default_rng(seed)
        n, nn = s.n, s.n ** 2
        g = rng.normal(size=(nn, 4))
        g /= np.linalg.norm(g, axis=1)[:, None]
        mul, dag = su.mul, su.dagger
        for x in range(nn):
            gx = g[x]
            for i in range(2):
                gy = g[l.shift(x, i, 1, n)]
                for u in (s.u0, s.u1):
                    u[x, i] = mul(mul(gx, u[x, i]), dag(gy))
                for P in (s.pt0, s.pt1):
                    P[x, i] = mul(mul(gx, P[x, i]), dag(gx))
            for A in (s.aeta0, s.aeta1, s.peta0, s.peta1):
                A[x] = mul(mul(gx, A[x]), dag(gx))
    return transform
