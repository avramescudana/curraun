"""
Flux tubes from the eikonal field correlators C(tau_s, tau) of jet_correlators.py.

The procedure (`extract_tubes`), tube after tube:

  0. UV check (`uv_check_cutoff` with two lattice cutoffs, or `uv_check_excess` with one lattice): the
     first points of each correlator, u < u_UV, depend on the UV cutoff; they are left out of the fits.
     The first tube starts at the first start time tau_UV whose correlator (from u_UV on) does not.
  1. Tube n starts at tau_n (tau_1 = tau_UV) and uses the correlator that starts there, C(tau_n, tau),
     as a function of u = tau - tau_n (rows interpolated linearly between lattice start times).
  2. Fit (`fit_correlator`) over u_UV <= u <= fit_extent * (data exit point):  A e^{-u/lambda}  ("exp")
     or  A e^{-(u/sigma)^2}  ("gauss"). A, the fit at u = 0, is the start value without the UV part.
  3. The tube ends where the correlator has decayed by the fraction `decay` (the input):
        C(tau_n, tau_n + l_n) = (1 - decay) C(tau_n, tau_n),
     from the fit (method="fit") or from the lattice points (method="data"). Then tau_{n+1} = tau_n + l_n.
  4. E0^2 of the tube (`field`): "exit" the value where it ends, (1 - decay) C(tau_n, tau_n) (the convention
     of Table I, C/e for decay = 1 - 1/e); "mean" the mean over the tube; "start" C(tau_n, tau_n).

Units: any consistent set (the functions do not convert); jet_correlators gives tau, u in fm and C in GeV^4.
"""

from dataclasses import dataclass, field as dc_field
import numpy as np
from scipy.optimize import curve_fit

# ---------------------------------------------------------------- correlators

def correlator_at(tau_s, u, C, tau, error=None):
    """The correlator that starts at tau: the neighbouring lattice rows linearly interpolated, cut at the
    first point where either has no data. Returns u, c (and the error, if given)."""
    if not (tau_s[0] - 1e-12 <= tau <= tau_s[-1] + 1e-12):
        raise ValueError(f"no correlator starts at tau = {tau:.4f} (data: {tau_s[0]:.4f} to {tau_s[-1]:.4f})")
    k = int(np.clip(np.searchsorted(tau_s, tau, side="right") - 1, 0, len(tau_s) - 2))
    w = float(np.clip((tau - tau_s[k]) / (tau_s[k + 1] - tau_s[k]), 0.0, 1.0))
    c = (1 - w) * C[k] + w * C[k + 1]
    bad = np.nonzero(np.isnan(c))[0]
    n = bad[0] if len(bad) else len(c)
    if error is None:
        return u[:n], c[:n]
    e = (1 - w) * error[k] + w * error[k + 1]
    return u[:n], c[:n], e[:n]


def exit_point(u, c, decay, reference=None):
    """First u where c(u) <= (1 - decay) * reference (default c(0)), linearly interpolated; None if never."""
    threshold = (1 - decay) * (c[0] if reference is None else reference)
    below = np.nonzero(c <= threshold)[0]
    if len(below) == 0:
        return None
    j = below[0]
    if j == 0:
        return 0.0
    return u[j - 1] + (u[j] - u[j - 1]) * (c[j - 1] - threshold) / (c[j - 1] - c[j])

# ---------------------------------------------------------------- fits

def _exp(u, A, lam):
    return A * np.exp(-u / lam)


def _gauss(u, A, sigma):
    return A * np.exp(-(u / sigma) ** 2)


FIT_MODELS = {
    # model: (function, label, length where it has decayed by `decay`, d length / d scale)
    "exp":   (_exp,   r"A\,e^{-u/\lambda}",      lambda s, decay: s * np.log(1 / (1 - decay)),          lambda decay: np.log(1 / (1 - decay))),
    "gauss": (_gauss, r"A\,e^{-(u/\sigma)^2}",   lambda s, decay: s * np.sqrt(np.log(1 / (1 - decay))), lambda decay: np.sqrt(np.log(1 / (1 - decay)))),
}


@dataclass
class Fit:
    model: str
    A: float            # value at u = 0, correlator units
    scale: float        # lambda or sigma (length)
    A_err: float
    scale_err: float
    rms: float          # rms of (data - fit) over the window, divided by A
    u_min: float
    u_max: float

    def __call__(self, u):
        return FIT_MODELS[self.model][0](np.asarray(u), self.A, self.scale)

    def length(self, decay):
        return FIT_MODELS[self.model][2](self.scale, decay)

    def length_err(self, decay):
        return FIT_MODELS[self.model][3](decay) * self.scale_err


def fit_correlator(u, c, model, u_min, u_max, error=None):
    """Least-squares fit of the correlator over u_min <= u <= u_max (weighted by the error when it is finite)."""
    f = FIT_MODELS[model][0]
    sel = (u >= u_min - 1e-12) & (u <= u_max + 1e-12) & (c > 0)
    if sel.sum() < 3:
        raise ValueError(f"only {sel.sum()} points to fit between u = {u_min:.4f} and {u_max:.4f}")
    x, y = u[sel], c[sel]
    slope, intercept = np.polyfit(x, np.log(y), 1)                       # starting values
    lam0 = -1 / slope if slope < 0 else (x[-1] - x[0])
    p0 = [np.exp(intercept), lam0 if model == "exp" else lam0 * 1.5]
    sigma = None
    if error is not None and np.all(np.isfinite(error[sel])) and np.all(error[sel] > 0):
        sigma = error[sel]
    popt, pcov = curve_fit(f, x, y, p0=p0, sigma=sigma, absolute_sigma=sigma is not None, maxfev=20000)
    perr = np.sqrt(np.diag(pcov)) if np.all(np.isfinite(pcov)) else np.full(2, np.nan)
    rms = float(np.sqrt(np.mean((y - f(x, *popt)) ** 2)) / popt[0])
    return Fit(model, popt[0], popt[1], perr[0], perr[1], rms, x[0], x[-1])

# ---------------------------------------------------------------- 0. UV check

@dataclass
class UVCheck:
    tau_UV: float               # start of the first tube (length units)
    u_UV: float                 # the points of every correlator with u < u_UV depend on the UV cutoff (length units)
    tau_s: np.ndarray           # start times checked
    indicator: np.ndarray       # UV indicator: (start times, lags) for "cutoff", (start times,) for "excess"
    u: np.ndarray               # lags of the indicator ("cutoff")
    tolerance: float
    method: str
    ratio: np.ndarray = None    # C_coarse / C_fine - 1, (start times, lags) ("cutoff")
    line: np.ndarray = None     # the straight line fitted to it


def _first_passing(values, tolerance, confirm):
    passes = values <= tolerance
    for i in range(len(values)):
        if len(passes[i:i + confirm]) == confirm and passes[i:i + confirm].all():
            return i
    return None


def uv_check_cutoff(coarse, fine, tolerance=0.01, smooth_lags=(3, 12), confirm=2):
    """
    UV check with two lattice cutoffs (the same box): coarse, fine = (tau_s, u, C), start times of the
    coarse lattice on the fine grid too.

    For each start time, the ratio r(u) = C_coarse(tau_s, tau_s + u) / C_fine(tau_s, tau_s + u) - 1 is taken on
    the coarse grid. Different events (and the IR) change r slowly with u; the UV changes the first points.
    A straight line is fitted to r over the lags smooth_lags (in coarse lattice steps, free of UV) and
    extrapolated back; the UV indicator is the distance from it,
        delta(tau_s, u) = | r(u) - line(u) |.
      u_UV    the first lag from which delta <= tolerance at every start time: the points of each correlator
              with u < u_UV are left out of the fits (the start value is the fit extrapolated to u = 0);
      tau_UV  the first start time from which delta <= tolerance at every lag (from u_UV on) for `confirm`
              start times in a row: the start of the first tube.
    """
    ts_c, u_c, C_c = coarse
    ts_f, u_f, C_f = fine
    j0, j1 = smooth_lags
    ts = np.array([t for t in ts_c if ts_f[0] - 1e-9 <= t <= ts_f[-1] + 1e-9])
    R, Lin = [], []
    for t in ts:
        uc, cc = correlator_at(ts_c, u_c, C_c, t)
        uf, cf = correlator_at(ts_f, u_f, C_f, t)
        n = min(j1 + 1, len(uc), int(np.searchsorted(uc, uf[-1], side="right")))
        r = cc[:n] / np.interp(uc[:n], uf, cf) - 1
        k, b = np.polyfit(uc[j0:n], r[j0:n], 1)
        R.append(r); Lin.append(k * uc[:n] + b)
    n = min(len(r) for r in R)
    R, Lin = np.array([r[:n] for r in R]), np.array([x[:n] for x in Lin])
    delta = np.abs(R - Lin)
    lags = u_c[:n]
    ok_lag = np.nonzero([(delta[:, j:j0] <= tolerance).all() for j in range(j0 + 1)])[0]
    j_uv = int(ok_lag[0]) if len(ok_lag) else j0
    i = _first_passing(delta[:, j_uv:j0].max(axis=1) if j_uv < j0 else np.zeros(len(ts)), tolerance, confirm)
    if i is None:
        raise RuntimeError(f"no start time passes the UV check (tolerance {tolerance})")
    return UVCheck(ts[i], lags[j_uv], ts, delta, lags, tolerance, "cutoff", R, Lin)


def uv_check_excess(tau_s, u, C, tolerance=0.03, skip_points=2, fit_points=6, confirm=3, tau_s_max=None):
    """
    UV check with one lattice: UV modes make the first points of a correlator fall faster than the rest.
    For each start time, an exponential fitted to the `fit_points` points after the first `skip_points` ones
    is extrapolated back to u = 0:  excess = c(0) / A - 1  (about 1% once the UV part is gone: the slight
    curvature of the correlator). tau_UV is the first tau_s from which the excess stays <= tolerance for
    `confirm` start times in a row.
    """
    ts = [t for t in tau_s if tau_s_max is None or t <= tau_s_max]
    X = []
    for t in ts:
        uu, c = correlator_at(tau_s, u, C, t)
        sel = slice(skip_points, skip_points + fit_points)
        slope, intercept = np.polyfit(uu[sel], np.log(c[sel]), 1)
        X.append(c[0] / np.exp(intercept) - 1)
    X = np.array(X)
    i = _first_passing(X, tolerance, confirm)
    if i is None:
        raise RuntimeError(f"no start time passes the UV check (tolerance {tolerance}); smallest excess {np.nanmin(X):.3f}")
    return UVCheck(ts[i], skip_points * (u[1] - u[0]), np.array(ts), X, None, tolerance, "excess")

# ---------------------------------------------------------------- 1.-4. tube after tube

@dataclass
class Tube:
    start: float            # length
    l: float                # length
    E0: float               # sqrt of the correlator units
    l_err: float
    C_start: float          # C(tau_n, tau_n) from the lattice, correlator units
    fit: Fit
    l_data: float           # exit point from the lattice points (length units), for comparison
    u: np.ndarray = dc_field(repr=False)        # the correlator that starts at tau_n (for plots)
    c: np.ndarray = dc_field(repr=False)

    @property
    def end(self):
        return self.start + self.l


@dataclass
class Tubes:
    tubes: list
    decay: float
    method: str
    field: str
    fit_model: str
    tau_UV: float
    first_tube_from_zero: bool
    stop: str

    @property
    def l(self):
        """Lengths for the radiation code: the first tube from tau = 0 if first_tube_from_zero."""
        ls = np.array([t.l for t in self.tubes])
        if self.first_tube_from_zero and len(ls):
            ls[0] += self.tubes[0].start
        return ls

    @property
    def E0(self):
        return np.array([t.E0 for t in self.tubes])

    @property
    def edges(self):
        """Tube boundaries in tau (length units)."""
        first = 0.0 if self.first_tube_from_zero else self.tubes[0].start
        return np.concatenate([[first], [t.end for t in self.tubes]])


def tube_field(fit, c_start, l, decay, method, field):
    """E0 of a tube, see the module docstring."""
    reference = fit.A if method == "fit" else c_start
    if field == "exit":
        return np.sqrt((1 - decay) * reference)
    if field == "start":
        return np.sqrt(reference)
    if field == "mean":
        uu = np.linspace(0, l, 201)
        return np.sqrt(np.mean(fit(uu)) * reference / fit.A)
    raise ValueError(f"field must be 'exit', 'mean' or 'start', not {field!r}")


def extract_tubes(tau_s, u, C, decay, tau_first, error=None, fit_model="exp", method="fit", field="exit",
                  fit_skip_points=1, fit_extent=1.0, first_tube_from_zero=True, t_max=None, max_tubes=50):
    """
    The tubes, one after the other, from tau_first (the UV check) on.

    decay                 fraction of the correlator that has to decay to leave a correlation domain (0 < decay < 1)
    error                 standard error of C (several events): weights of the fits, error of l
    fit_model             "exp" or "gauss"
    method                "fit": l and E0 from the fit; "data": from the lattice points
    field                 how E0 is read off ("exit", "mean", "start")
    fit_skip_points       first lattice points of each correlator left out of the fit
    fit_extent            the fit runs up to fit_extent times the exit point of the lattice points
    first_tube_from_zero  the region before tau_first (UV) is added to the first tube, so the tubes start at tau = 0
    t_max, max_tubes      stop when a tube would end beyond t_max (length units), or after max_tubes tubes
    """
    if not 0 < decay < 1:
        raise ValueError(f"decay must be between 0 and 1, not {decay}")
    a = u[1] - u[0]
    tubes, tau = [], tau_first
    stop = f"max_tubes = {max_tubes} reached"
    while len(tubes) < max_tubes:
        if tau > tau_s[-1] + 1e-12:
            stop = f"no correlator starts at tau = {tau:.4f} (last start time {tau_s[-1]:.4f})"; break
        if error is None:
            uu, c = correlator_at(tau_s, u, C, tau); e = None
        else:
            uu, c, e = correlator_at(tau_s, u, C, tau, error)
        l_data = exit_point(uu, c, decay)
        if l_data is None:
            stop = f"the correlator starting at tau = {tau:.4f} does not decay by {100 * decay:.0f}% within the data"; break
        u_max = min(fit_extent * l_data, uu[-1])
        fit = fit_correlator(uu, c, fit_model, fit_skip_points * a, max(u_max, (fit_skip_points + 3) * a), e)
        if method == "fit":
            l, l_err = fit.length(decay), fit.length_err(decay)
        elif method == "data":
            l, l_err = l_data, np.nan
        else:
            raise ValueError(f"method must be 'fit' or 'data', not {method!r}")
        if t_max is not None and tau + l > t_max + 1e-12:
            stop = f"the next tube would end at {tau + l:.4f}, beyond t_max = {t_max}"; break
        tubes.append(Tube(tau, l, tube_field(fit, c[0], l, decay, method, field), l_err, c[0], fit, l_data, uu, c))
        tau += l
    return Tubes(tubes, decay, method, field, fit_model, tau_first, first_tube_from_zero, stop)


def table(result, name="E", units=("fm", "GeV2", "GeV4")):
    """The tubes as text; units: (length, field, correlator)."""
    L, F, C = (f"[{x}]" for x in units)
    w = max(7, len(L), len(F), len(C))
    rows = [f"{'n':>2} {'start':>{w}} {'end':>{w}} {'l':>{w}} {'±':>6} {'l data':>{w}} {name + '0':>{w}} {'A':>{w}} {'scale':>{w}} {'rms':>6}",
            f"{'':>2} {L:>{w}} {L:>{w}} {L:>{w}} {'':>6} {L:>{w}} {F:>{w}} {C:>{w}} {L:>{w}} {'':>6}"]
    for n, t in enumerate(result.tubes, 1):
        rows.append(f"{n:>2} {t.start:{w}.4f} {t.end:{w}.4f} {t.l:{w}.4f} {t.l_err:6.4f} {t.l_data:{w}.4f} {t.E0:{w}.3f} {t.fit.A:{w}.4f} {t.fit.scale:{w}.4f} {t.fit.rms:6.3f}")
    return "\n".join(rows)


def save(path, results, meta=None):
    """Save the tubes of several fields ({"E": Tubes, "B": Tubes}) to a CSV file (units as given in meta)."""
    with open(path, "w") as f:
        if meta:
            f.write("# " + ", ".join(f"{k}={v}" for k, v in meta.items()) + "\n")
        f.write("field,n,start,end,l,l_err,l_data,l_model,F0,A,scale,fit_model,rms,decay,method,E0_from\n")
        for name, r in results.items():
            for n, (t, l_model) in enumerate(zip(r.tubes, r.l), 1):
                f.write(f"{name},{n},{t.start},{t.end},{t.l},{t.l_err},{t.l_data},{l_model},{t.E0},{t.fit.A},{t.fit.scale},{r.fit_model},{t.fit.rms},{r.decay},{r.method},{r.field}\n")
    return path
