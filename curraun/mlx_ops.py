"""
SU(2) array operations on the Apple GPU using MLX (float32).

Used when MY_NUMBA_TARGET="mlx" for everything that has a CUDA version in the Numba code: the MV initial
conditions (Wilson lines), the initial fields, the energy momentum tensor, kappa, qhat and the correlators.
The (hot) time evolution and the energy density have hand written Metal kernels in mlx_su2.py.

Conventions are the same as in mlx_su2.py: group elements are 4-vectors (a0, a1, a2, a3) in the last axis,
lattice fields are indexed [ix, iy, (d,) component], with site index xi = n * ix + iy and d = 0 the x direction.
Everything here is written with array operations (no custom kernels), so each function works on the whole
lattice at once.
"""
import os
import mlx.core as mx
import numpy as np

SU3 = os.environ.get('GAUGE_GROUP', 'su2').lower() == 'su3'

"""
    SU(2) group & algebra (see su2.py): elements are 4-vectors (a0, a1, a2, a3) in the last axis
"""

if not SU3:
    def qmul(a, b):
        a0, a1, a2, a3 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
        b0, b1, b2, b3 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
        return mx.stack([a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
                         a1 * b0 + a0 * b1 + a3 * b2 - a2 * b3,
                         a2 * b0 - a3 * b1 + a0 * b2 + a1 * b3,
                         a3 * b0 + a2 * b1 - a1 * b2 + a0 * b3], axis=-1)

    _DAG = mx.array([1.0, -1.0, -1.0, -1.0])
    _AH = mx.array([0.0, 1.0, 1.0, 1.0])

    def qdag(a):
        return a * _DAG

    def qah(a):
        return a * _AH

    def qinv(a):
        return qdag(a) / mx.sum(a * a, axis=-1, keepdims=True)

    def qexp(a):
        norm = mx.sqrt(mx.sum(a[..., 1:] * a[..., 1:], axis=-1, keepdims=True))
        safe = mx.where(norm > 1e-18, norm, 1.0)
        f = mx.where(norm > 1e-18, mx.sin(safe) / safe, 0.0)
        c = mx.where(norm > 1e-18, mx.cos(safe), 1.0)
        return mx.concatenate([c, f * a[..., 1:]], axis=-1)

    def qsq(a):
        """tr(a a^dagger) for an algebra element a"""
        return 2.0 * mx.sum(a[..., 1:] * a[..., 1:], axis=-1)

    def qdot(a, b):
        """Re tr(a b^dagger)"""
        return 2.0 * mx.sum(a * b, axis=-1)

    def unit(shape):
        """unit element for every site of a lattice (or array of elements) of the given shape"""
        return mx.broadcast_to(mx.array([1.0, 0.0, 0.0, 0.0]), tuple(shape) + (4,))

    def zeros(shape):
        return mx.zeros(tuple(shape) + (4,))

    def algebra_element(f):
        """algebra element from the 3 color components f (..., 3), see su2.get_algebra_element"""
        return mx.concatenate([mx.zeros(f.shape[:-1] + (1,)), 0.5 * f], axis=-1)

    def to_mx(a, n):
        """numpy array (n * n, [2,] 4) -> mx array (n, n, [2,] 4), float32"""
        a = np.ascontiguousarray(a, dtype=np.float32)
        return mx.array(a.reshape((n, n) + a.shape[1:]))

    def from_mx(x, shape):
        return np.array(x).reshape(shape)

"""
    SU(3) group & algebra (see su3.py): elements are complex 3x3 matrices (complex64), shape (..., 3, 3)
"""

if SU3:
    def _mm(a, b):
        rows = []
        for i in range(3):
            cols = [a[..., i, 0] * b[..., 0, j] + a[..., i, 1] * b[..., 1, j] + a[..., i, 2] * b[..., 2, j]
                    for j in range(3)]
            rows.append(mx.stack(cols, axis=-1))
        return mx.stack(rows, axis=-2)

    qmul = mx.compile(_mm)   # explicit 3x3 product, much faster than a batched matmul for many small matrices

    _EYE = mx.array(np.eye(3, dtype=np.complex64))

    def qdag(a):
        return mx.conj(mx.swapaxes(a, -1, -2))

    def qah(u):
        a = 0.5 * (u - qdag(u))
        tr = a[..., 0, 0] + a[..., 1, 1] + a[..., 2, 2]
        return a - (tr / 3.0)[..., None, None] * _EYE

    def qexp(a, terms=14):
        """matrix exponential: Taylor series with scaling and squaring"""
        norm = float(mx.max(mx.sqrt(mx.sum(mx.real(a * mx.conj(a)), axis=(-2, -1)))))
        k = max(0, int(np.ceil(np.log2(max(norm, 1e-30) / 0.5))))
        a = a / float(2 ** k)
        res = t = mx.broadcast_to(_EYE, a.shape)
        for i in range(1, terms):
            t = qmul(t, a) / float(i)
            res = res + t
        for _ in range(k):
            res = qmul(res, res)
        return res

    def qsq(a):
        """tr(a a^dagger)"""
        return mx.sum(mx.real(a * mx.conj(a)), axis=(-2, -1))

    def qdot(a, b):
        """Re tr(a b^dagger)"""
        return mx.sum(mx.real(a * mx.conj(b)), axis=(-2, -1))

    def unit(shape):
        return mx.broadcast_to(_EYE, tuple(shape) + (3, 3))

    def zeros(shape):
        return mx.zeros(tuple(shape) + (3, 3), dtype=mx.complex64)

    def _gell_mann():
        s = 1 / np.sqrt(3)
        m = np.zeros((8, 3, 3), dtype=np.complex64)
        m[0][0, 1] = m[0][1, 0] = 1
        m[1][0, 1] = -1j; m[1][1, 0] = 1j
        m[2][0, 0] = 1; m[2][1, 1] = -1
        m[3][0, 2] = m[3][2, 0] = 1
        m[4][0, 2] = -1j; m[4][2, 0] = 1j
        m[5][1, 2] = m[5][2, 1] = 1
        m[6][1, 2] = -1j; m[6][2, 1] = 1j
        m[7][0, 0] = m[7][1, 1] = s; m[7][2, 2] = -2 * s
        return mx.array(m.reshape(8, 9))

    _LAMBDA = _gell_mann()

    def algebra_element(f):
        """algebra element i * lambda_a f_a / 2 from the 8 color components f (..., 8), see su3.get_algebra_element"""
        c = (0.5j * f.astype(mx.complex64).reshape(-1, 8)) @ _LAMBDA
        return c.reshape(f.shape[:-1] + (3, 3))

    def to_mx(a, n):
        """numpy array (n * n, [2,] 9), complex -> mx array (n, n, [2,] 3, 3), complex64"""
        a = np.ascontiguousarray(a, dtype=np.complex64)
        return mx.array(a.reshape((n, n) + a.shape[1:-1] + (3, 3)))

    def from_mx(x, shape):
        return np.array(x).reshape(shape)


def act(u, a):
    """adjoint action u a u^dagger"""
    return qmul(qmul(u, a), qdag(u))


"""
    Lattice (see lattice.py): 'shift(f, dx, dy)' returns the field g with g[x] = f[x + (dx, dy)]
"""

def shift(f, dx, dy=0):
    if dx == 0 and dy == 0:
        return f
    return mx.roll(f, (-dx, -dy), (0, 1))


def e(i, o=1):
    """offset of o steps in direction i"""
    return (o, 0) if i == 0 else (0, o)


def link(u, i, o):
    """get_link on the whole lattice: u_{x, i} for o > 0, u_{x - i, i}^dagger for o < 0"""
    if o > 0:
        return u[:, :, i]
    return qdag(shift(u[:, :, i], *e(i, o)))


def plaq(u, i, j, oi, oj):
    """general plaquette U_{x, oi*i, oj*j}, for all x"""
    x1 = e(i, oi)
    x3 = e(j, oj)
    x2 = (x1[0] + x3[0], x1[1] + x3[1])
    l0 = link(u, i, oi)
    l1 = shift(link(u, j, oj), *x1)
    l2 = shift(link(u, i, -oi), *x2)
    l3 = shift(link(u, j, -oj), *x3)
    return qmul(qmul(l0, l1), qmul(l2, l3))


def plaquettes(u):
    """staple sums for the equations of motion, for d = 0, 1; shape (n, n, 2, 4)"""
    res = []
    for d in range(2):
        i = 1 - d
        s1 = qmul(qmul(shift(u[:, :, i], *e(d)), qdag(shift(u[:, :, d], *e(i)))), qdag(u[:, :, i]))
        ci3 = (e(d)[0] + e(i, -1)[0], e(d)[1] + e(i, -1)[1])
        s2 = qmul(qmul(qdag(shift(u[:, :, i], *ci3)), qdag(shift(u[:, :, d], *e(i, -1)))),
                  shift(u[:, :, i], *e(i, -1)))
        res.append(qah(qmul(u[:, :, d], s1 + s2)))
    return mx.stack(res, axis=2)


def transport(f, u, i, o):
    """parallel transport of the scalar field f from x + o * e_i to x"""
    xs = e(i, o)
    if o > 0:
        return act(u[:, :, i], shift(f, *xs))
    return act(qdag(shift(u[:, :, i], *xs)), shift(f, *xs))


"""
    MV model: Wilson lines (mv.py)
"""

def wilson_sheet(field, kernel, n, w):
    """Poisson solve (FFT) of the color charges `field` (n, n, color components) and multiplication of the Wilson line `w`."""
    f = mx.fft.irfft2(mx.fft.rfft2(field, axes=(0, 1)) * kernel[:, :, None], s=(n, n), axes=(0, 1))
    return qmul(qexp(algebra_element(f)), w)


"""
    Initial conditions (initial.py)
"""

def _su3_initial_links(ua, ub, n):
    """SU(3): the links solve a non-linear equation (fixed point iteration with an 8x8 linear solve per link).
    This is done on the CPU (Numba, double precision) with the same code as the CPU version; it runs once."""
    from curraun.numba_target import my_parallel_loop
    from curraun.initial_su3 import init_kernel_2_su3_numba
    ua_np = np.array(ua).astype(np.complex128).reshape(n * n, 2, 9)
    ub_np = np.array(ub).astype(np.complex128).reshape(n * n, 2, 9)
    u0_np = np.zeros_like(ua_np)
    u1_np = np.zeros_like(ua_np)
    my_parallel_loop(init_kernel_2_su3_numba, n * n, u0_np, u1_np, ua_np, ub_np)
    return mx.array(u0_np.astype(np.complex64).reshape(n, n, 2, 3, 3))


def initial(w1, w2, u0_, pt1_, aeta0_, peta1_, n, dt):
    """Initial fields from the Wilson lines w1, w2 (n, n, [4 | 3, 3]). Returns u0, u1, pt1, aeta1, peta1."""
    dth = dt / 2.0

    # temporary transverse gauge links of each nucleus
    ua = mx.stack([qmul(w1, qdag(shift(w1, *e(d)))) for d in range(2)], axis=2)
    ub = mx.stack([qmul(w2, qdag(shift(w2, *e(d)))) for d in range(2)], axis=2)

    # transverse gauge links (longitudinal magnetic field)
    if SU3:
        u0 = _su3_initial_links(ua, ub, n)
    else:
        b1 = ua + ub
        u0 = qmul(b1, qinv(qdag(b1)))

    # pi field (longitudinal electric field)
    peta1 = zeros((n, n))
    for d in range(2):
        d1 = qdag(ub[:, :, d] - ua[:, :, d])
        b2 = qmul(u0[:, :, d], d1) - d1
        d2 = shift(ub[:, :, d], *e(d, -1)) - shift(ua[:, :, d], *e(d, -1))
        b3 = qmul(qdag(shift(u0[:, :, d], *e(d, -1))), d2) - d2
        peta1 = peta1 + qah(b2 + b3)
    peta1 = 0.5 * peta1

    # pt corrections at tau = dt / 2
    pt1 = pt1_ + (-dt ** 2 / 2.0) * plaquettes(u0)

    # transverse link variables and longitudinal gauge field update
    u1 = qmul(qexp(pt1 * (dt / dth)), u0)
    aeta1 = aeta0_ + peta1 * (dth * dt)
    return u0, u1, pt1, aeta1, peta1


"""
    Fields at the lattice site (energy momentum tensor, kappa, qhat)
"""

def efield(m, d):
    """correctly aligned (quadratically accurate) E_x (d = 0) or E_y (d = 1)"""
    xs = e(d, -1)
    ud = qdag(shift(m.u0[:, :, d], *xs))
    r = m.pt1[:, :, d] + m.pt0[:, :, d] + act(ud, shift(m.pt1[:, :, d], *xs)) + act(ud, shift(m.pt0[:, :, d], *xs))
    return r * (0.25 / m.t)


def ez(m):
    return 0.5 * (m.peta1 + m.peta0)


def bx(m):
    return (-0.5 / m.t) * (transport(m.aeta0, m.u0, 1, +1) - transport(m.aeta0, m.u0, 1, -1))


def by(m):
    return (0.5 / m.t) * (transport(m.aeta0, m.u0, 0, +1) - transport(m.aeta0, m.u0, 0, -1))


def bz(m):
    u = m.u0
    return 0.25 * (-qah(plaq(u, 0, 1, 1, 1)) + qah(plaq(u, 0, 1, 1, -1))
                   - qah(plaq(u, 1, 0, 1, -1)) + qah(plaq(u, 1, 0, -1, -1)))


def tmunu(m):
    """all 10 components of the energy momentum tensor, shape (n * n, 10), see tmunu.py"""
    tau = m.t
    Ex, Ey, Ez = efield(m, 0), efield(m, 1), ez(m)
    Bx, By, Bz = bx(m), by(m), bz(m)

    eEx, eEy, eEz = qdot(Ex, Ex), qdot(Ey, Ey), qdot(Ez, Ez)
    eBx, eBy, eBz = qdot(Bx, Bx), qdot(By, By), qdot(Bz, Bz)

    comp = [eEx + eEy + eEz + eBx + eBy + eBz,
            -eEx + eEy + eEz - eBx + eBy + eBz,
            +eEx - eEy + eEz + eBx - eBy + eBz,
            (eEx + eEy - eEz + eBx + eBy - eBz) * tau ** 2,
            2 * (-qdot(Ey, Bz) + qdot(Ez, By)),
            2 * (-qdot(Ez, Bx) + qdot(Ex, Bz)),
            2 * (-qdot(Ex, By) + qdot(Ey, Bx)) * tau,
            2 * (-qdot(Ex, Ey) - qdot(Bx, By)),
            2 * (-qdot(Ex, Ez) - qdot(Bx, Bz)) * tau,
            2 * (-qdot(Ey, Ez) - qdot(By, Bz)) * tau]
    n = m.n
    return mx.stack(comp, axis=-1).reshape(n * n, 10)


def kappa_f(m):
    """force on a resting particle, shape (n, n, 3, 4)"""
    return mx.stack([efield(m, 0), efield(m, 1), ez(m)], axis=2)


def qhat_f(m, t):
    """force on a light-like particle moving along x, shifted by t sites; shape (n, n, 3, 4)"""
    f = mx.stack([efield(m, 0), efield(m, 1) - bz(m), ez(m) + by(m)], axis=2)
    return shift(f, t, 0)


def qhat_update_v(m, v, t):
    return qmul(v, shift(m.u0[:, :, 0], t, 0))


def qhat_apply_v(f, v):
    return qah(act(v[:, :, None], f))


def p_perp(fi):
    """squared color momenta, shape (n, n, 3)"""
    return qsq(fi)


"""
    Correlators (correlators.py)
"""

def correlator(m, mode):
    """E_z or B_z correlation function along the x and y axes, normalized by 2 n^2"""
    n = m.n
    F = ez(m) if mode == 'Ez' else bz(m)
    ux = uy = unit((n, n))
    corr = []
    for r in range(n // 2):
        fx = act(ux, shift(F, r, 0))
        fy = act(uy, shift(F, 0, r))
        corr.append(mx.sum(qdot(F, fx) + qdot(F, fy)))
        ux = qmul(ux, shift(m.u0[:, :, 0], r, 0))
        uy = qmul(uy, shift(m.u0[:, :, 1], 0, r))
    return np.array(mx.stack(corr)) / (2 * n ** 2)


def wilson_correlator(v, n):
    """sum_{x, y} (|tr(v_x v_y^dagger)|^2 - 1) as a function of r = x - y, via FFT autocorrelation.
    SU(2): tr(v_x v_y^dagger)^2 = 4 sum_ij M_ij(x) M_ij(y) with M_ij = v_i v_j.
    SU(3): |tr(v_x v_y^dagger)|^2 = sum M_{ij,kl}(x) conj(M_{ij,kl}(y)) with M_{ij,kl} = v_ij conj(v_kl)."""
    if SU3:
        v = to_mx(np.asarray(v).reshape(n * n, 9), n).reshape(n, n, 9)
        c = 0.0
        for a in range(9):
            M = v[:, :, a:a + 1] * mx.conj(v)                      # (n, n, 9)
            F = mx.fft.fft2(M, axes=(0, 1))
            c = c + mx.sum(mx.real(mx.fft.ifft2(F * mx.conj(F), axes=(0, 1))), axis=-1)
        corr = c - n ** 2
        d_A = 8
    else:
        v = mx.array(np.asarray(v, dtype=np.float32).reshape(n, n, 4))
        M = (v[:, :, :, None] * v[:, :, None, :]).reshape(n, n, 16)
        F = mx.fft.fft2(M, axes=(0, 1))
        c = mx.fft.ifft2(F * mx.conj(F), axes=(0, 1)).real
        corr = 4.0 * mx.sum(c, axis=-1) - n ** 2
        d_A = 3
    return np.array(corr, dtype=np.float64) / (n ** 2 * d_A)
