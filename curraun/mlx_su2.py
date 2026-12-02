"""
SU(2) leapfrog evolution and energy density on the Apple GPU using MLX (float32).

Used when MY_NUMBA_TARGET="mlx" (see numba_target.py). The initial conditions are still
computed on the CPU (Numba); the evolved fields live on the GPU after the first call of
SimulationMLX. Apple GPUs have no float64, so everything here runs in single precision.

Fields are mx.arrays of shape (n, n, [2,] 4), indexed [ix, iy, d, component], with the same
convention as the CPU code (site index xi = n * ix + iy, d = 0 is the x direction).
The SU(2) element is stored as the 4-vector (a0, a1, a2, a3), see su2.py.
"""
import os
import mlx.core as mx
import numpy as np
import curraun.mlx_ops as ops

SU3 = ops.SU3
if SU3:
    from curraun.mlx_su3 import evolve_metal as _evolve_su3, energy_metal as _energy_su3

# Fused Metal kernel: one thread per lattice site does the whole leapfrog step.
_HEADER = """
inline float4 qmul(float4 a, float4 b) {
    return float4(a.x*b.x - a.y*b.y - a.z*b.z - a.w*b.w,
                  a.y*b.x + a.x*b.y + a.w*b.z - a.z*b.w,
                  a.z*b.x - a.w*b.y + a.x*b.z + a.y*b.w,
                  a.w*b.x + a.z*b.y - a.y*b.z + a.x*b.w);
}
inline float4 qdag(float4 a) { return float4(a.x, -a.y, -a.z, -a.w); }
inline float4 qah(float4 a) { return float4(0.0f, a.y, a.z, a.w); }
inline float4 qexp(float4 a) {
    float norm = sqrt(a.y*a.y + a.z*a.z + a.w*a.w);
    if (norm > 1e-18f) { float f = sin(norm) / norm; return float4(cos(norm), f*a.y, f*a.z, f*a.w); }
    return float4(1.0f, 0.0f, 0.0f, 0.0f);
}
"""

_SOURCE = """
    uint xi = thread_position_in_grid.x;
    if (xi >= (uint)(N * N)) return;
    const int n = N;
    const float t = tt[0], dt = dtt[0], dth = 0.5f * dt;
    const int ix = xi / n, iy = xi % n;
    const device float4* U = (const device float4*)u0;
    const device float4* PT0 = (const device float4*)pt0;
    const device float4* A = (const device float4*)aeta0;
    const device float4* PE0 = (const device float4*)peta0;
    device float4* U1 = (device float4*)u1;
    device float4* PT1 = (device float4*)pt1;
    device float4* A1 = (device float4*)aeta1;
    device float4* PE1 = (device float4*)peta1;

    #define SITE(x, y) ((((x) + n) % n) * n + (((y) + n) % n))
    #define LINK(x, y, d) U[SITE(x, y) * 2 + (d)]
    #define AE(x, y) A[SITE(x, y)]

    const int ex[2] = {1, 0};
    const int ey[2] = {0, 1};
    float4 A0 = AE(ix, iy);
    float4 Ud_[2];
    float4 peta = PE0[xi];
    for (int d = 0; d < 2; d++) {
        const int i = 1 - d;
        const int dx = ex[d], dy = ey[d], ix_ = ex[i], iy_ = ey[i];
        float4 Ud = LINK(ix, iy, d);
        float4 S = qmul(qmul(LINK(ix + dx, iy + dy, i), qdag(LINK(ix + ix_, iy + iy_, d))), qdag(LINK(ix, iy, i)));
        S += qmul(qmul(qdag(LINK(ix + dx - ix_, iy + dy - iy_, i)), qdag(LINK(ix - ix_, iy - iy_, d))), LINK(ix - ix_, iy - iy_, i));
        float4 P = qah(qmul(Ud, S));
        float4 tp = qmul(qmul(Ud, AE(ix + dx, iy + dy)), qdag(Ud));
        float4 Um = LINK(ix - dx, iy - dy, d);
        float4 tm = qmul(qmul(qdag(Um), AE(ix - dx, iy - dy)), Um);
        float4 cm = qmul(tp, A0) - qmul(A0, tp);
        float4 p1 = PT0[xi * 2 + d] - (t * dt) * P + (dt / t) * cm;
        PT1[xi * 2 + d] = p1;
        peta += (dt / t) * (tp + tm - 2.0f * A0);
        U1[xi * 2 + d] = qmul(qexp(p1 * (dt / (t + dth))), Ud);
    }
    PE1[xi] = peta;
    A1[xi] = A0 + peta * ((t + dth) * dt);
"""

_metal_kernels = {}

def _evolve_metal(u0, pt0, aeta0, peta0, t, dt):
    n = u0.shape[0]
    if n not in _metal_kernels:
        _metal_kernels[n] = mx.fast.metal_kernel(
            name="curraun_su2_leapfrog", input_names=["u0", "pt0", "aeta0", "peta0", "tt", "dtt"],
            output_names=["u1", "pt1", "aeta1", "peta1"], source=_SOURCE, header=_HEADER)
    u1, pt1, aeta1, peta1 = _metal_kernels[n](
        inputs=[u0, pt0, aeta0, peta0, t.reshape(1), dt.reshape(1)], template=[("N", n)],
        grid=(n * n, 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[u0.shape, pt0.shape, aeta0.shape, peta0.shape],
        output_dtypes=[mx.float32] * 4)
    return u1, pt1, aeta1, peta1


_ENERGY_SOURCE = """
    uint xi = thread_position_in_grid.x;
    if (xi >= (uint)(N * N)) return;
    const int n = N;
    const float t = tt[0], dt = dtt[0], dth = 0.5f * dt;
    const int ix = xi / n, iy = xi % n;
    const device float4* U0 = (const device float4*)u0;
    const device float4* U1_ = (const device float4*)u1;
    const device float4* PT1 = (const device float4*)pt1;
    const device float4* A0_ = (const device float4*)aeta0;
    const device float4* A1_ = (const device float4*)aeta1;
    const device float4* PE1 = (const device float4*)peta1;
    #define SITE(x, y) ((((x) + n) % n) * n + (((y) + n) % n))
    #define SQ(a) (2.0f * ((a).y*(a).y + (a).z*(a).z + (a).w*(a).w))
    const int ex[2] = {1, 0};
    const int ey[2] = {0, 1};

    float EL = SQ(PE1[xi]) * (t + dth);
    float ET = (SQ(PT1[xi * 2]) + SQ(PT1[xi * 2 + 1])) / (t + dth);
    float4 P0 = qmul(qmul(U0[xi * 2], U0[SITE(ix + 1, iy) * 2 + 1]), qmul(qdag(U0[SITE(ix, iy + 1) * 2]), qdag(U0[xi * 2 + 1])));
    float4 P1 = qmul(qmul(U1_[xi * 2], U1_[SITE(ix + 1, iy) * 2 + 1]), qmul(qdag(U1_[SITE(ix, iy + 1) * 2]), qdag(U1_[xi * 2 + 1])));
    P0 = qah(P0); P1 = qah(P1);
    float BL = 0.5f * (SQ(P0) * t + SQ(P1) * (t + dt));
    float BT = 0.0f;
    for (int d = 0; d < 2; d++) {
        int xs = SITE(ix + ex[d], iy + ey[d]);
        float4 Ud = U0[xi * 2 + d];
        float4 b0 = qmul(qmul(Ud, A0_[xs]), qdag(Ud)) - A0_[xi];
        float4 Ue = U1_[xi * 2 + d];
        float4 b1 = qmul(qmul(Ue, A1_[xs]), qdag(Ue)) - A1_[xi];
        BT += SQ(b0) / 2.0f / t + SQ(b1) / 2.0f / (t + dt);
    }
    out[xi * 4 + 0] = EL; out[xi * 4 + 1] = BL; out[xi * 4 + 2] = ET; out[xi * 4 + 3] = BT;
"""

_energy_kernels = {}

def _energy_metal(u0, u1, pt1, aeta0, aeta1, peta1, t, dt):
    n = u0.shape[0]
    if n not in _energy_kernels:
        _energy_kernels[n] = mx.fast.metal_kernel(
            name="curraun_su2_energy", input_names=["u0", "u1", "pt1", "aeta0", "aeta1", "peta1", "tt", "dtt"],
            output_names=["out"], source=_ENERGY_SOURCE, header=_HEADER)
    out = _energy_kernels[n](inputs=[u0, u1, pt1, aeta0, aeta1, peta1, t.reshape(1), dt.reshape(1)],
                             template=[("N", n)], grid=(n * n, 1, 1), threadgroup=(256, 1, 1),
                             output_shapes=[(n * n, 4)], output_dtypes=[mx.float32])[0]
    return mx.mean(out, axis=0)


class SimulationMLX:
    """GPU copy of an initialized (CPU) curraun Simulation `s`."""

    _NAMES = ['u0', 'u1', 'pt1', 'pt0', 'aeta0', 'aeta1', 'peta1', 'peta0']

    def __init__(self, s):
        self.n, self.g, self.dt, self.t = s.n, s.g, s.dt, s.t
        for name in self._NAMES:
            setattr(self, name, ops.to_mx(getattr(s, name), s.n))

    def evolve(self):
        # same time-level bookkeeping as core.evolve_leapfrog
        self.peta1, self.peta0 = self.peta0, self.peta1
        self.pt1, self.pt0 = self.pt0, self.pt1
        self.u1, self.u0 = self.u0, self.u1
        self.aeta1, self.aeta0 = self.aeta0, self.aeta1
        self.t += self.dt
        t, dt = mx.array(self.t, dtype=mx.float32), mx.array(self.dt, dtype=mx.float32)
        evolve = _evolve_su3 if SU3 else _evolve_metal
        self.u1, self.pt1, self.aeta1, self.peta1 = evolve(self.u0, self.pt0, self.aeta0, self.peta0, t, dt)
        mx.async_eval(self.u1, self.pt1, self.aeta1, self.peta1)  # keep the lazy graph short

    def energy(self):
        """Return (EL, BL, ET, BT) means, already divided by g^2."""
        t, dt = mx.array(self.t, dtype=mx.float32), mx.array(self.dt, dtype=mx.float32)
        energy = _energy_su3 if SU3 else _energy_metal
        m = np.array(energy(self.u0, self.u1, self.pt1, self.aeta0, self.aeta1, self.peta1, t, dt))
        return tuple(float(x) for x in m / self.g ** 2)

    def copy_to_host(self, s):
        """Write the GPU fields into the arrays of the CPU Simulation `s` (in place, in float64/float32 of `s`)."""
        for name in self._NAMES:
            getattr(s, name)[...] = ops.from_mx(getattr(self, name), getattr(s, name).shape)
        s.t = self.t
