"""
SU(3) leapfrog evolution and energy density on the Apple GPU using MLX (float32).

Same as mlx_su2.py, but for SU(3): every group or algebra element is a complex 3x3 matrix (9 float2 per element
in the kernels, same layout as the CPU code: row major, element xi * 9 + 3 * row + column).
The fields are mx.arrays of dtype complex64 and shape (n, n, [2,] 3, 3). They are passed to the kernels as float32
views (the last axis then has length 6: re, im of each of the 3 columns).
"""
import mlx.core as mx

_HEADER = """
struct M { float2 a[9]; };

inline float2 cm(float2 x, float2 y) { return float2(x.x*y.x - x.y*y.y, x.x*y.y + x.y*y.x); }

inline M operator*(M p, M q) {
    M r;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            float2 s = float2(0.0f, 0.0f);
            for (int k = 0; k < 3; k++) s += cm(p.a[3*i + k], q.a[3*k + j]);
            r.a[3*i + j] = s;
        }
    return r;
}
inline M operator+(M p, M q) { M r; for (int i = 0; i < 9; i++) r.a[i] = p.a[i] + q.a[i]; return r; }
inline M operator-(M p, M q) { M r; for (int i = 0; i < 9; i++) r.a[i] = p.a[i] - q.a[i]; return r; }
inline M operator*(float f, M p) { M r; for (int i = 0; i < 9; i++) r.a[i] = f * p.a[i]; return r; }

inline M mdag(M p) {
    M r;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) r.a[3*i + j] = float2(p.a[3*j + i].x, -p.a[3*j + i].y);
    return r;
}
inline M munit() {
    M r;
    for (int i = 0; i < 9; i++) r.a[i] = float2(0.0f, 0.0f);
    r.a[0] = float2(1.0f, 0.0f); r.a[4] = float2(1.0f, 0.0f); r.a[8] = float2(1.0f, 0.0f);
    return r;
}
// anti-hermitian traceless part
inline M mah(M u) {
    M r = 0.5f * (u - mdag(u));
    float2 t = (r.a[0] + r.a[4] + r.a[8]) / 3.0f;
    r.a[0] -= t; r.a[4] -= t; r.a[8] -= t;
    return r;
}
// tr(a a^dagger)
inline float msq(M p) { float s = 0.0f; for (int i = 0; i < 9; i++) s += p.a[i].x*p.a[i].x + p.a[i].y*p.a[i].y; return s; }
// exponential by Taylor series
inline M mexp(M a) {
    M res = munit();
    M t = munit();
    for (int i = 1; i < 40; i++) {
        t = (1.0f / (float)i) * (t * a);
        res = res + t;
        if (msq(t) < 1e-14f) break;
    }
    return res;
}
inline M ld(const device float2* p, int idx) { M r; for (int k = 0; k < 9; k++) r.a[k] = p[idx*9 + k]; return r; }
inline void st(device float2* p, int idx, M v) { for (int k = 0; k < 9; k++) p[idx*9 + k] = v.a[k]; }
"""

_SOURCE = """
    uint xi = thread_position_in_grid.x;
    if (xi >= (uint)(N * N)) return;
    const int n = N;
    const float t = tt[0], dt = dtt[0], dth = 0.5f * dt;
    const int ix = xi / n, iy = xi % n;
    const device float2* U = (const device float2*)u0;
    const device float2* PT0 = (const device float2*)pt0;
    const device float2* A = (const device float2*)aeta0;
    const device float2* PE0 = (const device float2*)peta0;
    device float2* U1 = (device float2*)u1;
    device float2* PT1 = (device float2*)pt1;
    device float2* A1 = (device float2*)aeta1;
    device float2* PE1 = (device float2*)peta1;

    #define SITE(x, y) ((((x) + n) % n) * n + (((y) + n) % n))
    #define LINK(x, y, d) ld(U, SITE(x, y) * 2 + (d))
    #define AE(x, y) ld(A, SITE(x, y))

    const int ex[2] = {1, 0};
    const int ey[2] = {0, 1};
    M A0 = AE(ix, iy);
    M peta = ld(PE0, xi);
    for (int d = 0; d < 2; d++) {
        const int i = 1 - d;
        const int dx = ex[d], dy = ey[d], ix_ = ex[i], iy_ = ey[i];
        M Ud = LINK(ix, iy, d);
        M S = LINK(ix + dx, iy + dy, i) * mdag(LINK(ix + ix_, iy + iy_, d)) * mdag(LINK(ix, iy, i));
        S = S + mdag(LINK(ix + dx - ix_, iy + dy - iy_, i)) * mdag(LINK(ix - ix_, iy - iy_, d)) * LINK(ix - ix_, iy - iy_, i);
        M P = mah(Ud * S);
        M tp = Ud * AE(ix + dx, iy + dy) * mdag(Ud);
        M Um = LINK(ix - dx, iy - dy, d);
        M tm = mdag(Um) * AE(ix - dx, iy - dy) * Um;
        M cmm = tp * A0 - A0 * tp;
        M p1 = ld(PT0, xi * 2 + d) - (t * dt) * P + (dt / t) * cmm;
        st(PT1, xi * 2 + d, p1);
        peta = peta + (dt / t) * (tp + tm - 2.0f * A0);
        st(U1, xi * 2 + d, mexp((dt / (t + dth)) * p1) * Ud);
    }
    st(PE1, xi, peta);
    st(A1, xi, A0 + ((t + dth) * dt) * peta);
"""

_ENERGY_SOURCE = """
    uint xi = thread_position_in_grid.x;
    if (xi >= (uint)(N * N)) return;
    const int n = N;
    const float t = tt[0], dt = dtt[0], dth = 0.5f * dt;
    const int ix = xi / n, iy = xi % n;
    const device float2* U0 = (const device float2*)u0;
    const device float2* U1_ = (const device float2*)u1;
    const device float2* PT1 = (const device float2*)pt1;
    const device float2* A0_ = (const device float2*)aeta0;
    const device float2* A1_ = (const device float2*)aeta1;
    const device float2* PE1 = (const device float2*)peta1;
    #define SITE(x, y) ((((x) + n) % n) * n + (((y) + n) % n))
    const int ex[2] = {1, 0};
    const int ey[2] = {0, 1};

    float EL = msq(ld(PE1, xi)) * (t + dth);
    float ET = (msq(ld(PT1, xi * 2)) + msq(ld(PT1, xi * 2 + 1))) / (t + dth);
    M P0 = ld(U0, xi * 2) * ld(U0, SITE(ix + 1, iy) * 2 + 1) * mdag(ld(U0, SITE(ix, iy + 1) * 2)) * mdag(ld(U0, xi * 2 + 1));
    M P1 = ld(U1_, xi * 2) * ld(U1_, SITE(ix + 1, iy) * 2 + 1) * mdag(ld(U1_, SITE(ix, iy + 1) * 2)) * mdag(ld(U1_, xi * 2 + 1));
    float BL = 0.5f * (msq(mah(P0)) * t + msq(mah(P1)) * (t + dt));
    float BT = 0.0f;
    for (int d = 0; d < 2; d++) {
        int xs = SITE(ix + ex[d], iy + ey[d]);
        M Ud = ld(U0, xi * 2 + d);
        M b0 = Ud * ld(A0_, xs) * mdag(Ud) - ld(A0_, xi);
        M Ue = ld(U1_, xi * 2 + d);
        M b1 = Ue * ld(A1_, xs) * mdag(Ue) - ld(A1_, xi);
        BT += msq(b0) / 2.0f / t + msq(b1) / 2.0f / (t + dt);
    }
    out[xi * 4 + 0] = EL; out[xi * 4 + 1] = BL; out[xi * 4 + 2] = ET; out[xi * 4 + 3] = BT;
"""

_kernels = {}
_energy_kernels = {}


def _f(x):
    """complex64 (n, n, ..., 3, 3) -> float32 view (n, n, ..., 3, 6)"""
    return mx.view(x, mx.float32)


def _c(x):
    """float32 (n, n, ..., 3, 6) -> complex64 (n, n, ..., 3, 3)"""
    return mx.view(x, mx.complex64)


def evolve_metal(u0, pt0, aeta0, peta0, t, dt):
    n = u0.shape[0]
    if n not in _kernels:
        _kernels[n] = mx.fast.metal_kernel(
            name="curraun_su3_leapfrog", input_names=["u0", "pt0", "aeta0", "peta0", "tt", "dtt"],
            output_names=["u1", "pt1", "aeta1", "peta1"], source=_SOURCE, header=_HEADER)
    shapes = [u0.shape + (2,), pt0.shape + (2,), aeta0.shape + (2,), peta0.shape + (2,)]
    shapes = [s[:-3] + (3, 6) for s in shapes]
    outs = _kernels[n](
        inputs=[_f(u0), _f(pt0), _f(aeta0), _f(peta0), t.reshape(1), dt.reshape(1)], template=[("N", n)],
        grid=(n * n, 1, 1), threadgroup=(64, 1, 1),
        output_shapes=shapes, output_dtypes=[mx.float32] * 4)
    return tuple(_c(o) for o in outs)


def energy_metal(u0, u1, pt1, aeta0, aeta1, peta1, t, dt):
    n = u0.shape[0]
    if n not in _energy_kernels:
        _energy_kernels[n] = mx.fast.metal_kernel(
            name="curraun_su3_energy", input_names=["u0", "u1", "pt1", "aeta0", "aeta1", "peta1", "tt", "dtt"],
            output_names=["out"], source=_ENERGY_SOURCE, header=_HEADER)
    out = _energy_kernels[n](inputs=[_f(u0), _f(u1), _f(pt1), _f(aeta0), _f(aeta1), _f(peta1),
                                     t.reshape(1), dt.reshape(1)],
                             template=[("N", n)], grid=(n * n, 1, 1), threadgroup=(64, 1, 1),
                             output_shapes=[(n * n, 4)], output_dtypes=[mx.float32])[0]
    return mx.mean(out, axis=0)
