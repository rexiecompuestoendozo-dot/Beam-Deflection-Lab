"""Beam calculation core (SI units).

Conventions: loads positive downward, x measured from the left end,
sagging moment positive, deflection y positive upward (EI*y'' = M).
Cantilever = fixed at one end (x = 0 or x = L, see Beam.fixed_end), free at the other.
Two-support beams have support A at x = a and support B at x = b
(simply supported: a = 0, b = L; overhangs: 0 <= a < b <= L).
Each of A and B can be a pin, a roller or fixed. Under vertical loads a pin and a
roller behave identically; a fixed support also stops rotation (theta = 0), which
makes the beam statically indeterminate and is solved with compatibility equations.
"""
from dataclasses import dataclass, field

import numpy as np

SUPPORTS = ("simply_supported", "cantilever", "overhang_one", "overhang_both")
KINDS = ("pin", "roller", "fixed")
FIXED_ENDS = ("left", "right")

# Units used to write the worked solution. Each f* is the size of one unit in SI (m, N, Pa, m^4, m, rad).
# The app passes the units chosen by the person; these are the defaults.
SI_UNITS = dict(L="m", F="kN", E="GPa", I="cm⁴", D="mm", S="mrad",
                fL=1.0, fF=1e3, fE=1e9, fI=1e-8, fD=1e-3, fS=1e-3, EI=False)


@dataclass
class PointLoad:
    x_m: float
    force_N: float  # positive = downward


@dataclass
class UDL:
    start_m: float
    end_m: float
    intensity_N_per_m: float  # positive = downward


@dataclass
class TriangularLoad:
    start_m: float
    end_m: float
    start_intensity_N_per_m: float  # intensity at start_m (positive = downward)
    end_intensity_N_per_m: float    # intensity at end_m (positive = downward)


@dataclass
class MomentLoad:
    x_m: float
    moment_Nm: float  # positive = counter-clockwise on the beam (steps internal sagging moment by -moment_Nm)


@dataclass
class Beam:
    length_m: float
    E_Pa: float
    I_m4: float  # v1: constant EI
    support_type: str = "simply_supported"
    point_loads: list = field(default_factory=list)
    udls: list = field(default_factory=list)
    triangular_loads: list = field(default_factory=list)
    moment_loads: list = field(default_factory=list)
    supports: tuple = None  # (a, b) support positions in m; None -> (0, L)
    kinds: tuple = None  # ("pin", "roller", "fixed" ...) for A and B; None -> ("pin", "roller")
    fixed_end: str = "left"  # cantilever only: "left" (x = 0) or "right" (x = L)


def _ab(b: Beam):
    """Positions of supports A and B for two-support beams."""
    if b.support_type == "simply_supported" or b.supports is None:
        return 0.0, b.length_m
    return float(b.supports[0]), float(b.supports[1])


def _kinds(b: Beam):
    if b.support_type == "cantilever":
        return ("fixed",)
    return tuple(b.kinds) if b.kinds else ("pin", "roller")


def _fixed_right(b: Beam) -> bool:
    """True for a cantilever whose fixed end is at x = L."""
    return b.support_type == "cantilever" and b.fixed_end == "right"


def _sups(b: Beam):
    """List of (position, is_fixed) for every support."""
    if b.support_type == "cantilever":
        return [(b.length_m if _fixed_right(b) else 0.0, True)]
    a, c = _ab(b)
    ka, kb = _kinds(b)
    return [(a, ka == "fixed"), (c, kb == "fixed")]


def validate(b: Beam) -> None:
    errs = []
    if b.length_m <= 0:
        errs.append("Span must be greater than 0.")
    if b.E_Pa <= 0:
        errs.append("E must be greater than 0.")
    if b.I_m4 <= 0:
        errs.append("I must be greater than 0.")
    if b.support_type not in SUPPORTS:
        errs.append("Unsupported beam type.")
    elif b.length_m > 0:
        a, c = _ab(b)
        if b.support_type == "cantilever" and b.fixed_end not in FIXED_ENDS:
            errs.append("Cantilever: the fixed end must be left or right.")
        if b.support_type == "overhang_one" and not (a == 0 and 0 < c < b.length_m):
            errs.append("Overhang (one end): support B must satisfy 0 < B < L.")
        if b.support_type == "overhang_both" and not (0 < a < c < b.length_m):
            errs.append("Overhang (both ends): supports must satisfy 0 < A < B < L.")
        ks = _kinds(b)
        if len(ks) != (1 if b.support_type == "cantilever" else 2) or any(k not in KINDS for k in ks):
            errs.append("Each support must be a pin, a roller or fixed.")
    for p in b.point_loads:
        if not 0 <= p.x_m <= b.length_m:
            errs.append(f"Point load at {p.x_m} m must be between 0 and {b.length_m} m.")
    for u in b.udls:
        if not 0 <= u.start_m < u.end_m <= b.length_m:
            errs.append(f"UDL {u.start_m}-{u.end_m} m must lie inside the span and start before it ends.")
    for t in b.triangular_loads:
        if not 0 <= t.start_m < t.end_m <= b.length_m:
            errs.append(f"Triangular load {t.start_m}-{t.end_m} m must lie inside the span and start before it ends.")
    for m in b.moment_loads:
        if not 0 <= m.x_m <= b.length_m:
            errs.append(f"Moment load at {m.x_m} m must be between 0 and {b.length_m} m.")
    if not (b.point_loads or b.udls or b.triangular_loads or b.moment_loads):
        errs.append("Add at least one load.")
    if errs:
        raise ValueError(" ".join(errs))


def _pp(v, p):
    """Macaulay bracket <v>^p for a scalar."""
    return max(v, 0.0) ** p


def _tri_terms(t: TriangularLoad):
    """Total force, centroid x_bar, and Macaulay slope k for a linear load ramp."""
    Lt = t.end_m - t.start_m
    w1, w2 = t.start_intensity_N_per_m, t.end_intensity_N_per_m
    W = 0.5 * (w1 + w2) * Lt
    if abs(w1 + w2) > 1e-15:
        x_bar = t.start_m + Lt * (w1 + 2.0 * w2) / (3.0 * (w1 + w2))
    else:
        x_bar = 0.5 * (t.start_m + t.end_m)
    k = (w2 - w1) / Lt
    return W, x_bar, w1, w2, k


def _solve_reactions(b: Beam):
    """Support forces R_i (N, upward) and moment steps Mf_j (N*m) at the fixed supports.

    Unknowns: EI*y0, EI*theta0 (deflection and slope at x = 0) and the reactions.
    Equations: y = 0 at every support, theta = 0 at every fixed support, sum Fy = 0, sum M = 0.
    Mf_j is the jump in the bending moment at the fixed support (sagging positive).
    """
    sups = _sups(b)
    n = len(sups)
    fixed = [i for i, (_, f) in enumerate(sups) if f]
    k = len(fixed)
    pos = [p for p, _ in sups]
    N = 2 + n + k
    A, rhs = np.zeros((N, N)), np.zeros(N)

    tri_info = [_tri_terms(t) for t in b.triangular_loads]
    total = (sum(p.force_N for p in b.point_loads)
             + sum(u.intensity_N_per_m * (u.end_m - u.start_m) for u in b.udls)
             + sum(W for W, _, _, _, _ in tri_info))
    first = (sum(p.force_N * p.x_m for p in b.point_loads)
             + sum(u.intensity_N_per_m * (u.end_m - u.start_m) * (u.start_m + u.end_m) / 2 for u in b.udls)
             + sum(W * xb for W, xb, _, _, _ in tri_info)
             - sum(m.moment_Nm for m in b.moment_loads))

    for i, ai in enumerate(pos):  # deflection zero at every support
        A[i, 0], A[i, 1] = 1.0, ai
        for r, ar in enumerate(pos):
            A[i, 2 + r] = _pp(ai - ar, 3) / 6
        for j, fi in enumerate(fixed):
            A[i, 2 + n + j] = _pp(ai - pos[fi], 2) / 2
        tri_y = sum(
            (w1 * _pp(ai - t.start_m, 4) - w2 * _pp(ai - t.end_m, 4)) / 24.0
            + slope * (_pp(ai - t.start_m, 5) - _pp(ai - t.end_m, 5)) / 120.0
            for t, (_, _, w1, w2, slope) in zip(b.triangular_loads, tri_info)
        )
        mom_y = sum(-m.moment_Nm * _pp(ai - m.x_m, 2) / 2.0 for m in b.moment_loads)
        rhs[i] = (sum(p.force_N * _pp(ai - p.x_m, 3) / 6 for p in b.point_loads)
                  + sum(u.intensity_N_per_m * (_pp(ai - u.start_m, 4) - _pp(ai - u.end_m, 4)) / 24 for u in b.udls)
                  + tri_y + mom_y)

    for j, fi in enumerate(fixed):  # slope zero at every fixed support
        row, pf = n + j, pos[fi]
        A[row, 1] = 1.0
        for r, ar in enumerate(pos):
            A[row, 2 + r] = _pp(pf - ar, 2) / 2
        for m, fm in enumerate(fixed):
            A[row, 2 + n + m] = _pp(pf - pos[fm], 1)
        tri_th = sum(
            (w1 * _pp(pf - t.start_m, 3) - w2 * _pp(pf - t.end_m, 3)) / 6.0
            + slope * (_pp(pf - t.start_m, 4) - _pp(pf - t.end_m, 4)) / 24.0
            for t, (_, _, w1, w2, slope) in zip(b.triangular_loads, tri_info)
        )
        mom_th = sum(-m.moment_Nm * _pp(pf - m.x_m, 1) for m in b.moment_loads)
        rhs[row] = (sum(p.force_N * _pp(pf - p.x_m, 2) / 2 for p in b.point_loads)
                    + sum(u.intensity_N_per_m * (_pp(pf - u.start_m, 3) - _pp(pf - u.end_m, 3)) / 6 for u in b.udls)
                    + tri_th + mom_th)

    A[n + k, 2:2 + n] = 1.0  # sum Fy = 0
    rhs[n + k] = total
    A[n + k + 1, 2:2 + n] = pos  # sum M about x = 0 = 0
    A[n + k + 1, 2 + n:] = -1.0
    rhs[n + k + 1] = first
    sol = np.linalg.solve(A, rhs)
    return sol[2:2 + n], sol[2 + n:]


def reactions(b: Beam) -> dict:
    """R_A_N, R_B_N in N; M_A_Nm / M_B_Nm in N*m for fixed supports (counter-clockwise on the beam,
    which is hogging for a fixed left end)."""
    R, Mf = _solve_reactions(b)
    sups = _sups(b)
    labels = "AB"
    out = {f"R_{labels[i]}_N": float(R[i]) for i in range(len(sups))}
    j = 0
    for i, (_, f) in enumerate(sups):
        if f:
            out[f"M_{labels[i]}_Nm"] = float(-Mf[j])
            j += 1
    return out


def bending_moment(b: Beam, x: np.ndarray) -> np.ndarray:
    R, Mf = _solve_reactions(b)
    sups = _sups(b)
    M = np.zeros_like(x)
    for (p, _), r in zip(sups, R):
        M += r * np.clip(x - p, 0, None)
    for (p, _), mf in zip([s for s in sups if s[1]], Mf):
        on = (x >= p) if p < b.length_m - 1e-12 else (x > p)  # no step at a fixed right end
        M += mf * on
    for p in b.point_loads:
        M -= p.force_N * np.clip(x - p.x_m, 0, None)
    for u in b.udls:
        length = np.clip(x, u.start_m, u.end_m) - u.start_m
        M -= u.intensity_N_per_m * length * (x - u.start_m - length / 2)
    for t in b.triangular_loads:
        Lt = t.end_m - t.start_m
        w1, w2 = t.start_intensity_N_per_m, t.end_intensity_N_per_m
        d = np.clip(x, t.start_m, t.end_m) - t.start_m
        wx = w1 + (w2 - w1) * (d / Lt)
        area = 0.5 * (w1 + wx) * d
        denom = w1 + wx
        arm_in_seg = np.where(
            np.abs(denom) > 1e-15,
            d * (2.0 * w1 + wx) / (3.0 * np.where(np.abs(denom) > 1e-15, denom, 1.0)),
            0.5 * d,
        )
        lever = (x - (t.start_m + d)) + arm_in_seg
        M -= area * lever
    for m in b.moment_loads:
        on = (x >= m.x_m) if m.x_m < b.length_m - 1e-12 else (x > m.x_m)
        M -= m.moment_Nm * on
    return M


def _cum(f, x):
    """Cumulative trapezoid integral of f from x[0]."""
    return np.concatenate(([0.0], np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(x))))


def double_integration(b, x, m):
    """EI y'' = M -> integrate twice, solve C1, C2 from the support conditions."""
    theta = _cum(m, x)
    y = _cum(theta, x)
    if b.support_type == "cantilever":
        if _fixed_right(b):  # theta(L) = 0 and y(L) = 0
            c1 = -theta[-1]
            c2 = -(y[-1] + c1 * x[-1])
            return y + c1 * x + c2, theta + c1
        return y, theta  # y(0) = 0, theta(0) = 0
    a, c = _ab(b)
    ya, yb = np.interp([a, c], x, y)
    c1 = -(yb - ya) / (c - a)
    c2 = -ya - c1 * a
    return y + c1 * x + c2, theta + c1


def _tangent_dev(x, m, a):
    """Deviation of every point from the tangent at x = a, and slope change measured from a."""
    th = _cum(m, x)
    y0 = _cum(th, x)
    ya, tha = np.interp(a, x, y0), np.interp(a, x, th)
    return y0 - ya - tha * (x - a), th - tha


def moment_area(b, x, m):
    """Theorem 1: slope change = area of M/EI. Theorem 2: tangential deviation = area * lever arm."""
    if b.support_type == "cantilever":  # tangent at the fixed end is horizontal
        return _tangent_dev(x, m, b.length_m if _fixed_right(b) else 0.0)
    a, c = _ab(b)
    dev, dth = _tangent_dev(x, m, a)
    t_ba = np.interp(c, x, dev)
    theta_a = -t_ba / (c - a)
    return theta_a * (x - a) + dev, theta_a + dth


def conjugate_beam(b, x, m):
    """Load a conjugate beam with M/EI: slope = conjugate shear, deflection = conjugate moment."""
    if b.support_type == "cantilever":
        shear = _cum(m, x)
        if _fixed_right(b):  # real fixed end at x = L is free in the conjugate beam: V' = M' = 0 there
            shear = shear - shear[-1]
            mom = _cum(shear, x)
            return mom - mom[-1], shear
        return _cum(shear, x), shear  # fixed end becomes free, free end becomes fixed
    a, c = _ab(b)
    v0 = _cum(m, x)  # conjugate shear / moment with both zero at x = 0
    m0 = _cum(v0, x)
    m0a, m0b = np.interp([a, c], x, m0)
    s0 = -(m0b - m0a) / (c - a)  # conjugate shear at x = 0 so that M'(a) = M'(b) = 0 (hinges)
    y0 = -m0a - s0 * a  # conjugate moment at x = 0 (non-zero when there is a left overhang)
    return y0 + s0 * x + m0, s0 + v0


METHODS = {
    "double_integration": double_integration,
    "moment_area": moment_area,
    "conjugate_beam": conjugate_beam,
}


def _solve(b, method, n):
    if method not in METHODS:
        raise ValueError("Unsupported method.")
    x = np.linspace(0, b.length_m, n)
    m = bending_moment(b, x) / (b.E_Pa * b.I_m4)
    y, theta = METHODS[method](b, x, m)
    return x, y, theta


def values_at(b: Beam, method: str, xs, n: int = 2001) -> list:
    """Deflection (downward +), slope, moment and shear at the requested positions.

    The positions are added to the calculation grid, so the values are exact grid values
    and not interpolated.
    """
    validate(b)
    xs = [float(v) for v in xs]
    if any(not 0 <= v <= b.length_m for v in xs):
        raise ValueError(f"Every point must lie between 0 and {b.length_m:g} m.")
    if method not in METHODS:
        raise ValueError("Unsupported method.")
    grid = np.unique(np.concatenate((np.linspace(0, b.length_m, n), xs)))
    M = bending_moment(b, grid)
    y, th = METHODS[method](b, grid, M / (b.E_Pa * b.I_m4))
    V = shear_force(b, grid)
    out = []
    for v in xs:
        i = int(np.searchsorted(grid, v))
        z = lambda q: 0.0 if abs(q) < 1e-9 else float(q)  # no "-0.0000"
        out.append({"x_m": v, "deflection_mm": z(-y[i] * 1e3), "slope_mrad": z(th[i] * 1e3),
                    "moment_kNm": z(M[i] / 1e3), "shear_kN": z(V[i] / 1e3)})
    return out


def agreement(b: Beam, n: int = 2001) -> float:
    """Largest difference between the three methods, as % of peak deflection."""
    ys = [_solve(b, k, n)[1] for k in METHODS]
    peak = max(np.max(np.abs(ys[0])), 1e-30)
    return float(max(np.max(np.abs(a - c)) for a in ys for c in ys) / peak * 100)


def analyze(b: Beam, method: str = "double_integration", n: int = 2001, out: int = 401, units: dict = None) -> dict:
    """Full analysis. The numbers are always SI (kN, mm, mrad); `units` only changes the worked steps."""
    validate(b)
    x, y, theta = _solve(b, method, n)
    M = bending_moment(b, x)
    i = int(np.argmax(np.abs(y)))
    k = np.linspace(0, n - 1, out).astype(int)
    r = reactions(b)
    V = shear_force(b, x)
    ex = critical_points(x, y, theta, M, V)
    return {
        "method": method,
        "max_deflection_mm": float(-y[i] * 1e3),  # downward positive
        "max_deflection_at_m": float(x[i]),
        "max_moment_kNm": float(M[np.argmax(np.abs(M))] / 1e3),
        "reactions": {key: float(v / 1e3) for key, v in r.items()},  # kN or kN*m
        "agreement_pct": agreement(b, n),
        "x": x[k].tolist(),
        "deflection_mm": (-y[k] * 1e3).tolist(),
        "slope_mrad": (theta[k] * 1e3).tolist(),
        "moment_kNm": (M[k] / 1e3).tolist(),
        "shear_kN": (V[k] / 1e3).tolist(),
        "extremes": ex,
        "steps": method_steps(b, method, x, y, theta, M, ex, units),
    }


# ---------------------------------------------------------------------------
# Output module: critical points, formula steps with the actual numbers, validation
# ---------------------------------------------------------------------------
def _clean(a):
    return np.where(np.abs(a) < 1e-9 * max(float(np.max(np.abs(a))), 1e-30), 0.0, a)


def critical_points(x, y, theta, M, V=None) -> dict:
    """Maximum and minimum of deflection (downward positive), slope and moment, with locations."""
    out = {}
    items = [("deflection_mm", -y * 1e3), ("slope_mrad", theta * 1e3), ("moment_kNm", M / 1e3)]
    if V is not None:
        items.append(("shear_kN", V / 1e3))
    for key, a in items:
        a = _clean(a)
        i, j = int(np.argmax(a)), int(np.argmin(a))
        out[key] = {"max": {"value": float(a[i]), "at_m": float(x[i])},
                    "min": {"value": float(a[j]), "at_m": float(x[j])}}
    return out


def _sg(c, body):
    return f"{'+' if c >= 0 else '−'} {abs(c):.3f}{body}"


def _moment_text(b, U=None):
    U = {**SI_UNITS, **(U or {})}
    fF, fL = U["fF"], U["fL"]
    R, Mf = _solve_reactions(b)
    sups = _sups(b)
    terms = []
    for (p, _), r in zip(sups, R):
        if _fixed_right(b):  # the wall is at x = L, so its reaction adds nothing inside the span
            continue
        terms.append((r / fF, "x" if p == 0 else f"⟨x − {p / fL:.3f}⟩"))
    for (p, _), mf in zip([s for s in sups if s[1]], Mf):
        if p < b.length_m - 1e-12:  # a fixed right end adds no step inside the span
            terms.append((mf / (fF * fL), "" if p == 0 else f"⟨x − {p / fL:.3f}⟩⁰"))
    for p in b.point_loads:
        terms.append((-p.force_N / fF, f"⟨x − {p.x_m / fL:.3f}⟩"))
    for u in b.udls:
        w = u.intensity_N_per_m / fF * fL  # force per length unit
        terms.append((-w / 2, f"⟨x − {u.start_m / fL:.3f}⟩²"))
        if u.end_m < b.length_m:
            terms.append((w / 2, f"⟨x − {u.end_m / fL:.3f}⟩²"))
    for t in b.triangular_loads:
        w1 = t.start_intensity_N_per_m / fF * fL
        w2 = t.end_intensity_N_per_m / fF * fL
        Lt_u = (t.end_m - t.start_m) / fL
        slope = (w2 - w1) / Lt_u
        if abs(w1) > 1e-12:
            terms.append((-w1 / 2, f"⟨x − {t.start_m / fL:.3f}⟩²"))
        if abs(slope) > 1e-12:
            terms.append((-slope / 6, f"⟨x − {t.start_m / fL:.3f}⟩³"))
        if t.end_m < b.length_m:
            if abs(w2) > 1e-12:
                terms.append((w2 / 2, f"⟨x − {t.end_m / fL:.3f}⟩²"))
            if abs(slope) > 1e-12:
                terms.append((slope / 6, f"⟨x − {t.end_m / fL:.3f}⟩³"))
    for m in b.moment_loads:
        if m.x_m < b.length_m - 1e-12:
            terms.append((-m.moment_Nm / (fF * fL), "" if m.x_m == 0 else f"⟨x − {m.x_m / fL:.3f}⟩⁰"))
    if not terms:
        terms.append((0.0, ""))
    parts = [f"{terms[0][0]:.3f}{terms[0][1]}"] + [_sg(c, body) for c, body in terms[1:]]
    return ("M(x) = " + " ".join(parts) +
            f"   ({U['F']}·{U['L']}, x in {U['L']}, ⟨ ⟩ = 0 until the bracket turns positive, ⟨ ⟩⁰ = a step)")


def method_steps(b, method, x, y, th, M, ex, U=None) -> list:
    """Worked solution: each step has a title and lines holding the formula and its numbers.

    U holds the display units (see SI_UNITS). With U["EI"] true, the beam was solved with
    EI = 1 force·length², so every deflection and slope below is really EI·δ and EI·θ."""
    U = {**SI_UNITS, **(U or {})}
    FL, LL, ei = U["F"], U["L"], bool(U.get("EI"))
    fF, fL = U["fF"], U["fL"]
    f_len = lambda v: v / fL
    f_frc = lambda v: v / fF
    f_mom = lambda v: v / (fF * fL)
    f_dsp = lambda v: v / U["fD"]
    f_slp = lambda v: v / U["fS"]
    eiu = fF * fL ** 2  # one force·length² unit in N·m²
    pe = "EI·" if ei else ""
    dsym = "EIδ" if ei else "δ"
    L, cant = b.length_m, b.support_type == "cantilever"
    fr = _fixed_right(b)
    a, c = _ab(b)
    sups, kinds = _sups(b), _kinds(b)
    has_fixed = any(f for _, f in sups)
    EIv = b.E_Pa * b.I_m4 / eiu  # EI in force·length²
    r = reactions(b)
    W = (r["R_A_N"] + r.get("R_B_N", 0.0)) / fF
    m = M / (b.E_Pa * b.I_m4)
    slope_t = lambda v: f"{f_slp(v):.4f} {U['S']}"
    cant_desc = (f"cantilever, fixed at x = L = {f_len(L):g} {LL}, free end at x = 0" if fr
                 else "cantilever, fixed at x = 0")
    desc = {"simply_supported": "simply supported, supports at x = 0 and x = L",
            "cantilever": cant_desc,
            "overhang_one": f"overhang one end: A at x = 0, B at x = {f_len(c):g} {LL}, "
                            f"overhang {f_len(L - c):g} {LL}",
            "overhang_both": f"overhang both ends: A at x = {f_len(a):g} {LL}, B at x = {f_len(c):g} {LL}, "
                             f"overhangs {f_len(a):g} {LL} and {f_len(L - c):g} {LL}"}[b.support_type]
    if ei:
        given = [f"L = {f_len(L):g} {LL}",
                 f"EI is constant and unknown: the beam is solved with EI = 1 {FL}·{LL}², "
                 f"so deflections are EI·δ in {FL}·{LL}³ and slopes are EI·θ in {FL}·{LL}²",
                 "Beam: " + desc]
    else:
        given = [f"L = {f_len(L):g} {LL},  E = {b.E_Pa / U['fE']:g} {U['E']},  I = {b.I_m4 / U['fI']:g} {U['I']}",
                 f"EI = E·I = {EIv:,.2f} {FL}·{LL}²", "Beam: " + desc]
    if not cant:
        given.append(f"Supports: A = {kinds[0]} at x = {f_len(a):g} {LL},  B = {kinds[1]} at x = {f_len(c):g} {LL}")
    steps = [{"title": "Given", "lines": given}]
    if cant and fr:
        eq = ["ΣFy = 0  →  R_A = ΣW", f"R_A = {f_frc(r['R_A_N']):.3f} {FL}",
              "ΣM about the wall (x = L) = 0  →  M_A = −[Σ(P·d) + Σ(W_dist·d̄) + ΣM_0]  "
              "(d = distance from the wall)",
              f"M_A = {f_mom(r['M_A_Nm']):.3f} {FL}·{LL} (counter-clockwise on the beam; "
              "negative = clockwise, hogging)"]
    elif cant:
        eq = ["ΣFy = 0  →  R_A = ΣW", f"R_A = {f_frc(r['R_A_N']):.3f} {FL}",
              "ΣM = 0  →  M_A = Σ(P·d) + Σ(W_dist·x̄) − ΣM_0",
              f"M_A = {f_mom(r['M_A_Nm']):.3f} {FL}·{LL} (hogging)"]
    elif has_fixed:
        unk = ["R_A", "R_B"] + [f"M_{n}" for n, (_, f) in zip("AB", sups) if f]
        eq = ["Statically indeterminate: a fixed support also stops rotation",
              "Unknowns: " + ", ".join(unk),
              "Equations: ΣFy = 0, ΣM = 0, y = 0 at every support, θ = 0 at every fixed support",
              "(the y and θ conditions come from the deflection equation and are solved together with it)"]
        eq += [f"R_{n} = {f_frc(r['R_' + n + '_N']):.3f} {FL}" for n in "AB"]
        eq += [f"M_{n} = {f_mom(r['M_' + n + '_Nm']):.3f} {FL}·{LL} (counter-clockwise on the beam)"
               for n, (_, f) in zip("AB", sups) if f]
    else:
        eq = [f"ΣM about A = 0  →  R_B = [Σ(P·d) + Σ(W_dist·d̄) − ΣM_0] / (B − A),  B − A = {f_len(c - a):.3f} {LL}",
              "(d = distance of each load resultant from A, negative on a left overhang)",
              f"R_B = {f_frc(r['R_B_N']):.3f} {FL}",
              "ΣFy = 0  →  R_A = ΣW − R_B",
              f"R_A = {W:.3f} − {f_frc(r['R_B_N']):.3f} = {f_frc(r['R_A_N']):.3f} {FL}"]
    steps.append({"title": "Equilibrium: support reactions",
                  "lines": [f"ΣW (total vertical load) = {W:.3f} {FL}"] + eq})
    steps.append({"title": "Bending moment function", "lines": [
        _moment_text(b, U), f"|M|max = {f_mom(max(abs(M))):.3f} {FL}·{LL}"]})

    if method == "double_integration":
        if cant and not fr:
            bc = ["Fixed end: θ(0) = 0 and y(0) = 0  →  C₁ = 0, C₂ = 0"]
        else:
            if cant:
                bc = [f"Fixed end at x = {f_len(L):g}: θ({f_len(L):g}) = 0 and y({f_len(L):g}) = 0"]
            else:
                bc = [f"Support A at x = {f_len(a):g}: y({f_len(a):g}) = 0",
                      f"Support B at x = {f_len(c):g}: y({f_len(c):g}) = 0"]
                if has_fixed:
                    bc.append("Fixed support: θ = 0 there (already satisfied by the reactions found above)")
            bc += ["Solve the two equations for C₁ and C₂",
                   f"C₁ = {th[0] * EIv:.4f} {FL}·{LL}²,  C₂ = {f_len(y[0]) * EIv:.4f} {FL}·{LL}³"]
        steps.append({"title": "Method: double integration", "lines": [
            "EI·y'' = M(x)", "EI·θ(x) = ∫M(x) dx + C₁", "EI·y(x) = ∫∫M(x) dx dx + C₁·x + C₂"] + bc})
    elif method == "moment_area":
        if cant and fr:
            dev, _ = _tangent_dev(x, m, L)
            tail = ["Tangent at the fixed end B (x = L) is horizontal  →  θ_B = 0",
                    f"Theorem 1: θ_B − θ_A = area of the M/EI diagram from 0 to L, with θ_B = 0, "
                    f"so {pe}θ_A = {slope_t(th[0])}",
                    "Theorem 2 (moment about the free end A): t_A/B = ∫(M/EI)(x − x_A) dx = Σ(area × x̄_A)",
                    f"{pe}t_A/B = {f_dsp(dev[0]):.4f} {U['D']}  (negative = below the tangent, y positive upward)"]
        elif cant:
            dev, _ = _tangent_dev(x, m, 0.0)
            tail = ["Tangent at the fixed end A is horizontal  →  θ_A = 0",
                    f"Theorem 1: {pe}θ_B/A = area of the M/EI diagram from 0 to L = {slope_t(th[-1])}",
                    "Theorem 2 (moment about the free end B): t_B/A = ∫(M/EI)(x_B − x) dx = Σ(area × x̄_B)",
                    f"{pe}t_B/A = {f_dsp(dev[-1]):.4f} {U['D']}  (negative = below the tangent, y positive upward)"]
        else:
            dev, _ = _tangent_dev(x, m, a)
            t = float(np.interp(c, x, dev))
            th_a = float(np.interp(a, x, th))
            area = float(np.interp(c, x, th) - th_a)
            tail = [f"Theorem 1: {pe}θ_B/A = area of the M/EI diagram from A to B = {slope_t(area)}",
                    "Theorem 2 (moment of the M/EI area about B): "
                    "t_B/A = ∫(M/EI)(x_B − x) dx = Σ(area × x̄_B)",
                    f"{pe}t_B/A = {f_dsp(t):.4f} {U['D']}",
                    "Tangent at A: |θ_A| = t_B/A / (B − A)  (the tangent at A slopes down to the right "
                    "for a sagging beam, so θ_A is negative)",
                    f"{pe}θ_A = {slope_t(th_a)}"]
            i = int(np.argmax(np.abs(y)))
            xm = float(x[i])
            peak_th = max(float(np.max(np.abs(th))), 1e-30)
            if 0 < i < len(x) - 1 and abs(th[i]) <= 1e-2 * peak_th and a <= xm <= c:
                k = i if th[i] * th[i + 1] <= 0 else i - 1
                if th[k] != th[k + 1]:
                    xm = float(x[k] - th[k] * (x[k + 1] - x[k]) / (th[k + 1] - th[k]))
                keep = (x >= a) & (x < xm)
                xs = np.append(x[keep], xm)
                ms = np.append(m[keep], np.interp(xm, x, m))
                lever = xs - a
                t_am = float(np.sum((ms[1:] * lever[1:] + ms[:-1] * lever[:-1]) / 2 * np.diff(xs)))
                tail += ["Maximum deflection is where the slope is zero:  θ_M = 0",
                         "θ_M/A = area of M/EI from A to M = |θ_A|  →  solve for x_M",
                         f"x_M = {f_len(xm):.4f} {LL}",
                         "Theorem 2 (moment of the M/EI area from A to M about A): "
                         "t_A/M = ∫(M/EI)(x − x_A) dx = Σ(area × x̄_A)",
                         f"{dsym}_max = {pe}t_A/M = {f_dsp(t_am):.4f} {U['D']}"]
            else:
                tail += ["The largest deflection is at an overhang tip, where the slope is not zero, "
                         "so it comes from the tangent deviations at the supports (see Results)"]
            tail += ["Deflection of a point C between the supports: "
                     "Δ_C = (x_C − x_A)/(B − A) · t_B/A − t_C/A"]
        steps.append({"title": "Method: moment-area", "lines": tail})
    else:
        if cant and fr:
            tail = ["Conjugate fixed support is at x = 0, conjugate free end at x = L",
                    f"{pe}θ_tip = V'(0) = {slope_t(th[0])}",
                    f"{pe}y_tip = M'(0) = {f_dsp(y[0]):.4f} {U['D']}  (y is positive upward)"]
        elif cant:
            tail = ["Conjugate fixed support is at x = L, conjugate free end at x = 0",
                    f"{pe}θ_tip = V'(L) = ∫(M/EI) dx = {slope_t(th[-1])}",
                    f"{pe}y_tip = M'(L) = {f_dsp(y[-1]):.4f} {U['D']}  (y is positive upward)"]
        else:
            th_a, th_b = float(np.interp(a, x, th)), float(np.interp(c, x, th))
            tail = [f"Supports A and B: M'({f_len(a):g}) = 0 and M'({f_len(c):g}) = 0",
                    "Solve the two equilibrium equations for V'(0) and M'(0)",
                    f"{pe}θ_A = V'({f_len(a):g}) = {slope_t(th_a)}",
                    f"{pe}θ_B = V'({f_len(c):g}) = {slope_t(th_b)}"]
            if has_fixed:
                tail.insert(1, "A fixed support becomes a free end in the conjugate beam (V' = M' = 0 there)")
        steps.append({"title": "Method: conjugate beam", "lines": [
            "Conjugate beam: same length, loaded with w' = M/EI",
            "Supports change: end pin → pin, end roller → roller, interior support → hinge, "
            "fixed → free, free → fixed",
            "θ(x) = conjugate shear V'(x),  y(x) = conjugate moment M'(x)"] + tail})

    dm, dn = ex["deflection_mm"]["max"], ex["deflection_mm"]["min"]
    steps.append({"title": "Results", "lines": [
        f"Deflection is reported positive downward: {dsym} = −y (negative {dsym} means upward)",
        f"{dsym}_max = {f_dsp(dm['value'] * 1e-3):.4f} {U['D']} at x = {f_len(dm['at_m']):.3f} {LL}",
        f"{dsym}_min = {f_dsp(dn['value'] * 1e-3):.4f} {U['D']} at x = {f_len(dn['at_m']):.3f} {LL}",
        f"{'EIθ' if ei else 'θ'} at x = 0: {slope_t(th[0])},   "
        f"{'EIθ' if ei else 'θ'} at x = L: {slope_t(th[-1])}"]})
    return steps


def validation_table(n: int = 2001) -> list:
    """Compare all three methods with textbook closed-form maximum deflections across support types."""
    L, E, I, P, w, M0 = 6.0, 200e9, 8e-5, 10e3, 5e3, 15e3
    EI = E * I
    l1, c1 = 4.0, 2.0
    l2, c2 = 3.0, 1.5
    u_tri = np.sqrt(1.0 - np.sqrt(8.0 / 15.0))
    ss_tri_exact = w * L**4 / (360.0 * EI) * u_tri * (7.0 - 10.0 * u_tri**2 + 3.0 * u_tri**4)
    u_prop = 1.0 - np.sqrt(0.2)
    prop_tri_exact = w * L**4 / (120.0 * EI) * u_prop**2 * (4.0 - 8.0 * u_prop + 5.0 * u_prop**2 - u_prop**3)
    u_fix = (np.sqrt(105.0) - 5.0) / 10.0
    fix_tri_exact = w * L**4 / (120.0 * EI) * u_fix**2 * (1.0 - u_fix)**2 * (2.0 + u_fix)
    cases = [
        ("Simply supported (pin+roller), central point load", "δmax = PL³ / 48EI", "simply_supported",
         [PointLoad(L / 2, P)], [], [], [], None, ("pin", "roller"), P * L ** 3 / (48 * EI)),
        ("Simply supported (pin+roller), full UDL", "δmax = 5wL⁴ / 384EI", "simply_supported",
         [], [UDL(0, L, w)], [], [], None, ("pin", "roller"), 5 * w * L ** 4 / (384 * EI)),
        ("Simply supported (pin+roller), triangular (0 → w)", "δmax = 0.006522·wL⁴ / EI", "simply_supported",
         [], [], [TriangularLoad(0, L, 0.0, w)], [], None, ("pin", "roller"), ss_tri_exact),
        ("Simply supported (pin+roller), end moment at B", "δmax = M₀L² / 9√3EI", "simply_supported",
         [], [], [], [MomentLoad(L, M0)], None, ("pin", "roller"), M0 * L ** 2 / (9 * np.sqrt(3) * EI)),
        ("Propped cantilever (fixed+roller), triangular (w → 0)", "δmax = 0.004766·wL⁴ / EI", "simply_supported",
         [], [], [TriangularLoad(0, L, w, 0.0)], [], None, ("fixed", "roller"), prop_tri_exact),
        ("Fixed-fixed (fixed+fixed), central point load", "δmax = PL³ / 192EI", "simply_supported",
         [PointLoad(L / 2, P)], [], [], [], None, ("fixed", "fixed"), P * L ** 3 / (192 * EI)),
        ("Fixed-fixed (fixed+fixed), full triangular (0 → w)", "δmax = 0.001309·wL⁴ / EI", "simply_supported",
         [], [], [TriangularLoad(0, L, 0.0, w)], [], None, ("fixed", "fixed"), fix_tri_exact),
        ("Cantilever (fixed left), end point load", "δmax = PL³ / 3EI", "cantilever",
         [PointLoad(L, P)], [], [], [], None, ("fixed",), P * L ** 3 / (3 * EI)),
        ("Cantilever (fixed left), full UDL", "δmax = wL⁴ / 8EI", "cantilever",
         [], [UDL(0, L, w)], [], [], None, ("fixed",), w * L ** 4 / (8 * EI)),
        ("Cantilever (fixed left), triangular (w at fixed end)", "δmax = wL⁴ / 30EI", "cantilever",
         [], [], [TriangularLoad(0, L, w, 0.0)], [], None, ("fixed",), w * L ** 4 / (30 * EI)),
        ("Cantilever (fixed left), triangular (0 at fixed end)", "δmax = 11wL⁴ / 120EI", "cantilever",
         [], [], [TriangularLoad(0, L, 0.0, w)], [], None, ("fixed",), 11 * w * L ** 4 / (120 * EI)),
        ("Cantilever (fixed left), end moment load (clockwise)", "δmax = M₀L² / 2EI", "cantilever",
         [], [], [], [MomentLoad(L, -M0)], None, ("fixed",), M0 * L ** 2 / (2 * EI)),
        ("Cantilever (fixed right), end point load", "δmax = PL³ / 3EI", "cantilever_right",
         [PointLoad(0, P)], [], [], [], None, ("fixed",), P * L ** 3 / (3 * EI)),
        ("Cantilever (fixed right), full UDL", "δmax = wL⁴ / 8EI", "cantilever_right",
         [], [UDL(0, L, w)], [], [], None, ("fixed",), w * L ** 4 / (8 * EI)),
        ("Overhang one end, tip load (l = 4 m, c = 2 m)", "δtip = Pc²(l + c) / 3EI", "overhang_one",
         [PointLoad(L, P)], [], [], [], (0.0, l1), ("pin", "roller"), P * c1 ** 2 * (l1 + c1) / (3 * EI)),
        ("Overhang both ends, tip loads (l = 3 m, c = 1.5 m)", "δtip = Pc²(3l + 2c) / 6EI", "overhang_both",
         [PointLoad(0, P), PointLoad(L, P)], [], [], [], (c2, c2 + l2), ("pin", "roller"),
         P * c2 ** 2 * (3 * l2 + 2 * c2) / (6 * EI)),
    ]
    rows = []
    for name, formula, sup, pl, ud, tr, ml, pos, kds, exact in cases:
        fe = "right" if sup == "cantilever_right" else "left"
        sup = "cantilever" if fe == "right" else sup
        for method in METHODS:
            got = analyze(Beam(L, E, I, sup, pl, ud, tr, ml, pos, kds, fixed_end=fe), method, n)["max_deflection_mm"]
            theory_r = round(exact * 1e3, 4)
            computed_r = round(got, 4)
            err = 0.0 if theory_r == computed_r else abs(computed_r - theory_r) / abs(theory_r) * 100
            rows.append({"case": name, "formula": formula, "method": method, "theory_mm": theory_r,
                         "computed_mm": computed_r, "error_pct": err})
    return rows


def shear_force(b, x):
    """Shear force V(x) in N (positive = upward on the left of the section)."""
    R, _ = _solve_reactions(b)
    V = np.zeros_like(x)
    for (p, _), r in zip(_sups(b), R):
        V = V + r * (x >= p)
    for p in b.point_loads:
        V -= p.force_N * (x >= p.x_m)
    for u in b.udls:
        V -= u.intensity_N_per_m * (np.clip(x, u.start_m, u.end_m) - u.start_m)
    for t in b.triangular_loads:
        Lt = t.end_m - t.start_m
        w1, w2 = t.start_intensity_N_per_m, t.end_intensity_N_per_m
        d = np.clip(x, t.start_m, t.end_m) - t.start_m
        wx = w1 + (w2 - w1) * (d / Lt)
        V -= 0.5 * (w1 + wx) * d
    return V
