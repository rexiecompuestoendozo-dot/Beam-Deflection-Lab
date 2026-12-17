"""Beam Deflection Lab: interface written entirely in Python (Streamlit + Plotly)."""
import io
import textwrap
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from matplotlib.backends.backend_pdf import PdfPages
from plotly.subplots import make_subplots

from beam_core import (UDL, Beam, MomentLoad, PointLoad, TriangularLoad, analyze, validate,
                       values_at)

NAVY, TEAL, AMBER, PAPER = "#0F2A43", "#1FB5A8", "#F5A623", "#F4F7FA"
MATERIALS = {"Steel": 200.0, "Concrete": 30.0, "Timber": 11.0, "Aluminium": 69.0, "Custom": 200.0}  # GPa
SUPPORTS = {"Simply supported": "simply_supported",
            "Cantilever": "cantilever",
            "Overhang (one end)": "overhang_one",
            "Overhang (both ends)": "overhang_both"}
SUPPORT_KINDS = ["Pin", "Roller", "Fixed"]
FIXED_ENDS = ["Left", "Right"]  # cantilever: which end is fixed
METHODS = {"Double integration": "double_integration", "Moment-area": "moment_area",
           "Conjugate beam": "conjugate_beam"}
THEORY = {
    "double_integration": [r"EI\,\frac{d^2y}{dx^2}=M(x)", r"EI\,\theta(x)=\int M\,dx+C_1",
                           r"EI\,y(x)=\iint M\,dx\,dx+C_1x+C_2"],
    "moment_area": [r"\text{Theorem 1:}\quad \theta_{B/A}=\int_A^B\frac{M}{EI}\,dx=\text{Area}_{M/EI}\,(A\to B)",
                    r"\text{Theorem 2:}\quad t_{B/A}=\int_A^B\frac{M}{EI}\,\bar{x}_B\,dx=\text{Area}_{M/EI}\cdot\bar{x}_B",
                    r"\text{Pin/roller supports A and B:}\quad \theta_A=\frac{t_{B/A}}{L}",
                    r"\text{Maximum deflection where }\theta_M=0:\quad \theta_{M/A}=\theta_A,\quad "
                    r"\delta_{max}=t_{A/M}=\text{Area}_{M/EI}\,(A\to M)\cdot\bar{x}_A",
                    r"\Delta_C=\frac{x_C}{L}\,t_{B/A}-t_{C/A}"],
    "conjugate_beam": [r"w'=\frac{M}{EI}", r"\theta(x)=V'(x)", r"y(x)=M'(x)"],
}
RGBA = lambda h, a: f"rgba({int(h[1:3], 16)},{int(h[3:5], 16)},{int(h[5:7], 16)},{a})"
PURPLE = "#8E44AD"
MOMENT_DIRS = ["Counter-clockwise ↺", "Clockwise ↻"]

# ---------------------------------------------------------------------------------------------
# Units. The solver always works in SI; everything the person types or reads is converted here.
# Each table gives the size of one unit in SI (m, N, Pa, m^4, m, rad).
# ---------------------------------------------------------------------------------------------
LEN = {"m": 1.0, "mm": 1e-3, "cm": 1e-2, "ft": 0.3048, "in": 0.0254}
FORCE = {"N": 1.0, "kN": 1e3, "lbf": 4.4482216152605, "kip": 4448.2216152605}
YOUNG = {"GPa": 1e9, "MPa": 1e6, "psi": 6894.757293168, "ksi": 6894757.293168}
INERTIA = {"cm⁴": 1e-8, "mm⁴": 1e-12, "m⁴": 1.0, "in⁴": 0.0254 ** 4}
DEFL = {"mm": 1e-3, "cm": 1e-2, "m": 1.0, "in": 0.0254}
SLOPE = {"mrad": 1e-3, "rad": 1.0, "deg": np.pi / 180}
STEP_L = {"m": 0.5, "mm": 100.0, "cm": 10.0, "ft": 1.0, "in": 6.0}
STEP_F = {"N": 100.0, "kN": 0.5, "lbf": 100.0, "kip": 0.5}
STEP_E = {"GPa": 1.0, "MPa": 1000.0, "psi": 100000.0, "ksi": 100.0}
STEP_I = {"cm⁴": 100.0, "mm⁴": 1e6, "m⁴": 1e-5, "in⁴": 50.0}
UKEYS = ("u_len", "u_force", "u_E", "u_I", "u_defl", "u_slope")
PRESETS = {"SI (m, kN)": ("m", "kN", "GPa", "cm⁴", "mm", "mrad"),
           "SI (mm, N)": ("mm", "N", "MPa", "mm⁴", "mm", "mrad"),
           "US (ft, kip)": ("ft", "kip", "ksi", "in⁴", "in", "mrad")}
FMT3 = "%.3f"  # every typed number is shown with 3 decimals (second moment I keeps %g, it can be very small)


def make_units(ul, uf, ue, ui, ud, us):
    return dict(L=ul, F=uf, E=ue, I=ui, D=ud, S=us, M=f"{uf}·{ul}", W=f"{uf}/{ul}",
                fL=LEN[ul], fF=FORCE[uf], fE=YOUNG[ue], fI=INERTIA[ui], fD=DEFL[ud], fS=SLOPE[us])


def factors(U):
    """Multipliers from the solver's output units (m, kN, kN·m, mm, mrad) to the chosen display units."""
    return dict(x=1 / U["fL"], F=1e3 / U["fF"], M=1e3 / (U["fF"] * U["fL"]), D=1e-3 / U["fD"], S=1e-3 / U["fS"])


KEY_FACTOR = {"shear_kN": "F", "moment_kNm": "M", "slope_mrad": "S", "deflection_mm": "D"}


def convert(d, U):
    """Copy of an analysis result with every number expressed in the display units."""
    k = factors(U)
    out = dict(d)
    out["x"] = [v * k["x"] for v in d["x"]]
    for key, f in KEY_FACTOR.items():
        out[key] = [v * k[f] for v in d[key]]
    out["extremes"] = {key: {m: {"value": e["value"] * k[KEY_FACTOR[key]], "at_m": e["at_m"] * k["x"]}
                             for m, e in ex.items()} for key, ex in d["extremes"].items()}
    out["reactions"] = {key: v * (k["F"] if key.startswith("R_") else k["M"]) for key, v in d["reactions"].items()}
    return out


def convert_point(p, U):
    k = factors(U)
    return dict(x_m=p["x_m"] * k["x"], deflection_mm=p["deflection_mm"] * k["D"], slope_mrad=p["slope_mrad"] * k["S"],
                moment_kNm=p["moment_kNm"] * k["M"], shear_kN=p["shear_kN"] * k["F"])


def panels(U):
    # the dictionary keys keep their SI names; the values stored under them are in the display units
    sy, dy = ("EIθ", "EIδ") if U.get("EI") else ("θ", "δ")
    return [("shear_kN", f"Shear force V ({U['F']})", AMBER, False),
            ("moment_kNm", f"Bending moment M ({U['M']})", NAVY, True),
            ("slope_mrad", f"Slope {sy} ({U['S']})", TEAL, False),
            ("deflection_mm", f"Deflection {dy} ({U['D']}, downward +)", TEAL, True)]


def fmt(v, nd=5):
    """Number with about nd significant digits, whatever the unit."""
    a = abs(v)
    if a < 1e-12:
        return "0"
    if a >= 1e9 or a < 1e-3:
        return f"{v:.{nd - 1}e}"
    return f"{v:,.{max(nd - 1 - int(np.floor(np.log10(a))), 0)}f}"


r9 = lambda v: float(f"{v:.9g}")  # removes float noise so that unit changes never look like input changes
r3 = lambda v: round(float(v), 3)  # typed values are kept to 3 decimals

METHOD_HELP = {
    "Double integration": "Integrate M/EI twice and solve the constants from the supports.",
    "Moment-area": "Theorem 1: change in slope = area of the M/EI diagram. "
                   "Theorem 2: tangent deviation = moment of that area about the point.",
    "Conjugate beam": "Load an imaginary beam with M/EI: shear is the slope, moment is the deflection.",
}


def new_id():
    st.session_state.nid += 1
    return st.session_state.nid


def init_defaults():
    ss = st.session_state
    ss.support, ss.span, ss.I = "Simply supported", 6.0, 8000.0
    ss.pl = [dict(id=new_id(), x=3.0, f=10.0)]
    ss.ud = []
    ss.tr = []
    ss.ml = []  # concentrated moments
    ss.kinds, ss.sel = ["pin", "roller"], 0
    ss.qp = [dict(id=new_id(), x=6.0)]  # points where deflection and slope are wanted
    ss.units_prev = dict(L="m", F="kN", E="GPa", I="cm⁴")


def set_preset(name):
    for key, v in zip(UKEYS, PRESETS[name]):
        st.session_state[key] = v


def rescale(old, new):
    """The units changed: keep every typed value physically the same by converting its number.
    Converted values are rounded to 3 decimals (second moment I keeps 9 significant digits, it can be tiny)."""
    ss = st.session_state
    fl, ff = LEN[old["L"]] / LEN[new["L"]], FORCE[old["F"]] / FORCE[new["F"]]
    fe, fi = YOUNG[old["E"]] / YOUNG[new["E"]], INERTIA[old["I"]] / INERTIA[new["I"]]

    def mul(key, f, sig=False):
        if key in ss:
            v = ss[key] * f
            ss[key] = r9(v) if sig else r3(v)

    for key in ("span", "ob", "sa", "sb"):
        mul(key, fl)
    mul("I", fi, True)
    for m in MATERIALS:
        mul(f"E_{m}", fe)
    for kind, spec in (("pl", {"x": fl, "f": ff}),
                       ("ud", {"s": fl, "e": fl, "w": ff / fl}),
                       ("tr", {"s": fl, "e": fl, "w": ff / fl}),
                       ("ml", {"x": fl, "m": ff * fl})):
        for row in ss[kind]:
            for k, f in spec.items():
                row[k] = r3(row[k] * f)
                mul(f"{kind}_{k}_{row['id']}", f)
    for row in ss.qp:
        row["x"] = r3(row["x"] * fl)
        mul(f"qp_x_{row['id']}", fl)


def add_load(kind):
    ss = st.session_state
    L = ss.get("span", 6.0)
    fu, lu = FORCE[ss.get("u_force", "kN")], LEN[ss.get("u_len", "m")]
    if kind == "pl":
        row = dict(x=r3(L / 2), f=r3(10e3 / fu))
    elif kind == "ud":
        row = dict(s=0.0, e=r3(L), w=r3(5e3 / fu * lu))
    elif kind == "tr":
        row = dict(s=0.0, e=r3(L), w=r3(5e3 / fu * lu), dir="0 → w")
    else:  # "ml": concentrated moment
        row = dict(x=r3(L / 2), m=r3(10e3 / (fu * lu)), dir=MOMENT_DIRS[0])
    ss[kind].append(dict(id=new_id(), **row))


def add_qp():
    st.session_state.qp.append(dict(id=new_id(), x=r3(st.session_state.get("span", 6.0))))


def load_rows(kind, fields, title):
    for n, r in enumerate(list(st.session_state[kind]), 1):
        st.markdown(f"**{title} {n}**")
        cols = st.columns(len(fields) + 1, vertical_alignment="bottom")
        for col, (k, label, step) in zip(cols, fields):
            key = f"{kind}_{k}_{r['id']}"
            r[k] = col.number_input(label, step=step, format=FMT3, key=key, **first(key, r3(r[k])))
        if cols[-1].button("Delete", icon=":material/delete:", key=f"del_{kind}_{r['id']}", width="stretch"):
            st.session_state[kind].remove(r)
            st.rerun()


def tri_load_rows(ul, uf):
    for n, r in enumerate(list(st.session_state.tr), 1):
        st.markdown(f"**Triangular load {n}**")
        cols = st.columns([1.2, 1.2, 1.3, 1.6, 1.0], vertical_alignment="bottom")
        for col, (k, label, step) in zip(cols[:3], [
            ("s", f"Start ({ul})", STEP_L[ul]),
            ("e", f"End ({ul})", STEP_L[ul]),
            ("w", f"Peak w ({uf}/{ul})", STEP_F[uf]),
        ]):
            key = f"tr_{k}_{r['id']}"
            r[k] = col.number_input(label, step=step, format=FMT3, key=key, **first(key, r3(r[k])))
        dkey = f"tr_dir_{r['id']}"
        r["dir"] = cols[3].selectbox(
            "Slope", ["0 → w", "w → 0"],
            index=0 if r.get("dir", "0 → w") == "0 → w" else 1,
            key=dkey,
        )
        if cols[4].button("Delete", icon=":material/delete:", key=f"del_tr_{r['id']}", width="stretch"):
            st.session_state.tr.remove(r)
            st.rerun()


def moment_load_rows(ul, uf):
    """Concentrated moments: magnitude (>= 0) plus a direction, counter-clockwise is positive in the solver."""
    for n, r in enumerate(list(st.session_state.ml), 1):
        st.markdown(f"**Concentrated moment {n}**")
        cols = st.columns([1.2, 1.5, 1.8, 1.0], vertical_alignment="bottom")
        kx, km, kd = f"ml_x_{r['id']}", f"ml_m_{r['id']}", f"ml_dir_{r['id']}"
        r["x"] = cols[0].number_input(f"Position ({ul})", step=STEP_L[ul], format=FMT3, key=kx,
                                      **first(kx, r3(r["x"])))
        r["m"] = cols[1].number_input(f"Moment M₀ ({uf}·{ul})", min_value=0.0, step=STEP_F[uf], format=FMT3,
                                      key=km, **first(km, r3(r["m"])))
        r["dir"] = cols[2].selectbox("Direction", MOMENT_DIRS,
                                     index=0 if r.get("dir", MOMENT_DIRS[0]) == MOMENT_DIRS[0] else 1, key=kd)
        if cols[3].button("Delete", icon=":material/delete:", key=f"del_ml_{r['id']}", width="stretch"):
            st.session_state.ml.remove(r)
            st.rerun()


def support_pos(sup, L, ob, sa, sb):
    """Support positions (A, B). Cantilever has no A/B pair, so None."""
    return {"simply_supported": (0.0, L), "overhang_one": (0.0, ob),
            "overhang_both": (sa, sb)}.get(sup)


def support_list(sup, pos, kinds, L=None, fe="left"):
    """[(x, kind)] for every support, kind in pin / roller / fixed. A cantilever wall is at 0 or at L."""
    if sup == "cantilever":
        return [(0.0 if fe == "left" else L, "fixed")]
    return list(zip(pos, kinds))


def first(key, value):
    """Pass a default value only the first time a box is drawn."""
    return {} if key in st.session_state else {"value": value}


def set_kind(i):
    v = st.session_state.get(f"ksel_{'AB'[i]}")
    if v:
        st.session_state.kinds[i] = v.lower()


def set_fixed_end():
    v = st.session_state.get("fixed_end")
    if v:
        st.session_state.fe = v.lower()


def make_beam(L, E, I, sup, pts, uds, tris, mls, pos, kinds, fe="left"):
    """Beam in SI from the solver-unit values (m, kN, kN/m, kN·m, GPa, cm⁴). Moments: counter-clockwise +."""
    return Beam(
        L, E * 1e9, I * 1e-8, sup,
        [PointLoad(x, f * 1e3) for x, f in pts],
        [UDL(s, e, w * 1e3) for s, e, w in uds],
        [TriangularLoad(s, e, w1 * 1e3, w2 * 1e3) for s, e, w1, w2 in tris],
        [MomentLoad(x, m * 1e3) for x, m in mls],
        supports=pos, kinds=kinds, fixed_end=fe,
    )


@st.cache_data(show_spinner=False)
def run(L, E, I, sup, pts, uds, tris, mls, method, pos, kinds, fe, units=None):
    beam = make_beam(L, E, I, sup, pts, uds, tris, mls, pos, kinds, fe)
    return analyze(beam, method, units=units)


@st.cache_data(show_spinner=False)
def point_run(L, E, I, sup, pts, uds, tris, mls, method, pos, kinds, fe, xs):
    beam = make_beam(L, E, I, sup, pts, uds, tris, mls, pos, kinds, fe)
    return values_at(beam, method, list(xs))


def theory(L, sup, pos, fe, EI, pts, dist, mls, x, couple=False):
    """Hand theory for a determinate beam (unit-load method), independent of the solver.
    Returns the downward deflection at x (m), or the slope at x (rad) if couple is True."""
    a, c = (0.0, L) if sup == "simply_supported" or pos is None else pos

    def moment_function(points, loads, couples):
        W = sum(f for _, f in points) + sum((w1 + w2) / 2 * (e - b) for b, e, w1, w2 in loads)
        first = sum(p * f for p, f in points) + sum(
            (e - b) * (w1 * (2 * b + e) + w2 * (b + 2 * e)) / 6 for b, e, w1, w2 in loads)
        C = sum(m for _, m in couples)
        steps = list(couples)
        if sup != "cantilever":
            rb = (first - a * W - C) / (c - a)
            forces = [(a, W - rb), (c, rb)]
        elif fe == "left":
            forces = [(0.0, W)]
            steps.append((0.0, first - C))  # fixing moment at the wall
        else:
            forces = []

        def M(t):
            v = sum(r * max(t - p, 0) for p, r in forces) - sum(f * max(t - p, 0) for p, f in points)
            v -= sum(m for p, m in steps if t > p)
            for b, e, w1, w2 in loads:
                u, k = max(t - b, 0), (w2 - w1) / (e - b)
                n = min(u, e - b)
                v -= w1 * (u * n - n**2 / 2) + k * (u * n**2 / 2 - n**3 / 3)
            return v

        return M

    real = moment_function(pts, dist, mls)
    unit = moment_function([], [], [(x, 1.0)]) if couple else moment_function([(x, 1.0)], [], [])
    cuts = sorted({0.0, L, a, c, x, *(p for p, _ in pts), *(p for p, _ in mls),
                   *(v for d in dist for v in d[:2])})
    gauss = list(zip(*np.polynomial.legendre.leggauss(5)))  # exact for these polynomials
    total = 0.0
    for p, q in zip(cuts, cuts[1:]):
        for g, w in gauss:
            t = (p + q) / 2 + g * (q - p) / 2
            total += w * (q - p) / 2 * real(t) * unit(t)
    return total / EI


def hand_formula(kind, L, sup, pts, uds, tris, mls, x):
    """Textbook formula for the common cases, otherwise the general method used."""
    general = "Unit-load method: ∫M·m dx / EI"
    if tris or mls or any(abs(s) > 1e-9 or abs(e - L) > 1e-9 for s, e, _ in uds):
        return general
    at = lambda p: all(abs(q - p) < 1e-9 for q, _ in pts)
    if sup == "simply_supported" and at(L / 2) and (kind != "defl" or abs(x - L / 2) < 1e-6):
        udl, point = {"slope": ("wL³/24EI", "PL²/16EI"), "defl": ("5wL⁴/384EI", "PL³/48EI")}[kind]
    elif sup == "cantilever" and at(L):
        udl, point = {"slope": ("wL³/6EI", "PL²/2EI"), "defl": ("wL⁴/8EI", "PL³/3EI")}[kind]
    else:
        return general
    return " + ".join([udl] * bool(uds) + [point] * bool(pts))


def case_name(L, sup, pts, uds, tris, mls, kinds, fe):
    """Short description of the beam being calculated, e.g. 'Simply supported (pin+roller), full UDL'."""
    if sup == "cantilever":
        beam = f"Cantilever (fixed {fe})"
    else:
        beam = {"simply_supported": "Simply supported", "overhang_one": "Overhang one end",
                "overhang_both": "Overhang both ends"}[sup]
        beam += f" ({'+'.join(kinds or ('pin', 'roller'))})"
    loads = []
    for x, _ in pts:
        central = sup == "simply_supported" and abs(x - L / 2) < 1e-6
        loads.append("central point load" if central else "point load")
    for a, b, _ in uds:
        loads.append("full UDL" if abs(a) < 1e-6 and abs(b - L) < 1e-6 else "partial UDL")
    loads += ["triangular load"] * len(tris) + ["moment load"] * len(mls)
    names = [f"{loads.count(n)} × {n}" if loads.count(n) > 1 else n for n in dict.fromkeys(loads)]
    return beam + ", " + " + ".join(names)


def validation_rows(L, E, I, sup, pts, uds, tris, mls, pos, kinds, fe, U):
    """One table for the current beam: hand theory against all three methods."""
    d = run(L, E, I, sup, pts, uds, tris, mls, "double_integration", pos, kinds, fe, U)
    x = d["max_deflection_at_m"]
    EI = E * I * 0.01  # kN·m²
    dist = [(s, e, w, w) for s, e, w in uds] + [tuple(t) for t in tris]
    a, c = (0.0, L) if sup == "simply_supported" or pos is None else pos
    determinate = sup == "cantilever" or "fixed" not in (kinds or ())

    if sup == "cantilever":
        ends = [("free end", L if fe == "left" else 0.0)]
    else:
        ends = [("A", a), ("B", c)]
    xs = tuple(p for _, p in ends) + (x,)
    vals = {m: point_run(L, E, I, sup, pts, uds, tris, mls, m, pos, kinds, fe, xs) for m in METHODS.values()}

    W = sum(f for _, f in pts) + sum((w1 + w2) / 2 * (e - b) for b, e, w1, w2 in dist)
    first = sum(p * f for p, f in pts) + sum(
        (e - b) * (w1 * (2 * b + e) + w2 * (b + 2 * e)) / 6 for b, e, w1, w2 in dist)
    C = sum(m for _, m in mls)
    if sup == "cantilever":
        exact_r = [("R_A", W, "ΣFy = 0")]
    else:
        rb = (first - a * W - C) / (c - a)
        exact_r = [("R_A", W - rb, "ΣW − R_B"), ("R_B", rb, "ΣM about A = 0")]

    rows = []

    def add(name, formula, exact, got):
        if not determinate:
            exact, formula, err = None, "Indeterminate: no hand formula", None
        else:
            worst = max(abs(g - exact) for g in got)
            err = 0.0 if worst < 1e-6 else worst / max(abs(exact), 1e-9) * 100
        rows.append([name, formula, exact, *got, err])

    fk = 1e3 / U["fF"]
    for name, value, formula in exact_r:
        got = d["reactions"][name + "_N"] * fk
        add(f"{name} ({U['F']})", formula, value * fk, [got] * 3)
    for i, (label, p) in enumerate(ends):
        exact = theory(L, sup, pos, fe, EI, pts, dist, mls, p, couple=True) / U["fS"]
        add(f"θ at {label} ({U['S']})", hand_formula("slope", L, sup, pts, uds, tris, mls, x), exact,
            [vals[m][i]["slope_mrad"] * 1e-3 / U["fS"] for m in METHODS.values()])
    exact = theory(L, sup, pos, fe, EI, pts, dist, mls, x) / U["fD"]
    add(f"δ_max ({U['D']}) at x = {x / U['fL']:.4g} {U['L']}",
        hand_formula("defl", L, sup, pts, uds, tris, mls, x), exact,
        [vals[m][-1]["deflection_mm"] * 1e-3 / U["fD"] for m in METHODS.values()])
    case = case_name(L, sup, pts, uds, tris, mls, kinds, fe)
    return pd.DataFrame([[case, *row] for row in rows], columns=["Case", "Parameter", "Closed-form / hand formula", "Exact theory",
                                       "Double Int.", "Moment-Area", "Conjugate Beam", "Error (%)"])


def sub_html(text):
    """Real subscripts: R_A, θ at A -> R<sub>A</sub>, θ<sub>A</sub>; δ_max -> δ<sub>max</sub>; ΣFy -> ΣF<sub>y</sub>."""
    text = text.replace("ΣFy", "ΣF<sub>y</sub>")
    text = re.sub(r"ΣM about ([AB])\b", r"ΣM<sub>\1</sub>", text)
    return re.sub(r"([RMδθ])(?:_| at )(max|free end|[AB])\b", r"\1<sub>\2</sub>", text)


def validation_html(df):
    """The validation table as an HTML table (st.dataframe cannot show subscripts)."""
    def cell(name, v):
        if not isinstance(v, str):
            v = "—" if pd.isna(v) else f"{v:.2f}%" if name == "Error (%)" else f"{v:.4f}"
        return sub_html(v)

    shown = pd.DataFrame([[cell(c, v) for c, v in zip(df.columns, row)] for row in df.itertuples(index=False)],
                         columns=df.columns)
    return shown.to_html(escape=False, index=False, border=0, justify="center")


TOOLBAR_CSS = """<style>
.st-key-vtools {display: flex; justify-content: flex-end; margin-bottom: 6px;}
.st-key-vtools [data-testid="stHorizontalBlock"] {
  width: auto; flex-wrap: nowrap; gap: 0; padding: 2px 6px; background: #fff; border-radius: 10px;
  box-shadow: 0 1px 6px rgba(15, 42, 67, .15);}
.st-key-vtools [data-testid="stColumn"] {width: auto; min-width: 0; flex: 0 0 auto;}
.st-key-vtools button {border: none; background: transparent; box-shadow: none; min-height: 2rem;
  padding: 0 .5rem; color: #5b6b7c;}
.st-key-vtools button:hover {background: #eef1f5; color: #0F2A43;}
.st-key-vtools [data-testid="stPopoverBody"] {padding: .5rem .9rem;}
</style>"""


@st.dialog("Method validation", width="large")
def full_table(html):
    st.markdown(html, unsafe_allow_html=True)


CFG = {"displayModeBar": False}


def sketch(L, sup, points, udls, pos, kinds, sel=None, marks=(), U=None, tris=(), mls=(), fe="left"):
    """Clickable drawing: triangle = pin, circle = roller, thick hatched wall = fixed.
    Geometry and loads come in SI-based units (m, kN, kN/m, kN·m); the labels are written in the chosen units."""
    U = U or make_units("m", "kN", "GPa", "cm⁴", "mm", "mrad")
    force_text = lambda f: f"{f * 1e3 / U['fF']:.4g} {U['F']}"
    udl_text = lambda w: f"{w * 1e3 / U['fF'] * U['fL']:.4g} {U['W']}"
    fig = go.Figure()
    shapes, notes = [], []

    def seg(x0, y0, x1, y1, w=1.5, color=NAVY):
        shapes.append(dict(type="line", x0=x0, y0=y0, x1=x1, y1=y1, line=dict(color=color, width=w)))

    seg(0, 0, L, 0, 7)
    sl = support_list(sup, pos, kinds, L, fe)
    half = 0.035 * L
    for (px, kind), lab in zip(sl, "AB"):
        if kind == "pin":
            fig.add_trace(go.Scatter(x=[px], y=[-0.13], mode="markers", hoverinfo="skip", showlegend=False,
                                     marker=dict(symbol="triangle-up", size=24, color=TEAL,
                                                 line=dict(color=NAVY, width=2))))
            gy = -0.26
        elif kind == "roller":
            fig.add_trace(go.Scatter(x=[px], y=[-0.105], mode="markers", hoverinfo="skip", showlegend=False,
                                     marker=dict(symbol="circle", size=20, color="white",
                                                 line=dict(color=NAVY, width=2.5))))
            gy = -0.21
        if kind in ("pin", "roller"):
            seg(px - half, gy, px + half, gy, 2.5)
            for t in np.linspace(px - half, px + half, 7):
                seg(t, gy, t - half * 0.3, gy - 0.13)
        else:  # fixed: thick wall with hatching behind it
            seg(px, -0.5, px, 0.5, 8)
            s = -1 if px <= L / 2 else 1
            for yy in np.linspace(-0.5, 0.5, 9):
                seg(px, yy, px + s * 0.03 * L, yy - 0.12)
        if sup != "cantilever":
            notes.append(dict(x=px, y=-0.78, text=f"{lab} ({kind})", showarrow=False,
                              font=dict(color=NAVY, size=13)))
    for x, f in points:
        tail, head = (0.9, 0.06) if f >= 0 else (-0.8, -0.06)
        notes.append(dict(x=x, y=head, ax=x, ay=tail, xref="x", yref="y", axref="x", ayref="y", text="",
                          showarrow=True, arrowhead=2, arrowsize=1.2, arrowwidth=2.5, arrowcolor=AMBER))
        notes.append(dict(x=x, y=1.08 if f >= 0 else -0.95, text=force_text(f), showarrow=False,
                          font=dict(color=NAVY, size=13)))
    for s, e, w in udls:
        seg(s, 0.7, e, 0.7, 2.5, AMBER)
        for x in [s + (e - s) * k / 8 for k in range(9)]:
            notes.append(dict(x=x, y=0.06, ax=x, ay=0.7, xref="x", yref="y", axref="x", ayref="y", text="",
                              showarrow=True, arrowhead=2, arrowsize=1.0, arrowwidth=2, arrowcolor=AMBER))
        notes.append(dict(x=(s + e) / 2, y=0.85, text=udl_text(w), showarrow=False,
                          font=dict(color=NAVY, size=13)))
    for s, e, w1, w2 in tris:
        wmax = max(abs(w1), abs(w2), 1e-12)
        y1 = 0.75 * (w1 / wmax)
        y2 = 0.75 * (w2 / wmax)
        seg(s, y1, e, y2, 2.5, AMBER)
        seg(s, 0.0, s, y1, 1.5, AMBER)
        seg(e, 0.0, e, y2, 1.5, AMBER)
        for k_i in range(9):
            frac = k_i / 8
            xk = s + (e - s) * frac
            yk = y1 + (y2 - y1) * frac
            if abs(yk) > 0.08:
                head_y = 0.06 if yk > 0 else -0.06
                notes.append(dict(x=xk, y=head_y, ax=xk, ay=yk, xref="x", yref="y", axref="x", ayref="y",
                                  text="", showarrow=True, arrowhead=2, arrowsize=1.0, arrowwidth=2, arrowcolor=AMBER))
        peak_w = w2 if abs(w2) >= abs(w1) else w1
        notes.append(dict(x=(s + e) / 2, y=0.92 if peak_w >= 0 else -0.85,
                          text=f"{udl_text(peak_w)} (max)", showarrow=False, font=dict(color=NAVY, size=13)))
    for x, m in mls:  # concentrated moment: curved arrow, direction follows the sign (ccw = +)
        ccw = m >= 0
        rx, ry = 0.05 * L, 0.42
        ang = np.radians(np.linspace(-60, 210, 40) if ccw else np.linspace(240, -30, 40))
        ax_, ay_ = x + rx * np.cos(ang), ry * np.sin(ang)
        fig.add_trace(go.Scatter(x=ax_, y=ay_, mode="lines", hoverinfo="skip", showlegend=False,
                                 line=dict(color=TEAL, width=3.5)))
        notes.append(dict(x=ax_[-1], y=ay_[-1], ax=ax_[-3], ay=ay_[-3], xref="x", yref="y", axref="x",
                          ayref="y", text="", showarrow=True, arrowhead=2, arrowsize=1.4, arrowwidth=3.5,
                          arrowcolor=TEAL))
        notes.append(dict(x=x, y=ry + 0.2, showarrow=False, font=dict(color=NAVY, size=13),
                          text=f"{abs(m) * 1e3 / (U['fF'] * U['fL']):.4g} {U['M']} {'↺' if ccw else '↻'}"))
    if marks:  # points where values are requested (no hover, so they never steal clicks)
        fig.add_trace(go.Scatter(x=list(marks), y=[0] * len(marks), mode="markers", hoverinfo="skip", showlegend=False,
                                 marker=dict(symbol="diamond", size=12, color=PURPLE,
                                             line=dict(color="white", width=1.5))))
        for i, v in enumerate(marks, 1):
            notes.append(dict(x=v, y=-0.45, text=f"P{i}", showarrow=False, font=dict(color=PURPLE, size=12)))
    if sup != "cantilever":  # invisible click targets over the supports, with a hover tip
        if sel is not None:
            fig.add_trace(go.Scatter(x=[sl[sel][0]], y=[-0.15], mode="markers", hoverinfo="skip", showlegend=False,
                                     marker=dict(symbol="circle-open", size=56, color=AMBER,
                                                 line=dict(color=AMBER, width=3))))
        fig.add_trace(go.Scatter(
            x=[p for p, _ in sl], y=[-0.15] * len(sl), mode="markers", showlegend=False,
            marker=dict(size=48, color="rgba(0,0,0,0)"),
            text=[f"Support {lab}: {k}. Click to change" for (_, k), lab in zip(sl, "AB")],
            hovertemplate="%{text}<extra></extra>"))
    fig.update_layout(height=270, margin=dict(l=5, r=5, t=5, b=5), paper_bgcolor=PAPER, plot_bgcolor=PAPER,
                      showlegend=False, shapes=shapes, annotations=notes, hovermode="closest",
                      xaxis=dict(visible=False, range=[-0.1 * L, 1.1 * L], fixedrange=True),
                      yaxis=dict(visible=False, range=[-1.2, 1.4], fixedrange=True))
    return fig


def stacked(D, U):
    pn = panels(U)
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.06, subplot_titles=[p[1] for p in pn])
    for i, (key, _, color, flip) in enumerate(pn, 1):
        fig.add_trace(go.Scatter(x=D["x"], y=D[key], mode="lines", line=dict(color=color, width=2.5),
                                 fill="tozeroy", fillcolor=RGBA(color, 0.15), showlegend=False), row=i, col=1)
        for kind in ("max", "min"):
            e = D["extremes"][key][kind]
            fig.add_trace(go.Scatter(x=[e["at_m"]], y=[e["value"]], mode="markers+text", text=[f"{e['value']:.3g}"],
                                     textposition="top center", showlegend=False,
                                     marker=dict(color=AMBER, size=9, line=dict(color=NAVY, width=1))), row=i, col=1)
        if flip:
            fig.update_yaxes(autorange="reversed", row=i, col=1)
    fig.update_xaxes(title_text=f"x ({U['L']})", row=4, col=1)
    fig.update_layout(height=820, hovermode="x unified", paper_bgcolor=PAPER, plot_bgcolor="white",
                      font=dict(color=NAVY, size=14), margin=dict(l=10, r=10, t=40, b=10))
    return fig


def deformed(D, L, sup, pos, kinds, pv, U, fe="left"):
    """Elastic curve in display units; L and pos are in the display length unit."""
    k = U["fD"] / U["fL"]  # one deflection unit expressed in length units
    peak = max(max(abs(v) for v in D["deflection_mm"]) * k, 1e-12 * L)
    scale = 0.08 * L / peak
    fig = go.Figure([go.Scatter(x=[0, L], y=[0, 0], name="Undeformed", line=dict(color=NAVY, dash="dot")),
                     go.Scatter(x=D["x"], y=[v * k * scale for v in D["deflection_mm"]], name="Elastic curve",
                                line=dict(color=TEAL, width=5))])
    sl = support_list(sup, pos, kinds, L, fe)
    shapes = {"pin": "triangle-up", "roller": "circle", "fixed": "square"}
    fig.add_trace(go.Scatter(x=[p for p, _ in sl], y=[0] * len(sl), mode="markers", name="Supports", marker=dict(
        color=AMBER, size=14, symbol=[shapes[kd] for _, kd in sl], line=dict(color=NAVY, width=1))))
    if pv:
        fig.add_trace(go.Scatter(
            x=[p["x_m"] for p in pv], y=[p["deflection_mm"] * k * scale for p in pv], mode="markers+text",
            name="Your points", text=[f"P{i}" for i in range(1, len(pv) + 1)], textposition="bottom center",
            customdata=[[p["deflection_mm"], p["slope_mrad"]] for p in pv],
            hovertemplate=(f"x = %{{x:.4g}} {U['L']}<br>δ = %{{customdata[0]:.5g}} {U['D']}"
                           f"<br>θ = %{{customdata[1]:.5g}} {U['S']}<extra></extra>"),
            marker=dict(symbol="diamond", size=12, color=PURPLE, line=dict(color="white", width=1.5))))
    fig.update_xaxes(title=f"x ({U['L']})")
    fig.update_yaxes(autorange="reversed", scaleanchor="x", title="deflection (magnified)")
    fig.update_layout(title=f"Deformed beam, deflection magnified ×{scale:,.0f}", height=330, paper_bgcolor=PAPER,
                      plot_bgcolor="white", font=dict(color=NAVY, size=14), margin=dict(l=10, r=10, t=50, b=10))
    return fig


def pdf_report(D, info, method, U):
    buf = io.BytesIO()
    lines = ["BEAM DEFLECTION REPORT", f"Generated {datetime.now():%Y-%m-%d %H:%M}", "", *info, f"Method: {method}", "",
             "The worked solution below uses the units chosen in the app.", ""]
    for i, s in enumerate(D["steps"], 1):
        lines += [f"{i}. {s['title']}"] + [f"   {t}" for t in s["lines"]] + [""]
    lines += ["Assumptions: linear-elastic, small deflection, Euler-Bernoulli theory, shear deformation neglected.",
              "This is not a complete structural design check. Consult a qualified structural engineer."]
    wrapped = [w for ln in lines for w in (textwrap.wrap(ln, 105, subsequent_indent="      ") or [""])]
    with PdfPages(buf) as pdf:
        for k in range(0, len(wrapped), 55):
            fig = plt.figure(figsize=(8.27, 11.69))
            fig.text(0.05, 0.97, "\n".join(wrapped[k:k + 55]), va="top", family="monospace", fontsize=8, color=NAVY)
            pdf.savefig(fig)
            plt.close(fig)
        fig, axs = plt.subplots(4, 1, figsize=(8.27, 11.69), sharex=True)
        for ax, (key, title, color, flip) in zip(axs, panels(U)):
            ax.plot(D["x"], D[key], color=color, lw=2)
            ax.fill_between(D["x"], D[key], 0, color=color, alpha=0.15)
            ax.set_title(title, loc="left", fontsize=10, color=NAVY)
            if flip:
                ax.invert_yaxis()
        axs[-1].set_xlabel(f"x ({U['L']})")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    return buf.getvalue()


st.set_page_config(page_title="Beam Deflection Lab", page_icon="📐", layout="wide")
st.markdown("""<style>
.block-container, [data-testid='stMainBlockContainer'] {max-width: 1400px; margin: auto;}
@media (min-width: 641px) {
  .st-key-calc_bottom {display: none;}
}
@media (max-width: 640px) {
  .st-key-calc_top {display: none;}
  [data-testid='stColumn']:has(.st-key-drawing) {order: -1;}
  .block-container, [data-testid='stMainBlockContainer'] {padding: 1rem 0.75rem !important;}
}
</style>""", unsafe_allow_html=True)
if "nid" not in st.session_state:
    st.session_state.nid = 0
    init_defaults()
else:  # sessions started before triangular loads / moments existed
    for _k in ("tr", "ml"):
        st.session_state.setdefault(_k, [])

st.title("📐 Beam Deflection Lab")
st.caption("Set the beam and loads, choose a method, then press Calculate.")

left, right = st.columns([5, 6], gap="large")
with right:
    drawing = st.container(key="drawing")  # invisible wrapper, moves this column first on phones
    with drawing:  # slots in display order; each is filled further down the script
        draw_area = st.container(border=True)
        qp_area = st.container(border=True, key="qpbox")
        calc_area = st.container()
with left:
    with st.expander("Units"):
        pcols = st.columns(len(PRESETS))
        for col, name in zip(pcols, PRESETS):
            col.button(name, on_click=set_preset, args=(name,), width="stretch", key=f"preset_{name}")
        u1, u2, u3 = st.columns(3)
        ul = u1.selectbox("Length", list(LEN), key="u_len")
        uf = u2.selectbox("Force", list(FORCE), index=1, key="u_force")
        ue = u3.selectbox("Young's modulus E", list(YOUNG), key="u_E")
        u4, u5, u6 = st.columns(3)
        ui = u4.selectbox("Second moment I", list(INERTIA), key="u_I")
        ud = u5.selectbox("Deflection result", list(DEFL), key="u_defl")
        us = u6.selectbox("Slope result", list(SLOPE), key="u_slope")
        st.caption("Changing a unit converts the numbers you have typed, so the beam stays the same.")
    U = make_units(ul, uf, ue, ui, ud, us)
    ei = bool(st.session_state.get("ei_mode", False))
    if ei:  # EI unknown: solve with EI = 1 force·length², so the results are EIδ and EIθ
        ud, us = f"{uf}·{ul}³", f"{uf}·{ul}²"
        U.update(D=ud, S=us, fD=U["fL"], fS=1.0, EI=True)
    cur = dict(L=ul, F=uf, E=ue, I=ui)
    if cur != st.session_state.units_prev:  # convert typed values before their input boxes are drawn
        rescale(st.session_state.units_prev, cur)
        st.session_state.units_prev = cur

    with st.container(border=True):
        st.subheader("Beam and material")
        st.toggle("EI unknown (constant): show EIδ and EIθ", key="ei_mode",
                  help="Use this when the problem gives no E and I. Results are shown as EIδ and EIθ, "
                       f"in {uf}·{ul}³ and {uf}·{ul}².")
        if st.session_state.get("support") not in SUPPORTS:  # old saved name (before the rename)
            st.session_state.pop("support", None)
        support = st.segmented_control("Beam type", list(SUPPORTS), key="support", width="stretch") or list(SUPPORTS)[0]
        # the fixed end is chosen under the live drawing and kept in session state
        fe = st.session_state.setdefault("fe", "left") if support == "Cantilever" else "left"
        c1, c2 = st.columns(2)
        span = c1.number_input(f"Span ({ul})", min_value=0.0, step=STEP_L[ul], format=FMT3, key="span")
        material = c2.selectbox("Material", list(MATERIALS))
        E = c1.number_input(f"Young's modulus E ({ue})", min_value=0.0, step=STEP_E[ue], format=FMT3,
                            disabled=ei, key=f"E_{material}", **first(f"E_{material}", r3(MATERIALS[material] * 1e9 / YOUNG[ue])))
        inertia = c2.number_input(f"Second moment I ({ui})", min_value=0.0, step=STEP_I[ui], format="%g", disabled=ei, key="I")

        ob = sa = sb = 0.0
        if support == "Overhang (one end)":
            ob = st.number_input(f"Support B position ({ul}), overhang on the right", min_value=0.0,
                                 step=STEP_L[ul], format=FMT3, key="ob", **first("ob", r3(span * 0.75)))
        elif support == "Overhang (both ends)":
            s1, s2 = st.columns(2)
            sa = s1.number_input(f"Support A position ({ul})", min_value=0.0,
                                 step=STEP_L[ul], format=FMT3, key="sa", **first("sa", r3(span * 0.2)))
            sb = s2.number_input(f"Support B position ({ul})", min_value=0.0,
                                 step=STEP_L[ul], format=FMT3, key="sb", **first("sb", r3(span * 0.8)))

        kinds = ("fixed",) if support == "Cantilever" else tuple(st.session_state.kinds)

    with st.container(border=True):
        st.subheader("Loads (downward positive)")
        load_rows("pl", [("x", f"Position ({ul})", STEP_L[ul]), ("f", f"Force ({uf})", STEP_F[uf])], "Point load")
        load_rows("ud", [("s", f"Start ({ul})", STEP_L[ul]), ("e", f"End ({ul})", STEP_L[ul]),
                         ("w", f"Intensity ({uf}/{ul})", STEP_F[uf])], "Uniform load")
        tri_load_rows(ul, uf)
        b1, b2, b3 = st.columns(3)
        b1.button("Add point load", icon=":material/add:", on_click=add_load, args=("pl",), width="stretch")
        b2.button("Add uniform load", icon=":material/add:", on_click=add_load, args=("ud",), width="stretch")
        b3.button("Add triangular load", icon=":material/add:", on_click=add_load, args=("tr",), width="stretch")

    with st.container(border=True):
        st.subheader("Concentrated moments (counter-clockwise positive)")
        st.caption("Each moment is entered as a magnitude and a direction.")
        moment_load_rows(ul, uf)
        st.button("Add concentrated moment", icon=":material/add:", on_click=add_load, args=("ml",), width="stretch")

    with qp_area:
        st.subheader("Check a point")
        st.caption("Deflection and slope at any position x, for example the free end C.")
        for n, r in enumerate(list(st.session_state.qp), 1):
            cols = st.columns([3, 1], vertical_alignment="bottom")
            key = f"qp_x_{r['id']}"
            r["x"] = cols[0].number_input(f"Point {n}: position x ({ul})", step=STEP_L[ul], format=FMT3, key=key,
                                          **first(key, r3(r["x"])))
            if cols[1].button("Delete", icon=":material/delete:", key=f"qp_del_{r['id']}", width="stretch"):
                st.session_state.qp.remove(r)
                st.rerun()
        st.button("Add point", icon=":material/add:", on_click=add_qp, width="stretch")

    with st.container(border=True):
        st.subheader("Solution method")
        method = st.segmented_control("Method", list(METHODS), default=list(METHODS)[0], key="method",
                                      label_visibility="collapsed", width="stretch") or list(METHODS)[0]
        st.caption(METHOD_HELP[method])

    calc_bottom = st.button("Calculate deflection", type="primary", icon=":material/calculate:",
                            width="stretch", key="calc_bottom")

# From here on the numbers are converted to the solver's units: m, kN, kN/m, kN·m, GPa, cm⁴.
LF, FF = U["fL"], U["fF"]
span, E, inertia = r9(span * LF), r9(E * U["fE"] / 1e9), r9(inertia * U["fI"] / 1e-8)
ob, sa, sb = r9(ob * LF), r9(sa * LF), r9(sb * LF)
if ei:  # EI = 1 uf·ul² (E·I·10 = EI in N·m² with E in GPa and I in cm⁴)
    E, inertia = 1.0, r9(FF * LF ** 2 / 10)
sup = SUPPORTS[support]
pos = support_pos(sup, span, ob, sa, sb)
points = [(r9(r["x"] * LF), r9(r["f"] * FF / 1e3)) for r in st.session_state.pl]
udls = [(r9(r["s"] * LF), r9(r["e"] * LF), r9(r["w"] * FF / LF / 1e3)) for r in st.session_state.ud]
tris = [
    (
        r9(r["s"] * LF),
        r9(r["e"] * LF),
        0.0 if r.get("dir", "0 → w") == "0 → w" else r9(r["w"] * FF / LF / 1e3),
        r9(r["w"] * FF / LF / 1e3) if r.get("dir", "0 → w") == "0 → w" else 0.0,
    )
    for r in st.session_state.tr
]
# concentrated moments: (position in m, signed moment in kN·m), counter-clockwise positive
mls = [(r9(r["x"] * LF),
        r9((1 if r.get("dir", MOMENT_DIRS[0]) == MOMENT_DIRS[0] else -1) * r["m"] * FF * LF / 1e3))
       for r in st.session_state.ml]
qxs = [r9(r["x"] * LF) for r in st.session_state.qp]

with draw_area:
    st.subheader("Live drawing")
    if span > 0:
        two = sup != "cantilever"
        sel = None
        if two:  # which support was clicked (state from the previous run)
            try:
                clicked = st.session_state["sketch"]["selection"]["points"]
            except Exception:
                clicked = []
            if clicked:
                st.session_state.sel = int(clicked[0]["point_index"])
            sel = st.session_state.sel
        fig = sketch(span, sup, points, udls, pos, kinds, sel, marks=[x for x in qxs if 0 <= x <= span],
                     U=U, tris=tris, mls=mls, fe=fe)
        if two:
            st.plotly_chart(fig, key="sketch", on_select="rerun", selection_mode="points", config=CFG)
            st.segmented_control(f"Support {'AB'[sel]}: click a support in the drawing, then choose its type",
                                 SUPPORT_KINDS, default=kinds[sel].title(), key=f"ksel_{'AB'[sel]}",
                                 on_change=set_kind, args=(sel,), width="stretch")
            st.caption("Pin (triangle) and roller (circle) give the same result under vertical loads. "
                       "Fixed (thick wall) also stops rotation, so the beam becomes statically indeterminate.")
        else:
            st.plotly_chart(fig, key="sketch_c", config=CFG)
            st.segmented_control("Fixed end: choose which side the wall is on", FIXED_ENDS,
                                 default=fe.title(), key="fixed_end", on_change=set_fixed_end, width="stretch")
            st.caption(f"Cantilever: one fixed support (thick wall) at the {fe} end.")

with calc_area:
    calc_top = st.button("Calculate deflection", type="primary", icon=":material/calculate:",
                         width="stretch", key="calc_top")
calc = calc_top or calc_bottom

try:
    validate(make_beam(span, E, inertia, sup, points, udls, tris, mls, pos, kinds, fe))
except ValueError as err:
    note = "" if ul == "m" else f" (lengths in this message are in metres; 1 {ul} = {LF:g} m)"
    st.error(f"Check your inputs: {err}{note}")
    st.stop()

sig = (span, E, inertia, sup, tuple(points), tuple(udls), tuple(tris), tuple(mls), pos, kinds, fe)
if calc:
    st.session_state.snap = dict(sig=sig, method=method, support=support)
snap = st.session_state.get("snap")
if snap is None:
    st.info("Set up the beam and loads, then press **Calculate deflection**.")
    st.stop()
if snap["sig"] != sig or snap["method"] != method:
    st.warning("Inputs changed since the last calculation. Press **Calculate deflection** to update the results.")
span, E, inertia, sup, points, udls, tris, mls, pos, kinds, fe = snap["sig"]  # results always use the inputs that were calculated
method, support = snap["method"], snap["support"]

d = run(span, E, inertia, sup, tuple(points), tuple(udls), tuple(tris), tuple(mls), METHODS[method], pos, kinds, fe, U)
D = convert(d, U)  # everything below is shown in the chosen units
ex, r = D["extremes"], D["reactions"]
dm, dn = ex["deflection_mm"]["max"], ex["deflection_mm"]["min"]
at = lambda e: f"at x = {e['at_m']:.4g} {ul}"
dword, sword = ("EIδ", "EIθ") if ei else ("deflection", "slope")
dsym, ssym = ("EIδ", "EIθ") if ei else ("δ", "θ")
c = st.columns(4)
c[0].metric(f"Max {dword}", f"{fmt(dm['value'])} {ud}", at(dm), delta_color="off", border=True)
c[1].metric(f"Min {dword}", f"{fmt(dn['value'])} {ud}", at(dn), delta_color="off", border=True)
mm = max(ex["moment_kNm"]["max"], ex["moment_kNm"]["min"], key=lambda e: abs(e["value"]))
c[2].metric("Max bending moment", f"{fmt(mm['value'])} {U['M']}", at(mm), delta_color="off", border=True)
vm = max(ex["shear_kN"]["max"], ex["shear_kN"]["min"], key=lambda e: abs(e["value"]))
c[3].metric("Max shear", f"{fmt(vm['value'])} {uf}", at(vm), delta_color="off", border=True)

cells = []
for key, v in r.items():  # R_A_N, R_B_N and M_A_Nm, M_B_Nm (fixed supports)
    label = key.split("_")[1]
    cells.append((f"Reaction R_{label}", f"{fmt(v)} {uf}") if key.startswith("R_")
                 else (f"Moment M_{label} (ccw +)", f"{fmt(v)} {U['M']}"))
cells += [(f"{'EIθ' if ei else 'Slope'} at x = 0 / L", f"{fmt(D['slope_mrad'][0], 4)} / {fmt(D['slope_mrad'][-1], 4)} {us}"),
          ("3 methods agree within", f"{d['agreement_pct']:.4f} %")]
for i in range(0, len(cells), 4):
    row = st.columns(4)
    for col, (label, val) in zip(row, cells[i:i + 4]):
        col.metric(label, val, border=True)
st.caption("Deflection is positive downward; a negative value means the beam moves upward. "
           "Support moments are positive counter-clockwise on the beam.")

pv, pvD = [], []
if st.session_state.qp:
    st.markdown("#### Values at your points")
    if any(not 0 <= x <= span for x in qxs):
        st.error(f"Every point must lie between 0 and {span / LF:.4g} {ul}.")
    else:
        pv = point_run(span, E, inertia, sup, tuple(points), tuple(udls), tuple(tris), tuple(mls),
                       METHODS[method], pos, kinds, fe, tuple(qxs))
        pvD = [convert_point(p, U) for p in pv]
        for n, (p, q) in enumerate(zip(pv, pvD), 1):
            cc = st.columns(4)
            xs = f"{q['x_m']:.4g} {ul}"
            cc[0].metric(f"P{n}: {dword} at x = {xs}", f"{fmt(q['deflection_mm'])} {ud}", border=True)
            cc[1].metric(f"P{n}: {sword} at x = {xs}", f"{fmt(q['slope_mrad'])} {us}", border=True)
            cc[2].metric("Bending moment", f"{fmt(q['moment_kNm'])} {U['M']}", border=True)
            cc[3].metric("Shear force", f"{fmt(q['shear_kN'])} {uf}", border=True)
        st.caption("Slope is positive when the beam rises to the right and negative when it falls to the right "
                   "(clockwise rotation is negative).")

t_diag, t_steps, t_val = st.tabs(["Diagrams", f"Worked solution ({method})", "Method validation"])
with t_diag:
    pos_disp = tuple(p / LF for p in pos) if pos is not None else None
    st.plotly_chart(deformed(D, span / LF, sup, pos_disp, kinds, pvD, U, fe), config=CFG)
    st.plotly_chart(stacked(D, U), config=CFG)

with t_steps:
    for fml in THEORY[METHODS[method]]:
        st.latex(fml)
    for i, s in enumerate(D["steps"], 1):
        with st.container(border=True):
            st.markdown(f"**{i}. {s['title']}**")
            st.text("\n".join(s["lines"]))
    info = [
        f"Support: {support}" + (f", fixed at the {fe} end" if sup == "cantilever" else ""),
        f"Span: {span / LF:g} {ul}" + (
            " | EI = constant (unknown)" if ei else f" | E = {E * 1e9 / U['fE']:g} {ue} | I = {inertia * 1e-8 / U['fI']:g} {ui}"
        ),
    ]
    st.download_button("Download PDF report", data=pdf_report(D, info, method, U),
                       file_name="beam_deflection_report.pdf", mime="application/pdf", icon=":material/download:")

with t_val:
    st.markdown("**Validation of the current beam: hand theory against the three methods**")
    table = validation_rows(span, E, inertia, sup, tuple(points), tuple(udls), tuple(tris), tuple(mls),
                            pos, kinds, fe, U)
    cols = list(table.columns)
    st.session_state.setdefault("vcol_all", True)
    for c in cols:
        st.session_state.setdefault(f"vcol_{c}", True)

    def pick_all():
        for c in cols:
            st.session_state[f"vcol_{c}"] = st.session_state["vcol_all"]

    def pick_one():
        st.session_state["vcol_all"] = all(st.session_state[f"vcol_{c}"] for c in cols)

    st.markdown(TOOLBAR_CSS, unsafe_allow_html=True)
    with st.container(key="vtools"):
        t1, t2, t3, t4 = st.columns(4, vertical_alignment="center")
        with t1.popover("", icon=":material/visibility:", help="Show or hide columns"):
            st.checkbox("Select all", key="vcol_all", on_change=pick_all)
            st.divider()
            for c in cols:
                st.checkbox(c, key=f"vcol_{c}", on_change=pick_one)
        t2.download_button("", data=table.to_csv(index=False).encode("utf-8-sig"), file_name="method_validation.csv",
                           mime="text/csv", icon=":material/download:", help="Download as CSV")
        with t3.popover("", icon=":material/search:", help="Search"):
            query = st.text_input("Search", placeholder="Search", key="vsearch")
        expand = t4.button("", icon=":material/fullscreen:", help="Full screen", key="vfull")
    keep = [c for c in cols if st.session_state[f"vcol_{c}"]]
    shown = table[keep] if keep else table
    if query:
        shown = shown[shown.astype(str).apply(lambda col: col.str.contains(query, case=False)).any(axis=1)]
    html = validation_html(shown)
    if expand:
        full_table(html)
    st.markdown(html, unsafe_allow_html=True)
