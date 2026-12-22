# -*- coding: utf-8 -*-
# --------------------------------------------------------------------------------------------
#
# Developed by Ray Anderson WB6TPU with assistance from Claude.ai
# wb6tpu@gmail.com
#
#
#     Copyright (C) 2026  Raymond E. Anderson
#
#     This program is free software: you can redistribute it and/or modify
#     it under the terms of the GNU General Public License as published by
#     the Free Software Foundation, either version 3 of the License, or
#     (at your option) any later version.
#
#     This program is distributed in the hope that it will be useful,
#     but WITHOUT ANY WARRANTY; without even the implied warranty of
#     MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#     GNU General Public License for more details.
#
#     You should have received a copy of the GNU General Public License
#     along with this program.  If not, see <https://www.gnu.org/licenses/>.
#
# --------------------------------------------------------------------------------------------
"""
LC Diplexer Designer: LPF/HPF diplexers, BPF/BSF and BPF/BPF duplexers
Version 3.0, latest revision 2026-12-12

Designs a low-pass / high-pass LC diplexer from singly-terminated prototypes:
Butterworth, Chebyshev, Bessel, Gaussian or elliptic (Cauer), orders 1-12 (elliptic:
odd orders to 11), any crossover frequency and system impedance, with the 3 dB point
(or the ripple edge) at the crossover. On its own tab (or DESIGN = "duplexer" in
batch mode) it designs the band-pass / band-stop duplexer between band edges f1
and f2, by the low-pass to band-pass transformation of the same prototypes (all
responses except elliptic). A third tab (DESIGN = "bpbp") designs a band-pass /
band-pass duplexer: two doubly-terminated band-pass filters, each with its own
band, response, order and ripple, joined at the common port, with optional
junction compensation. Part values can be exact or rounded to
E24, E48 or E96, and inductors and capacitors can be given a finite Q (used in
the analysis only).

Analysis and display: the full 3-port S-parameters with markers (frequency or
level), group delay, Smith chart, a scrolling data table, limit lines (spec
masks with PASS / FAIL, saved and recalled as limit sets), and Monte Carlo
tolerance analysis with yield, mask yield and component sensitivity. Voltages
across and currents through every part (worst case over the sweep, with plots),
with any port driven at a given power and each other port loaded by R0, R + jX,
an open, a short or a Touchstone file.

Outputs: schematic (PNG / SVG / PDF), Touchstone .s3p (MA, RI or DB), SPICE
netlist (.cir), LTspice schematic (.asc) and uSimmics / QucsStudio schematic
(.sch). README.pdf describes the program and the theory in full.

Usage:
    python diplexer.py          opens the GUI (also what "Run" does in Spyder)
    python diplexer.py --cli    batch mode: uses the USER CONFIGURATION PANEL in
                                run_cli() at the end of this file and writes the
                                .s3p, schematic, Smith chart, response and group
                                delay plots, and the SPICE / LTspice / uSimmics
                                files without a window (optionally a Monte Carlo
                                analysis and limit-line test too)
Requires numpy and matplotlib; elliptic designs also need scipy. All three are
included with Spyder / Anaconda.
"""

# Shown in the window title, the headers of the exported files and README.pdf (which
# reads them from here): update both at each revision
__version__ = "3.0"
REVISION_DATE = "2026-12-12"
PROGRAM_NAME = "LC Diplexer Designer"

import math
import cmath
import os
import re
import sys
import time

import numpy as np
from dataclasses import dataclass, field
from typing import Optional

def bessel_denominator(order):
    """
    Bessel (maximally flat group delay) denominator, coefficients highest power
    first, with D(0) = 1 and the 3 dB point at 1 rad/s. Starts from the reverse
    Bessel polynomial theta_n(s), whose coefficient of s^k is
    (2n-k)! / (2^(n-k) k! (n-k)!), normalized for unit delay at DC, then scales
    the frequency so that |1/D(j1)|^2 = 1/2.
    """
    n = order
    c = np.array([math.factorial(2 * n - k) / (2 ** (n - k) * math.factorial(k) * math.factorial(n - k))
                  for k in range(n + 1)], dtype=float)
    c /= c[0]                                         # ascending powers, D(0) = 1

    def excess(w):                                    # |D(jw)|^2 - 2, rises with w
        return abs(np.polyval(c[::-1], 1j * w)) ** 2 - 2.0

    lo, hi = 1e-6, 1.0
    while excess(hi) < 0:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if excess(mid) < 0:
            lo = mid
        else:
            hi = mid
    w3 = 0.5 * (lo + hi)                              # 3 dB frequency at unit delay
    return (c * w3 ** np.arange(n + 1))[::-1]         # D(w3 s), highest power first


def gaussian_denominator(order):
    """
    Gaussian denominator, coefficients highest power first, with D(0) = 1 and
    the 3 dB point at 1 rad/s. The ideal Gaussian magnitude |H|^2 = exp(-a w^2)
    is approximated by truncating the Taylor series of 1/|H|^2 after n terms:
        |D(jw)|^2 = sum_{k=0..n} (a w^2)^k / k!
    with a chosen so that the sum is 2 at w = 1 (a tends to ln 2 as n grows).
    Substituting w^2 = -s^2 gives D(s)D(-s); D(s) takes its left-half-plane
    roots. The result has no overshoot in its step response and a nearly
    Gaussian impulse response; its skirts are gentler than Butterworth.
    """
    n = order

    def mag2(a, w2=1.0):                         # |D(jw)|^2 at w^2 = w2
        return sum((a * w2) ** k / math.factorial(k) for k in range(n + 1))

    lo, hi = 0.0, 1.0                             # mag2 rises with a; mag2(1) >= 2
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mag2(mid) < 2.0:
            lo = mid
        else:
            hi = mid
    a = 0.5 * (lo + hi)
    # polynomial in s (ascending): sum a^k (-s^2)^k / k!
    q = np.zeros(2 * n + 1)
    for k in range(n + 1):
        q[2 * k] = a ** k * (-1) ** k / math.factorial(k)
    roots = np.roots(q[::-1])
    left = roots[roots.real < 0]
    if left.size != n:
        raise ValueError("Gaussian spectral factorization failed.")
    d = np.real(np.poly(left))
    return d / d[-1]                              # D(0) = 1, highest power first


def _denominator_polynomial(order, response_type, ripple_db):
    """
    Returns D(s), coefficients highest power first, such that the voltage
    transfer of the prototype is V_load / V_source = 1 / D(s).
      Butterworth: |1/D(jw)|^2 = 1 / (1 + w^2n)
      Chebyshev:   |1/D(jw)|^2 = 1 / (1 + eps^2 * T_n(w)^2)
      Bessel:      D(s) = theta_n(w3 s) / theta_n(0), 3 dB at w = 1
      Gaussian:    |D(jw)|^2 = sum_{k<=n} (a w^2)^k / k!, 3 dB at w = 1
    """
    n = order
    if response_type == "bessel":
        return bessel_denominator(n)
    if response_type == "gaussian":
        return gaussian_denominator(n)
    theta = [(2 * k - 1) * math.pi / (2 * n) for k in range(1, n + 1)]

    if response_type == "butterworth":
        poles = [complex(-math.sin(t), math.cos(t)) for t in theta]
        lead = 1.0
    elif response_type == "chebyshev":
        if ripple_db <= 0:
            raise ValueError("Chebyshev ripple_db must be greater than 0.")
        eps = math.sqrt(10 ** (ripple_db / 10.0) - 1.0)
        a = math.asinh(1.0 / eps) / n
        poles = [complex(-math.sinh(a) * math.sin(t), math.cosh(a) * math.cos(t))
                 for t in theta]
        lead = 2 ** (n - 1) * eps
    else:
        raise ValueError("Unsupported response_type. Choose 'butterworth', 'chebyshev', "
                         "'bessel', 'gaussian' or 'elliptic'.")

    return np.real(np.poly(poles)) * lead


def chebyshev_3db_factor(order, ripple_db):
    """
    Ratio of a Chebyshev prototype's 3 dB frequency to its ripple-band edge:
    eps^2 * T_n(W)^2 = 1  ->  W_3dB = cosh(arccosh(1/eps) / n).
    """
    eps = math.sqrt(10 ** (ripple_db / 10.0) - 1.0)
    if eps >= 1.0:
        raise ValueError("Ripple must be below 3.01 dB for a 3 dB crossover.")
    return math.cosh(math.acosh(1.0 / eps) / order)


CROSSOVER_MODES = ("3db", "ripple_edge")
RESPONSE_TYPES = ("butterworth", "chebyshev", "bessel", "gaussian", "elliptic")


# -----------------------------------------------------------------------------
# Elliptic (Cauer) prototypes
# -----------------------------------------------------------------------------
_P = np.polynomial.polynomial          # ascending-power polynomial helpers


def _elliptic_target(order, ripple_db, stopband_db):
    """
    Normalized elliptic low-pass, passband edge at 1 rad/s:
    H(s) = N(s) / D(s), N = prod(s^2 + wz^2), H(0) = 1 (odd order).
    Returns (N, D, zero frequencies), polynomials in ascending powers.
    """
    try:
        from scipy import signal
    except ImportError as exc:
        raise ImportError("Elliptic designs need scipy (included with Anaconda / "
                          "Spyder; otherwise 'pip install scipy').") from exc
    z, p, k = signal.ellipap(order, ripple_db, stopband_db)
    z, p = np.atleast_1d(z), np.atleast_1d(p)
    wz = sorted({round(abs(x.imag), 12) for x in z})
    N = np.array([1.0])
    for w in wz:
        N = _P.polymul(N, [w * w, 0.0, 1.0])
    D = np.real(_P.polyfromroots(p))
    D = D * (N[0] / D[0])                    # H(0) = 1
    return N, D, wz


def _zero_shift_ladder(N, D, wz, zero_order):
    """
    Synthesizes the singly-terminated ladder (ideal voltage source, 1-ohm load)
    by zero shifting. Starting from the load end, Z_back = Od(D)/Ev(D):
      1. remove part of the pole at infinity (series L) so that the remainder
         has a zero at s = j*wz,
      2. remove the resulting admittance pole as a shunt series-LC trap that
         resonates at wz (a transmission zero),
    and repeat for each finite zero; the last step removes the rest of the
    pole at infinity as a plain series L.
    Returns the ladder from the SOURCE end as [g, (gL, gC), g, ...], or None
    if this extraction order gives a negative element.
    """
    ev = D.copy(); ev[1::2] = 0.0
    od = D.copy(); od[0::2] = 0.0
    scale = np.max(np.abs(D))

    def trim(c):
        nz = np.nonzero(np.abs(c) > 1e-12 * scale)[0]
        return c[:nz[-1] + 1]

    num, den = trim(od), trim(ev)            # Z_back = num / den
    from_load = []
    for i in zero_order:
        w = wz[i]
        s = 1j * w
        L = (_P.polyval(s, num) / _P.polyval(s, den)).imag / w
        if not L > 0:
            return None
        from_load.append(L)
        num = _P.polysub(num, _P.polymul([0.0, L], den))       # Z - sL
        q, _ = _P.polydiv(num, [w * w, 0.0, 1.0])              # num = q (s^2 + w^2)
        two_k = (_P.polyval(s, den) / (s * _P.polyval(s, q))).real
        if not two_k > 0:
            return None
        from_load.append((1.0 / two_k, two_k / (w * w)))       # trap (L, C)
        rest = _P.polysub(den, _P.polymul([0.0, two_k], q))
        qq, _ = _P.polydiv(rest, [w * w, 0.0, 1.0])
        num, den = trim(q), trim(qq)                           # Z'' = q / qq
    L_last = num[-1] / den[-1]
    if not L_last > 0:
        return None
    from_load.append(L_last)
    return from_load[::-1]


def _ladder_transfer(ladder, w):
    """V_load / V_source of a normalized ladder (ideal source, 1-ohm load)."""
    s = 1j * w
    A = np.eye(2, dtype=complex)
    for el in ladder:
        if isinstance(el, tuple):
            z = s * el[0] + 1.0 / (s * el[1])
            y = 1.0 / (z if abs(z) > 1e-12 else 1e-12)     # exactly at the notch
            A = A @ np.array([[1.0, 0.0], [y, 1.0]])
        else:
            A = A @ np.array([[1.0, s * el], [0.0, 1.0]])
    return 1.0 / (A[0, 0] + A[0, 1])


def elliptic_prototype(order, ripple_db, stopband_db, crossover="3db"):
    """
    Singly-terminated elliptic low-pass prototype for an odd order:
    series L, shunt series-LC trap, series L, ... from the source end.
    Returns (ladder, notch frequencies), both normalized so the crossover is
    1 rad/s: the 3 dB point ("3db") or the ripple-band edge ("ripple_edge").
    """
    if order % 2 == 0:
        raise ValueError("Elliptic diplexers need an odd order (1, 3, 5, 7, 9 or 11).")
    if not 0 < ripple_db < stopband_db:
        raise ValueError("Elliptic stopband attenuation must exceed the passband ripple.")
    N, D, wz = _elliptic_target(order, ripple_db, stopband_db)

    # Try each extraction order; keep the realizable ladder with the smallest
    # element spread (most practical values).
    import itertools
    best, best_spread = None, None
    for perm in itertools.permutations(range(len(wz))):
        lad = _zero_shift_ladder(N, D, wz, perm)
        if lad is None:
            continue
        vals = [v for el in lad for v in (el if isinstance(el, tuple) else (el,))]
        spread = max(vals) / min(vals)
        if best is None or spread < best_spread:
            best, best_spread = lad, spread
    if best is None:
        raise ValueError("No positive-element ladder found for this elliptic design; "
                         "try a lower order or less stopband attenuation.")

    # Check the ladder reproduces the target response.
    for w in np.linspace(0.05, 3.0 * (max(wz) if wz else 2.0), 60):
        h_lad = abs(_ladder_transfer(best, w))
        h_ref = abs(_P.polyval(1j * w, N) / _P.polyval(1j * w, D))
        if abs(h_lad - h_ref) > 1e-6:
            raise ValueError("Elliptic synthesis lost accuracy; try a lower order.")

    k = 1.0
    if crossover == "3db":
        if ripple_db >= 10 * math.log10(2.0):
            raise ValueError("Ripple must be below 3.01 dB for a 3 dB crossover.")
        from scipy.optimize import brentq
        h2 = lambda w: abs(_P.polyval(1j * w, N) / _P.polyval(1j * w, D)) ** 2 - 0.5
        k = brentq(h2, 1.0, (min(wz) if wz else 1e6) * (1 - 1e-9))
    ladder = [(float(el[0] * k), float(el[1] * k)) if isinstance(el, tuple) else float(el * k)
              for el in best]
    notches = [float(w / k) for w in wz]
    return ladder, notches


def get_prototype_g_values(order, response_type="butterworth", ripple_db=0.1,
                           crossover="3db", stopband_db=40.0):
    """
    Singly-terminated low-pass prototype g-values (zero-impedance source,
    1-ohm load), which is what a diplexer branch needs: each filter sees the
    other filter, not R0, looking back into the common port.

    Synthesized by Cauer (continued-fraction) expansion of the impedance seen
    from the load with the source shorted, Z = B/A = odd(D)/even(D) or its
    inverse. Results match the singly-terminated tables in Matthaei,
    Young & Jones (e.g. Butterworth n=3: 1.5, 1.3333, 0.5).

    crossover (Chebyshev only) sets what lands on the crossover frequency:
      "3db"         - the 3 dB point of each arm (default). All g-values are
                      multiplied by chebyshev_3db_factor(). The two arms then
                      split the power almost equally at crossover and the
                      common port stays well matched (about -31 dB for
                      0.1 dB, n = 3). Same convention as Tonne Software's
                      Diplexer program.
      "ripple_edge" - the edge of the equiripple passband (textbook tables).
                      Both arms try to pass nearly full power at crossover,
                      so the common port is mismatched to about -10 dB.
    Butterworth, Bessel and Gaussian are always 3 dB down at the crossover, so
    this has no effect on them. Bessel is maximally flat in group delay rather
    than in magnitude, so its skirts are gentler than Butterworth's; Gaussian
    (a truncated-Taylor approximation of a Gaussian magnitude) is gentler still.

    response_type "elliptic" (odd orders only) also uses stopband_db, the
    minimum stopband attenuation. Its shunt positions hold (gL, gC) pairs:
    a series-LC trap that resonates at a transmission zero (notch).

    Returned order: g[0] is the SERIES element at the common (source) port,
    g[-1] is the element next to the load.
    """
    if crossover not in CROSSOVER_MODES:
        raise ValueError(f"crossover must be one of {CROSSOVER_MODES}.")
    if order < 1:
        raise ValueError("Filter order must be at least 1.")
    response_type = response_type.lower()
    if response_type == "elliptic":
        return elliptic_prototype(order, ripple_db, stopband_db, crossover)[0]

    d = _denominator_polynomial(order, response_type, ripple_db)[::-1]  # ascending powers
    even = d.copy(); even[1::2] = 0.0
    odd = d.copy(); odd[0::2] = 0.0

    def trim(c):
        nz = np.nonzero(np.abs(c) > 1e-12 * np.max(np.abs(d)))[0]
        return c[:nz[-1] + 1]

    # Pick the ratio that has a pole at infinity (degree of num = deg of den + 1)
    num, den = (odd, even) if order % 2 == 1 else (even, odd)
    num, den = trim(num), trim(den)

    g_from_load = []
    for _ in range(order):
        g = num[-1] / den[-1]
        g_from_load.append(g)
        if len(g_from_load) == order:
            break
        rem = num.copy()
        rem[1:len(den) + 1] -= g * den          # num - g*s*den
        num, den = den, trim(rem[:-1])

    g_values = g_from_load[::-1]
    if response_type == "chebyshev" and crossover == "3db":
        k = chebyshev_3db_factor(order, ripple_db)
        g_values = [g * k for g in g_values]
    return g_values


def calculate_diplexer_elements(fc_hz, r0, order, response_type="butterworth", ripple_db=0.1,
                                crossover="3db", stopband_db=40.0, fc_hp_hz=None):
    """
    Calculates component types and values for LPF and HPF branches.
    Element types: 'series_L', 'series_C', 'shunt_L', 'shunt_C', and for
    elliptic designs 'shunt_LC' whose value is an (L, C) pair: a series-LC
    trap from the node to ground.
    fc_hz is the crossover frequency. With fc_hp_hz given, fc_hz is the cutoff of
    the low-pass arm only and fc_hp_hz that of the high-pass arm: each arm is the
    same prototype scaled to its own cutoff (3 dB point or ripple edge). The arms
    are then no longer complementary, so the common port is matched only near
    the cutoffs and away from them (a guard band between fc_hz < fc_hp_hz, or an
    overlap for fc_hp_hz < fc_hz, is a mismatch).
    """
    omega_l = 2 * math.pi * fc_hz
    omega_h = 2 * math.pi * (fc_hp_hz or fc_hz)
    lpf_elements = []  # ('series_L' or 'shunt_C' / 'shunt_LC', value)
    hpf_elements = []  # ('series_C' or 'shunt_L' / 'shunt_LC', value)

    g_vals = get_prototype_g_values(order, response_type, ripple_db, crossover, stopband_db)

    for k, g in enumerate(g_vals, start=1):
        if isinstance(g, tuple):
            gl, gc = g
            # LPF: trap L and C scale as usual. HPF (s -> 1/s): the trap's L
            # becomes a capacitor and its C an inductor, still in series.
            lpf_elements.append(('shunt_LC', (gl * r0 / omega_l, gc / (r0 * omega_l))))
            hpf_elements.append(('shunt_LC', (r0 / (gc * omega_h), 1 / (gl * r0 * omega_h))))
        elif k % 2 == 1:
            lpf_elements.append(('series_L', (g * r0) / omega_l))
            hpf_elements.append(('series_C', 1 / (g * r0 * omega_h)))
        else:
            lpf_elements.append(('shunt_C', g / (omega_l * r0)))
            hpf_elements.append(('shunt_L', r0 / (g * omega_h)))

    return lpf_elements, hpf_elements


# Element types whose value is an (L, C) pair. All four are two parts:
#   'shunt_LC'   series L-C from the node to ground (an elliptic trap; in a
#                band-stop arm, the shunt series resonator)
#   'series_LC'  series L-C in the signal path (band-pass series resonator)
#   'shunt_LCp'  parallel L||C from the node to ground (band-pass shunt tank)
#   'series_LCp' parallel L||C in the signal path (band-stop series tank)
PAIR_TYPES = ("shunt_LC", "series_LC", "shunt_LCp", "series_LCp")


def is_pair(el_type):
    """True for the element types whose value is an (L, C) pair."""
    return el_type in PAIR_TYPES


DESIGN_KINDS = ("diplexer", "duplexer", "bpbp")


def calculate_duplexer_elements(f1_hz, f2_hz, r0, order, response_type="butterworth",
                                ripple_db=0.1, crossover="3db", stopband_db=40.0):
    """
    Band-pass / band-stop duplexer between the band edges f1 < f2: the LP/HP
    diplexer prototype with the low-pass to band-pass transformation
        s  ->  (s^2 + w0^2) / (s B),   w0 = 2 pi sqrt(f1 f2),  B = 2 pi (f2 - f1),
    so the two arms cross (3 dB down, or at the ripple edge) at f1 and f2, and
    stay power complementary exactly as the LP/HP pair does. Port 2 is the
    band-pass arm, port 3 the band-stop arm. With g the prototype values:
      band-pass  series L (g)  -> series resonator  L = g R0/B,      C = B/(w0^2 g R0)
                 shunt C (g)   -> shunt tank        C = g/(R0 B),    L = R0 B/(w0^2 g)
      band-stop  series C (1/g)-> series tank       C = 1/(g R0 B),  L = g R0 B/w0^2
                 shunt L (1/g) -> shunt resonator   L = R0/(g B),    C = g B/(R0 w0^2)
    Returns (bp_elements, bs_elements); every value is an (L, C) pair. Elliptic
    prototypes are not supported (a transformed trap needs a four-part branch).
    """
    if not 0 < f1_hz < f2_hz:
        raise ValueError("The band edges need 0 < f1 < f2.")
    if response_type == "elliptic":
        raise ValueError("Elliptic band-pass / band-stop duplexers are not supported; "
                         "choose Butterworth, Chebyshev, Bessel or Gaussian.")
    w0 = 2 * math.pi * math.sqrt(f1_hz * f2_hz)
    bw = 2 * math.pi * (f2_hz - f1_hz)
    g_vals = get_prototype_g_values(order, response_type, ripple_db, crossover, stopband_db)
    bp, bs = [], []
    for k, g in enumerate(g_vals, start=1):
        if k % 2 == 1:            # prototype series element
            bp.append(("series_LC", (g * r0 / bw, bw / (w0 ** 2 * g * r0))))
            bs.append(("series_LCp", (g * r0 * bw / w0 ** 2, 1 / (g * r0 * bw))))
        else:                     # prototype shunt element
            bp.append(("shunt_LCp", (r0 * bw / (w0 ** 2 * g), g / (r0 * bw))))
            bs.append(("shunt_LC", (r0 / (g * bw), g * bw / (r0 * w0 ** 2))))
    return bp, bs


# ---------------------------------------------------------------------------
# Band-pass / band-pass duplexer
#
# Two band-pass filters, each specified on its own (band, response, order,
# ripple), joined at the common port. Unlike the complementary pairs above, the
# two arms of a BP/BP duplexer each pass only their own band, with a guard band
# between them, so each arm is a DOUBLY-terminated filter (matched to R0 at both
# ends in its passband): out of its band its first element, a series resonator,
# is a high impedance and hardly loads the common port. The residual loading of
# each arm by the other can be compensated by retuning the first resonator of
# each arm (junction compensation, on by default).
# ---------------------------------------------------------------------------

def doubly_terminated_g_values(order, response_type="butterworth", ripple_db=0.1,
                               crossover="3db"):
    """
    Doubly-terminated (R0 at both ends) low-pass prototype g-values, series element
    first, by Darlington synthesis: with |S21|^2 = 1/|D(jw)|^2, the reflection
    E/D has E(s)E(-s) = D(s)D(-s) - 1, the input impedance is Z = (D + E)/(D - E)
    and its continued fraction about s = infinity gives the ladder. Reproduces the
    classical tables (Butterworth n = 3: 1, 2, 1; Chebyshev 0.1 dB n = 5:
    1.1468, 1.3712, 1.9750, 1.3712, 1.1468). Chebyshev needs an odd order: an
    even-order Chebyshev filter cannot be matched to equal terminations.
    crossover "3db" puts the 3 dB point at Omega = 1, "ripple_edge" the edge of the
    Chebyshev ripple band (other responses are always 3 dB down at Omega = 1).
    """
    response_type = response_type.lower()
    if response_type == "elliptic":
        raise ValueError("Elliptic band-pass / band-pass duplexers are not supported.")
    if response_type == "chebyshev" and order % 2 == 0:
        raise ValueError("A Chebyshev band-pass arm needs an odd order (an even-order "
                         "Chebyshev filter cannot be matched to equal terminations).")
    n = order
    D = np.asarray(_denominator_polynomial(n, response_type, ripple_db), dtype=float)
    if response_type == "butterworth":
        E = np.zeros(n + 1)
        E[0] = D[0]
    elif response_type == "chebyshev":
        th = [(2 * k - 1) * math.pi / (2 * n) for k in range(1, n + 1)]
        E = np.real(np.poly([1j * math.cos(t) for t in th])) * D[0]
    else:
        Dm = D * np.array([(-1) ** (n - k) for k in range(n + 1)])      # D(-s)
        P = np.polymul(D, Dm)
        P[-1] -= 1.0
        roots = np.roots(P)
        scale = max(1.0, float(np.max(np.abs(roots))))
        axis = sorted((z for z in roots if abs(z.real) < 1e-6 * scale), key=lambda z: z.imag)
        left = [z for z in roots if abs(z.real) >= 1e-6 * scale and z.real < 0]
        E = np.real(np.poly(left + axis[::2])) * D[0]
    w = np.linspace(0.0, 3.0, 61)
    dd, ee = np.polyval(D, 1j * w), np.polyval(E, 1j * w)
    if np.max(np.abs(np.abs(dd) ** 2 - 1 - np.abs(ee) ** 2) / np.abs(dd) ** 2) > 1e-6:
        raise ValueError("Doubly-terminated synthesis failed for this order and response.")
    num = np.polyadd(D, E)                       # Z = (D + E) / (D - E): pole at infinity
    den = np.polysub(D, E)
    tol = 1e-11 * float(np.max(np.abs(num)))

    def lead_trim(c):
        c = np.atleast_1d(c)
        nz = np.nonzero(np.abs(c) > tol)[0]
        return c[nz[0]:] if nz.size else np.zeros(1)

    num = lead_trim(num)
    den = np.atleast_1d(den)[1:]                 # its s^n term cancels exactly (e_n = d_n)
    g = []
    for k in range(n):
        q = num[0] / den[0]
        g.append(float(q))
        if k == n - 1:
            break
        # removing the pole at infinity cancels the two leading terms exactly (the rest
        # of the ladder is O(1/s)); drop them rather than trusting the round-off
        rem = np.polysub(num, np.polymul([q, 0.0], den))[2:]
        num, den = den, rem
    # check: the doubly-terminated ladder must reproduce |S21|^2 = 1 / |D(jw)|^2
    w = np.linspace(0.05, 3.0, 40)
    a = np.ones_like(w, dtype=complex)
    b = np.zeros_like(w, dtype=complex)
    c = np.zeros_like(w, dtype=complex)
    dd_ = np.ones_like(w, dtype=complex)
    for k, gk in enumerate(g):                   # ABCD from the source end, 1-ohm ends
        if k % 2 == 0:
            b, dd_ = b + a * 1j * w * gk, dd_ + c * 1j * w * gk
        else:
            a, c = a + b * 1j * w * gk, c + dd_ * 1j * w * gk
    s21 = 2.0 / (a + b + c + dd_)
    target = 1.0 / np.abs(np.polyval(D, 1j * w)) ** 2
    if min(g) <= 0 or np.max(np.abs(np.abs(s21) ** 2 - target)) > 1e-6:
        raise ValueError(f"A {response_type.title()} band-pass arm of order {n} cannot be "
                         "synthesized accurately; Bessel and Gaussian arms go up to order 8.")
    if response_type == "chebyshev" and crossover == "3db":
        k = chebyshev_3db_factor(n, ripple_db)
        g = [x * k for x in g]
    return g


def bandpass_arm(g, f1_hz, f2_hz, r0):
    """Low-pass prototype g (series element first) -> band-pass ladder between f1 and f2."""
    if not 0 < f1_hz < f2_hz:
        raise ValueError("Each band needs 0 < lower edge < upper edge.")
    w0 = 2 * math.pi * math.sqrt(f1_hz * f2_hz)
    bw = 2 * math.pi * (f2_hz - f1_hz)
    arm = []
    for k, gk in enumerate(g, start=1):
        if k % 2 == 1:
            arm.append(("series_LC", (gk * r0 / bw, bw / (w0 ** 2 * gk * r0))))
        else:
            arm.append(("shunt_LCp", (r0 * bw / (w0 ** 2 * gk), gk / (r0 * bw))))
    return arm


_OPEN_ARM = [("series_C", 1e-30)]       # an arm that is effectively absent (open)


def bpbp_compensate(arm1, arm2, band1_hz, band2_hz, r0):
    """
    Junction compensation: retunes the L and C of the first (series) resonator of each
    arm so that, across both passbands, the duplexer's common-port reflection comes
    as close as possible to that of each arm on its own. Returns (arm1, arm2, info).
    Needs scipy; without it the arms are returned unchanged.
    """
    try:
        from scipy.optimize import minimize
    except ImportError:
        return arm1, arm2, "not applied (scipy is not installed)"
    f = np.concatenate([np.linspace(band1_hz[0], band1_hz[1], 61),
                        np.linspace(band2_hz[0], band2_hz[1], 61)])
    alone = np.concatenate([
        np.abs(sweep_s_params(arm1, _OPEN_ARM, f[:61], r0)[:, 0, 0]) ** 2,
        np.abs(sweep_s_params(_OPEN_ARM, arm2, f[61:], r0)[:, 0, 0]) ** 2])

    def build(x):
        e = np.exp(x)
        a1 = [(arm1[0][0], (arm1[0][1][0] * e[0], arm1[0][1][1] * e[1]))] + list(arm1[1:])
        a2 = [(arm2[0][0], (arm2[0][1][0] * e[2], arm2[0][1][1] * e[3]))] + list(arm2[1:])
        return a1, a2

    def excess(x):
        a1, a2 = build(x)
        return np.abs(sweep_s_params(a1, a2, f, r0)[:, 0, 0]) ** 2 - alone

    def worst(x):
        return float(np.max(excess(x)))

    def cost(x):
        # the largest excess reflection, with a soft penalty beyond ±30 % retuning
        return worst(x) + 10.0 * float(np.sum(np.maximum(np.abs(x) - 0.26, 0.0) ** 2))

    x0 = np.zeros(4)
    best = minimize(cost, x0, method="Nelder-Mead",
                    options=dict(maxiter=4000, xatol=1e-9, fatol=1e-12,
                                 initial_simplex=np.vstack([x0, 0.03 * np.eye(4)])))
    x = best.x if worst(best.x) < worst(x0) else x0
    a1, a2 = build(x)
    before, after = worst(x0), worst(x)
    if not np.any(x):
        return a1, a2, "not needed (no improvement found)"
    return a1, a2, (f"first resonators retuned by up to {100 * np.max(np.abs(np.expm1(x))):.1f} %;"
                    f" worst extra reflection |S11|² {before:.4f} -> {after:.4f}")


def calculate_bpbp_elements(band1_hz, band2_hz, r0, spec1, spec2, crossover="3db",
                            compensate=True, info=None):
    """
    Band-pass / band-pass duplexer: port 2 passes band1_hz = (f1, f2), port 3 passes
    band2_hz = (f3, f4). spec1 and spec2 are (order, response, ripple_db) of each arm,
    set independently. Each arm is a doubly-terminated band-pass ladder starting at the
    common port with a series resonator ('series_LC') and alternating with shunt tanks
    ('shunt_LCp'). compensate retunes the first resonator of each arm for the loading
    of the other (bpbp_compensate). Returns (arm1, arm2); with a list as info, a text
    note on the compensation is appended to it.
    """
    for (a, b) in (band1_hz, band2_hz):
        if not 0 < a < b:
            raise ValueError("Each band needs 0 < lower edge < upper edge.")
    if band1_hz[0] < band2_hz[1] and band2_hz[0] < band1_hz[1]:
        raise ValueError("The two bands overlap: a band-pass / band-pass duplexer needs a "
                         "gap between them (use the LP / HP or BP / BS designs for adjacent "
                         "bands).")
    arms = []
    for (fa, fb), (order, resp, ripple) in ((band1_hz, spec1), (band2_hz, spec2)):
        if not 1 <= int(order) <= 12:
            raise ValueError("Each arm's order must be between 1 and 12.")
        g = doubly_terminated_g_values(int(order), resp, ripple, crossover)
        arms.append(bandpass_arm(g, fa, fb, r0))
    arm1, arm2 = arms
    if compensate:
        arm1, arm2, note = bpbp_compensate(arm1, arm2, band1_hz, band2_hz, r0)
        if info is not None:
            info.append(note)
    return arm1, arm2


def bpbp_passband_mask(freqs_hz, bands_hz):
    """True at the frequencies inside either band."""
    f = np.asarray(freqs_hz, dtype=float)
    m = np.zeros(f.shape, dtype=bool)
    for a, b in bands_hz:
        m |= (f >= a * (1 - 1e-12)) & (f <= b * (1 + 1e-12))
    return m


def band_center_hz(f1_hz, f2_hz):
    """Geometric center of a band: the resonant frequency of every duplexer element."""
    return math.sqrt(f1_hz * f2_hz)


def design_elements(kind, r0, order, response_type="butterworth", ripple_db=0.1,
                    crossover="3db", stopband_db=40.0, fc_hz=None, f1_hz=None, f2_hz=None,
                    fc_hp_hz=None, bands_hz=None, specs=None, compensate=True, info=None):
    """Element lists of either design: an LP/HP diplexer at fc_hz (or with separate
    cutoffs fc_hz for the low-pass and fc_hp_hz for the high-pass arm), or a BP/BS
    duplexer between f1_hz and f2_hz. Returns (port 2 arm, port 3 arm)."""
    if kind == "bpbp":
        return calculate_bpbp_elements(bands_hz[0], bands_hz[1], r0, specs[0], specs[1],
                                       crossover, compensate, info)
    if kind == "duplexer":
        return calculate_duplexer_elements(f1_hz, f2_hz, r0, order, response_type, ripple_db,
                                           crossover, stopband_db)
    return calculate_diplexer_elements(fc_hz, r0, order, response_type, ripple_db, crossover,
                                       stopband_db, fc_hp_hz)


def arm_crossing(freqs_mhz, s):
    """(f MHz, level dB) where |S21| = |S31| (first crossing, interpolated), or None."""
    d = np.abs(s[:, 1, 0]) - np.abs(s[:, 2, 0])
    idx = np.nonzero(np.sign(d[:-1]) * np.sign(d[1:]) < 0)[0]
    if not idx.size:
        return None
    k = int(idx[0])
    t = d[k] / (d[k] - d[k + 1])
    f = freqs_mhz[k] + t * (freqs_mhz[k + 1] - freqs_mhz[k])
    lev = abs(s[k, 1, 0]) + t * (abs(s[k + 1, 1, 0]) - abs(s[k, 1, 0]))
    return float(f), float(20 * np.log10(max(lev, 1e-30)))


def split_fc(fc_mhz):
    """
    A diplexer's frequency setting: a number (the crossover) or a pair (low-pass
    cutoff, high-pass cutoff). Returns (nominal fc, (f_lp, f_hp) or None); the
    nominal fc of a pair is its geometric mean.
    """
    if isinstance(fc_mhz, (tuple, list)):
        f_lp, f_hp = float(fc_mhz[0]), float(fc_mhz[1])
        if abs(f_lp - f_hp) < 1e-12 * max(f_lp, f_hp):
            return f_lp, None
        return math.sqrt(f_lp * f_hp), (f_lp, f_hp)
    return fc_mhz, None


def cutoff_text(f_lp, f_hp, ascii_only=False):
    """'LP 140 / HP 150 MHz'"""
    return f"LP {f_lp:g} / HP {f_hp:g} MHz"


class QValue(float):
    """
    A part value (H or F) that also carries the part's unloaded Q, for the
    analysis only. It behaves as an ordinary float everywhere else (synthesis,
    rounding to standard values, tables, schematic), so Q never changes a
    component value. q = None means ideal (lossless).
    """

    def __new__(cls, value, q=None, fixed=False):
        obj = float.__new__(cls, value)
        obj.q = q
        obj.fixed = fixed            # a value the user entered: never rounded to an E-series
        return obj

    def __reduce__(self):
        return (QValue, (float(self), self.q, self.fixed))


def part_q(value):
    """The Q carried by a part value, or None (ideal)."""
    return getattr(value, "q", None)


def part_fixed(value):
    """True for a part value the user entered (used as is, never rounded)."""
    return bool(getattr(value, "fixed", False))


def fixed_value(value, q=None):
    """A user-entered part value (H or F): used as entered in every part-value mode."""
    return QValue(value, q, fixed=True)


def with_q(value, q):
    """value (a float) carrying Q q; q = None, 0 or inf gives a plain (ideal) float. A
    user-entered (fixed) value stays fixed."""
    ideal = q is None or q == math.inf or q <= 0
    if part_fixed(value):
        return QValue(value, None if ideal else float(q), fixed=True)
    if ideal:
        return float(value)
    return QValue(value, float(q))


# Component losses use a constant-Q model (Q independent of frequency), as in the
# RF Filter LC Designer:
#   inductor:  Z = jωL + R,  R = ωL/Q   ->  Z = ωL (j + 1/Q)
#   capacitor: Y = jωC + G,  G = ωC/Q   ->  Y = ωC (j + 1/Q)
def _jq(q):
    """j + 1/Q (just j for an ideal part)."""
    return 1j + (1.0 / q if q else 0.0)


def _element_admittance(el_type, val, omega):
    """Admittance of a single L or C, or of an L-C pair (series or parallel), at omega."""
    if is_pair(el_type):
        L, C = val
        yl = 1.0 / (omega * L * _jq(part_q(L)))
        yc = omega * C * _jq(part_q(C))
        if el_type.endswith("LCp"):                  # parallel: admittances add
            return yl + yc
        z = 1.0 / yl + 1.0 / yc                      # series: impedances add
        if abs(z) < 1e-9:          # exactly at resonance: a near-short, not a division by zero
            z = 1e-9
        return 1.0 / z
    if el_type.endswith('_L'):
        return 1.0 / (omega * val * _jq(part_q(val)))
    return omega * val * _jq(part_q(val))


def compute_full_3port_s_matrix(lpf_els, hpf_els, freq_hz, r0):
    """
    Builds the 3x3 S-matrix by nodal analysis of the whole diplexer with every
    port terminated in R0. Unlike Y- or Z-parameters, this never becomes
    singular (e.g. when a branch's series reactances resonate to zero).
    Port 1 = common node, port 2 = LPF output, port 3 = HPF output.
    """
    omega = 2 * math.pi * freq_hz
    if omega == 0:
        omega = 1e-3

    # Node 0 is the common port. Walk each branch, adding a node after every
    # series element; shunt elements go from the current node to ground.
    stamps = []          # (node_a, node_b or None for ground, admittance)
    port_nodes = [0]
    n_nodes = 1
    for elements in (lpf_els, hpf_els):
        node = 0
        for el_type, val in elements:
            y = _element_admittance(el_type, val, omega)
            if el_type.startswith('series'):
                stamps.append((node, n_nodes, y))
                node = n_nodes
                n_nodes += 1
            else:
                stamps.append((node, None, y))
        port_nodes.append(node)

    y_nodal = np.zeros((n_nodes, n_nodes), dtype=complex)
    for a, b, y in stamps:
        y_nodal[a, a] += y
        if b is not None:
            y_nodal[b, b] += y
            y_nodal[a, b] -= y
            y_nodal[b, a] -= y
    for p in port_nodes:
        y_nodal[p, p] += 1.0 / r0          # port terminations

    # Drive each port in turn with a 2 V source behind R0 (Norton: 2/R0 A),
    # so the incident wave is 1 V and S_ij = V_i - delta_ij.
    s_matrix = np.zeros((3, 3), dtype=complex)
    for j, pj in enumerate(port_nodes):
        current = np.zeros(n_nodes, dtype=complex)
        current[pj] = 2.0 / r0
        v = np.linalg.solve(y_nodal, current)
        for i, pi in enumerate(port_nodes):
            s_matrix[i, j] = v[pi] - (1.0 if i == j else 0.0)

    return s_matrix


def _element_admittance_vec(el_type, val, omega):
    """_element_admittance for an array of angular frequencies."""
    if is_pair(el_type):
        L, C = val
        yl = 1.0 / (omega * L * _jq(part_q(L)))
        yc = omega * C * _jq(part_q(C))
        if el_type.endswith("LCp"):
            return yl + yc
        z = 1.0 / yl + 1.0 / yc
        z = np.where(np.abs(z) < 1e-9, 1e-9, z)     # exactly at resonance
        return 1.0 / z
    if el_type.endswith('_L'):
        return 1.0 / (omega * val * _jq(part_q(val)))
    return omega * val * _jq(part_q(val))


def _element_admittance_deriv_vec(el_type, val, omega, y):
    """dY/dω of an element, given its admittance y at omega (exact, not a difference)."""
    if is_pair(el_type):
        L, C = val
        if el_type.endswith("LCp"):
            # d/dω of 1/(ωL(j + 1/QL)) + ωC(j + 1/QC)
            return -1.0 / (omega ** 2 * L * _jq(part_q(L))) + C * _jq(part_q(C))
        # d/dω of ωL(j + 1/QL) + 1/(ωC(j + 1/QC))
        dz = L * _jq(part_q(L)) - 1.0 / (omega ** 2 * C * _jq(part_q(C)))
        return -dz * y * y
    if el_type.endswith('_L'):
        return -y / omega                            # 1/(ωL(j + 1/Q)), constant Q
    return y / omega                                 # ωC(j + 1/Q)


def sweep_s_params(lpf_els, hpf_els, freqs_hz, r0, derivative=False):
    """
    3x3 S-matrices at many frequencies at once: the same nodal analysis as
    compute_full_3port_s_matrix(), with one batched linear solve for the whole
    sweep. Returns an array of shape (n_freq, 3, 3).

    With derivative=True it returns (S, dS/dω). The derivative is exact:
    differentiating Y·V = I gives dV/dω = -Y⁻¹ (dY/dω) V, one more solve with
    the same matrix, so it does not depend on the sweep spacing.
    """
    omega = 2 * math.pi * np.atleast_1d(np.asarray(freqs_hz, dtype=float))
    omega = np.where(omega == 0, 1e-3, omega)
    stamps, port_nodes, n_nodes = [], [0], 1
    for elements in (lpf_els, hpf_els):
        node = 0
        for el_type, val in elements:
            if el_type.startswith('series'):
                stamps.append((node, n_nodes, el_type, val))
                node = n_nodes
                n_nodes += 1
            else:
                stamps.append((node, None, el_type, val))
        port_nodes.append(node)
    nf = omega.size
    y_nodal = np.zeros((nf, n_nodes, n_nodes), dtype=complex)
    dy_nodal = np.zeros_like(y_nodal) if derivative else None

    def stamp(mat, a, b, y):
        mat[:, a, a] += y
        if b is not None:
            mat[:, b, b] += y
            mat[:, a, b] -= y
            mat[:, b, a] -= y

    for a, b, el_type, val in stamps:
        y = _element_admittance_vec(el_type, val, omega)
        stamp(y_nodal, a, b, y)
        if derivative:
            stamp(dy_nodal, a, b, _element_admittance_deriv_vec(el_type, val, omega, y))
    for p in port_nodes:
        y_nodal[:, p, p] += 1.0 / r0
    current = np.zeros((n_nodes, 3), dtype=complex)
    for j, pj in enumerate(port_nodes):
        current[pj, j] = 2.0 / r0          # 2 V behind R0 at port j: incident wave 1 V
    v = np.linalg.solve(y_nodal, np.broadcast_to(current, (nf, n_nodes, 3)))
    s = v[:, port_nodes, :] - np.eye(3)
    if not derivative:
        return s
    dv = -np.linalg.solve(y_nodal, dy_nodal @ v)
    return s, dv[:, port_nodes, :]


def group_delay_from(s, ds_domega):
    """
    Group delay τ = -dφ/dω in seconds, element by element, from S and dS/dω:
    τ = -Im(S'/S). No phase unwrapping is needed. Where |S| is effectively zero
    (a transmission zero or a perfect match) the phase jumps and τ is NaN.
    """
    s = np.asarray(s)
    small = np.abs(s) < 1e-10          # below -200 dB the phase is round-off noise
    with np.errstate(divide="ignore", invalid="ignore"):
        tau = -np.imag(ds_domega / np.where(small, 1.0, s))
    return np.where(small, np.nan, tau)


def sweep_group_delay(lpf_els, hpf_els, freqs_hz, r0):
    """(S, τ) for a sweep: S as sweep_s_params(), τ (seconds) of every S_ij."""
    freqs_hz = np.array(freqs_hz, dtype=float, ndmin=1)
    # Exactly at the resonance of an L-C pair (every pair of a duplexer at f0) the pair is
    # an ideal short or open and the derivative is singular; the delay itself is smooth
    # there, so such points are evaluated a hair (1 ppm) away.
    res = [1.0 / (2 * math.pi * math.sqrt(float(v[0]) * float(v[1])))
           for t, v in list(lpf_els) + list(hpf_els) if is_pair(t) and v[0] > 0 and v[1] > 0]
    for fr in res:
        hit = np.abs(freqs_hz - fr) <= 1e-7 * fr
        freqs_hz[hit] = fr * (1 + 1e-6)
    s, ds = sweep_s_params(lpf_els, hpf_els, freqs_hz, r0, derivative=True)
    return s, group_delay_from(s, ds)


# ---------------------------------------------------------------------------
# Element voltages and currents (component stress)
#
# CW steady state at every analysis frequency, by the same nodal analysis as the
# S-parameters. One port is driven by a generator delivering the given available
# power through the port's reference impedance R0 (peak EMF Vg = sqrt(8 P R0));
# each of the other two ports is terminated in its own load: R0, any R + jX, an
# open, a short or the impedance of a Touchstone file. Solving the node voltages
# gives the voltage across every element; within an L-C pair the current is
# shared by a series resonator (V_L = Z_L I, V_C = Z_C I) and the voltage by a
# tank (I_L = Y_L V, I_C = Y_C V). All phasors are peak values; rms = peak / √2.
# ---------------------------------------------------------------------------

PORT_LABELS = {1: "Port 1 (common)", 2: "Port 2", 3: "Port 3"}
VI_SHORT_OHM = 1e-9            # a "short" load: 1 nΩ (keeps the nodal matrix finite)
VI_LEAK_S = 1e-12              # 1 TΩ from every node to ground: no node can float


def dbm_to_watts(dbm):
    return 10 ** ((float(dbm) - 30.0) / 10.0)


def watts_to_dbm(w):
    return 10 * math.log10(max(float(w), 1e-30)) + 30.0


def eng_text(x, unit, digits=4):
    """Engineering notation: 12.34 mV, 1.234 A, 56.78 kV ..."""
    if x is None or not np.isfinite(x):
        return "—"
    if x == 0:
        return f"0 {unit}"
    for scale, pfx in ((1e9, "G"), (1e6, "M"), (1e3, "k"), (1.0, ""), (1e-3, "m"),
                       (1e-6, "µ"), (1e-9, "n"), (1e-12, "p")):
        if abs(x) >= scale * 0.99995:
            return f"{x / scale:.{digits}g} {pfx}{unit}"
    return f"{x:.{digits}g} {unit}"


def vi_part_list(lpf_els, hpf_els):
    """
    Every physical part with its place in the network: [dict(ref, kind 'L'/'C', arm
    0 = port-2 arm / 1 = port-3 arm, el (index in the arm), role, value)], in table order.
    """
    refs = part_refs(lpf_els, hpf_els)
    dup = design_kind_of(lpf_els, hpf_els) == "duplexer"
    out = []
    for arm, (elements, arm_refs) in enumerate(zip((lpf_els, hpf_els), refs)):
        for k, ((el_type, val), ref_list) in enumerate(zip(elements, arm_refs)):
            where = PART_ROLE.get(el_type, el_type.split("_")[0])
            if dup and el_type == "shunt_LC":
                where = "shunt"
            for ref, (kind, v) in zip(ref_list, element_parts(el_type, val)):
                out.append({"ref": ref, "kind": kind, "arm": arm, "el": k,
                            "role": f"{where} {kind}", "value": v, "type": el_type})
    return out


def element_vi(lpf_els, hpf_els, freqs_hz, r0, drive_port, p_avail_w, loads):
    """
    Voltages across and currents through every part with port drive_port (1, 2 or 3)
    driven at available power p_avail_w (W) from a generator of internal resistance r0.
    loads: {port: complex array of load impedances (np.inf = open)} for the two other
    ports. Returns {'parts': {ref: (V, I)}, 'v_port' (nf, 3), 'i_port' (nf, 3),
    'p_port' (nf, 3), 'p_in' (nf), 'p_loss' (nf), 'vg'} with peak phasors: i_port and
    p_port are the current and power flowing out of the network into each load, and
    for the driven port into the network from the generator.
    """
    f = np.atleast_1d(np.asarray(freqs_hz, dtype=float))
    omega = 2 * math.pi * np.where(f == 0, 1e-3, f)
    nf = omega.size
    stamps, port_nodes, n_nodes = [], [0], 1
    for elements in (lpf_els, hpf_els):
        node, arm = 0, []
        for el_type, val in elements:
            if el_type.startswith("series"):
                arm.append((node, n_nodes, el_type, val))
                node = n_nodes
                n_nodes += 1
            else:
                arm.append((node, None, el_type, val))
        stamps.append(arm)
        port_nodes.append(node)
    y_nodal = np.zeros((nf, n_nodes, n_nodes), dtype=complex)
    idx = np.arange(n_nodes)
    y_nodal[:, idx, idx] += VI_LEAK_S
    ys = []
    for arm in stamps:
        arm_y = []
        for a, b, el_type, val in arm:
            y = _element_admittance_vec(el_type, val, omega)
            arm_y.append(y)
            y_nodal[:, a, a] += y
            if b is not None:
                y_nodal[:, b, b] += y
                y_nodal[:, a, b] -= y
                y_nodal[:, b, a] -= y
        ys.append(arm_y)
    # terminations
    y_load = np.zeros((nf, 3), dtype=complex)
    for port in (1, 2, 3):
        if port == drive_port:
            y_load[:, port - 1] = 1.0 / r0
        else:
            z = np.broadcast_to(np.asarray(loads[port], dtype=complex), (nf,))
            with np.errstate(all="ignore"):
                yl = np.where(~np.isfinite(z), 0j,
                              1.0 / np.where(np.abs(z) < VI_SHORT_OHM, VI_SHORT_OHM, z))
            y_load[:, port - 1] = yl
        pn = port_nodes[port - 1]
        y_nodal[:, pn, pn] += y_load[:, port - 1]
    vg = math.sqrt(8.0 * p_avail_w * r0)                # peak EMF behind r0
    current = np.zeros((nf, n_nodes, 1), dtype=complex)
    current[:, port_nodes[drive_port - 1], 0] = vg / r0
    v = np.linalg.solve(y_nodal, current)[:, :, 0]

    parts = {}
    p_loss = np.zeros(nf)
    refs = part_refs(lpf_els, hpf_els)
    for arm, arm_y, arm_refs in zip(stamps, ys, refs):
        for (a, b, el_type, val), y, ref_list in zip(arm, arm_y, arm_refs):
            ve = v[:, a] - (v[:, b] if b is not None else 0.0)
            if is_pair(el_type):
                L, C = val
                zl = omega * L * _jq(part_q(L))
                yc = omega * C * _jq(part_q(C))
                if el_type.endswith("LCp"):            # tank: both see the voltage
                    vi = [(ve, ve / zl), (ve, ve * yc)]
                else:                                  # series resonator: shared current
                    i = ve * y
                    vi = [(i * zl, i), (i / yc, i)]
                qs = (part_q(L), part_q(C))
            else:
                vi = [(ve, ve * y)]
                qs = (part_q(val),)
            for ref, (vv, ii), q in zip(ref_list, vi, qs):
                parts[ref] = (vv, ii)
                if q:
                    p_loss += 0.5 * np.real(vv * np.conj(ii))
    v_port = v[:, port_nodes]
    i_port = v_port * y_load                            # out of the network into each load
    d = drive_port - 1
    i_port[:, d] = vg / r0 - v_port[:, d] / r0          # from the generator into the network
    p_port = 0.5 * np.real(v_port * np.conj(i_port))
    return {"parts": parts, "v_port": v_port, "i_port": i_port, "p_port": p_port,
            "p_in": p_port[:, d], "p_loss": p_loss, "vg": vg, "freq": f}


def vi_summary(lpf_els, hpf_els, freqs_hz, r0, drive_port, p_avail_w, load_fns, refine=True):
    """
    Worst case (maximum over the frequencies) of every part: peak voltage and current
    and the loss power (parts with a finite Q), each with its frequency. Maxima are
    refined on a fine grid around the sweep point where they occur, so a narrow
    resonance between sweep points is not missed. load_fns: {port: f(freqs_hz) -> Z
    array}. Returns (rows, data) with data as element_vi() plus 'freq'.
    """
    f = np.asarray(freqs_hz, dtype=float)

    def run(ff):
        return element_vi(lpf_els, hpf_els, ff, r0, drive_port, p_avail_w,
                          {p: fn(ff) for p, fn in load_fns.items()})

    res = run(f)
    if refine and f.size > 2:
        extra = []
        arrays = [np.abs(a) for vi in res["parts"].values() for a in vi]
        arrays += [np.abs(res["v_port"][:, k]) for k in range(3)]
        arrays += [res["p_port"][:, k] for k in range(3)]
        for arr in arrays:
            i = int(np.nanargmax(np.nan_to_num(arr, nan=-1.0)))
            a, b = f[max(i - 1, 0)], f[min(i + 1, f.size - 1)]
            if b > a > 0:
                extra.append(np.geomspace(a, b, 41))
        if extra:
            f = np.unique(np.concatenate([f] + extra))
            res = run(f)
    rows = []
    for part in vi_part_list(lpf_els, hpf_els):
        vv, ii = res["parts"][part["ref"]]
        av, ai = np.nan_to_num(np.abs(vv)), np.nan_to_num(np.abs(ii))
        q = part_q(part["value"])
        pl = np.nan_to_num(0.5 * np.real(vv * np.conj(ii))) if q else np.zeros(f.size)
        iv, ii_, ip = int(np.argmax(av)), int(np.argmax(ai)), int(np.argmax(pl))
        rows.append(dict(part, v_pk=float(av[iv]), f_v=float(f[iv]), i_pk=float(ai[ii_]),
                         f_i=float(f[ii_]), p_loss=float(max(pl[ip], 0.0)),
                         f_p=float(f[ip])))
    res["freq"] = f
    return rows, res


VI_RANGE_POINTS = 401           # analysis points per frequency range (then refined at maxima)


def vi_range_grid(f_lo_hz, f_hi_hz, n=VI_RANGE_POINTS):
    """Analysis frequencies of one range, both edges included."""
    return np.linspace(float(f_lo_hz), float(f_hi_hz), int(n))


def vi_ranges(lpf_els, hpf_els, grids_hz, r0, drive_port, p_avail_w, load_fns):
    """
    Worst-case voltages and currents over one or more separate frequency ranges, for
    example the low and the high operating band of a diplexer, leaving out the
    crossover region between them. grids_hz is a list of frequency arrays, one per
    range. Each range is analyzed (and its maxima refined) on its own, so a refinement
    never reaches outside its range. Returns (rows, data, per_range): rows are the
    worst case of each part over all ranges (with the frequency of each maximum), data
    is element_vi()'s output for all ranges joined (a NaN row between ranges, so plots
    break there), and per_range is [(rows, data)] for each range.
    """
    per_range = [vi_summary(lpf_els, hpf_els, g, r0, drive_port, p_avail_w, load_fns)
                 for g in grids_hz]
    if len(per_range) == 1:
        rows, data = per_range[0]
        return rows, data, per_range
    rows = []
    for k, base in enumerate(per_range[0][0]):
        cand = [pr[0][k] for pr in per_range]
        best = dict(base)
        for val, fk in (("v_pk", "f_v"), ("i_pk", "f_i"), ("p_loss", "f_p")):
            win = max(cand, key=lambda r: r[val])
            best[val], best[fk] = win[val], win[fk]
        rows.append(best)

    def join(arrs):
        out = []
        for i, a in enumerate(arrs):
            if i:
                gap = np.full((1,) + a.shape[1:], np.nan, dtype=a.dtype)
                out.append(gap)
            out.append(a)
        return np.concatenate(out)

    datas = [pr[1] for pr in per_range]
    data = {"parts": {ref: tuple(join([d["parts"][ref][j] for d in datas]) for j in (0, 1))
                      for ref in datas[0]["parts"]},
            "vg": datas[0]["vg"]}
    for key in ("v_port", "i_port", "p_port", "p_in", "p_loss", "freq"):
        data[key] = join([np.asarray(d[key]) for d in datas])
    return rows, data, per_range


VI_GAP_POINTS = 201             # analysis points between two ranges (the crossover region)
VI_VIEWS = (("sweep", "Entire sweep"), ("both", "Both ranges"), ("r1", "Range 1 only"),
            ("r2", "Range 2 only"))


def vi_sweep_grid(grids_hz):
    """One sweep from the low end of range 1 to the high end of range 2: each range's own
    grid plus VI_GAP_POINTS between them. One range: its grid."""
    if len(grids_hz) < 2:
        return np.asarray(grids_hz[0], dtype=float)
    g1, g2 = grids_hz[0], grids_hz[-1]
    gap = np.linspace(float(g1[-1]), float(g2[0]), VI_GAP_POINTS)
    return np.unique(np.concatenate([g1, gap, g2]))


def vi_views(lpf_els, hpf_els, grids_hz, r0, drive_port, p_avail_w, load_fns, sweep_hz=None):
    """
    The worst-case views of a voltage / current analysis. grids_hz: one or two range grids;
    sweep_hz: the whole sweep (default vi_sweep_grid(grids_hz)). Returns {key: view} with
    view = {'rows', 'data' (the active frequencies, for summaries and marker levels),
    'plot' (what is plotted), 'spans' (active (lo, hi) Hz), 'inactive' ((lo, hi) Hz shown
    gray, no maxima)}:
      'sweep'  the whole sweep active (always);
      'both'   only the two ranges active, the region between them inactive;
      'r1', 'r2'  one range, plotted alone (two ranges only).
    Maxima are searched (and refined) only inside the active spans.
    """
    full = vi_sweep_grid(grids_hz) if sweep_hz is None else np.asarray(sweep_hz, dtype=float)
    rows_w, data_w = vi_summary(lpf_els, hpf_els, full, r0, drive_port, p_avail_w, load_fns)
    views = {"sweep": {"rows": rows_w, "data": data_w, "plot": data_w,
                       "spans": [(float(full[0]), float(full[-1]))], "inactive": []}}
    if len(grids_hz) == 2:
        rows_b, data_b, per = vi_ranges(lpf_els, hpf_els, grids_hz, r0, drive_port, p_avail_w,
                                        load_fns)
        rr = [(float(g[0]), float(g[-1])) for g in grids_hz]
        views["both"] = {"rows": rows_b, "data": data_b, "plot": data_w, "spans": rr,
                         "inactive": [(rr[0][1], rr[1][0])]}
        for k, key in enumerate(("r1", "r2")):
            views[key] = {"rows": per[k][0], "data": per[k][1], "plot": per[k][1],
                          "spans": [rr[k]], "inactive": []}
    return views


def vi_in_spans(f_mhz, spans_mhz):
    """True when f lies in one of the (lo, hi) MHz spans (edges included)."""
    return any(a * (1 - 1e-9) <= f_mhz <= b * (1 + 1e-9) for a, b in spans_mhz)


def vi_range_text(ranges_hz):
    """'3.5–7.3 and 14–29 MHz'"""
    parts = [f"{a / 1e6:g}–{b / 1e6:g}" for a, b in ranges_hz]
    return " and ".join(parts) + " MHz"


# Touchstone loads (.s1p: reflection; .s2p etc.: S11 with the other ports in their reference)
_TS_MULT = {"HZ": 1.0, "KHZ": 1e3, "MHZ": 1e6, "GHZ": 1e9}


def read_touchstone(path):
    """Touchstone v1 / simple v2 S-parameter file -> (freq Hz, S [F, n, n], z0)"""
    m = re.search(r"\.s(\d+)p$", path.lower())
    nports = int(m.group(1)) if m else None
    unit, fmt, z0 = "GHZ", "MA", 50.0
    order_12_21 = False
    nums = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.split("!")[0].strip()
            if not line:
                continue
            if line.startswith("#"):
                toks = line[1:].upper().split()
                for i, tkn in enumerate(toks):
                    if tkn in _TS_MULT:
                        unit = tkn
                    elif tkn in ("MA", "DB", "RI"):
                        fmt = tkn
                    elif tkn == "R" and i + 1 < len(toks):
                        z0 = float(toks[i + 1])
                    elif tkn in ("Y", "Z", "H", "G"):
                        raise ValueError(f"Only S-parameter files are supported (found '{tkn}').")
                continue
            if line.startswith("["):
                kw = line.upper()
                if kw.startswith("[NUMBER OF PORTS]"):
                    nports = int(kw.split("]")[1])
                elif kw.startswith("[TWO-PORT DATA ORDER]"):
                    order_12_21 = "12_21" in kw
                elif kw.startswith("[REFERENCE]"):
                    vals = kw.split("]")[1].split()
                    if vals:
                        z0 = float(vals[0])
                continue
            nums.extend(float(x) for x in line.split())
    if nports is None:
        raise ValueError("Cannot determine the port count (use a .sNp file name).")
    per_row = 1 + 2 * nports * nports
    data = np.asarray(nums)
    if data.size == 0 or data.size % per_row:
        raise ValueError("The data do not match the port count.")
    data = data.reshape(-1, per_row)
    freq = data[:, 0] * _TS_MULT[unit]
    a, b = data[:, 1::2], data[:, 2::2]
    if fmt == "RI":
        sv = a + 1j * b
    elif fmt == "MA":
        sv = a * np.exp(1j * np.deg2rad(b))
    else:
        sv = 10 ** (a / 20) * np.exp(1j * np.deg2rad(b))
    S = sv.reshape(-1, nports, nports)
    if nports == 2 and not order_12_21:
        S = S.transpose(0, 2, 1)
    order = np.argsort(freq)
    return freq[order], S[order], z0


class TouchstoneLoad:
    """Load impedance from a Touchstone file: Z = Z0 (1 + S11) / (1 - S11), S11 interpolated
    (real and imaginary parts) between the file's frequencies"""
    def __init__(self, path):
        self.path = path
        self.freq, S, self.z0 = read_touchstone(path)
        self.nports = S.shape[1]
        self.s11 = S[:, 0, 0]
        if self.freq.size < 1:
            raise ValueError("The file has no data points.")

    def covers(self, f):
        f = np.asarray(f, dtype=float)
        return (f >= self.freq[0] * (1 - 1e-9)) & (f <= self.freq[-1] * (1 + 1e-9))

    def __call__(self, f):
        f = np.asarray(f, dtype=float)
        g = np.interp(f, self.freq, self.s11.real) + 1j * np.interp(f, self.freq, self.s11.imag)
        with np.errstate(all="ignore"):
            z = self.z0 * (1 + g) / (1 - g)
        return np.where(np.abs(1 - g) < 1e-12, complex(np.inf, 0), z)

    def describe(self):
        return (f"{os.path.basename(self.path)}: {self.nports}-port, {self.freq.size} points, "
                f"{self.freq[0] / 1e6:g}–{self.freq[-1] / 1e6:g} MHz, Z0 = {self.z0:g} Ω"
                + ("" if self.nports == 1 else " (S11, other ports terminated in Z0)"))


def load_text(z):
    """'50 Ω', '25 + j10 Ω', 'open', 'short'"""
    if not np.isfinite(z):
        return "open"
    if abs(z) < VI_SHORT_OHM * 1.0001:
        return "short"
    if abs(z.imag) < 1e-12:
        return f"{z.real:g} Ω"
    return f"{z.real:g} {'+' if z.imag >= 0 else '−'} j{abs(z.imag):g} Ω"


TOUCHSTONE_FORMATS = ("MA", "RI", "DB")


def _touchstone_pair(s, data_format):
    """One S-parameter as the two numbers of a Touchstone data pair."""
    if data_format == "RI":
        return f" {s.real: .9e} {s.imag: .9e}"
    angle = math.degrees(cmath.phase(s))
    if data_format == "DB":
        db = 20 * math.log10(max(abs(s), 1e-30))       # an exact notch would be -inf
        return f" {db: 14.6f} {angle: 10.4f}"
    return f" {abs(s): .9e} {angle: 10.4f}"           # MA


def export_touchstone(filename, fc_mhz, r0, order, response_type, ripple_db, freq_range_mhz,
                      crossover="3db", series="exact", stopband_db=40.0, data_format="MA",
                      q_inductor=None, q_capacitor=None, q_overrides=None, band=None,
                      elements=None):
    """
    Writes the 3-port Touchstone file. series = "exact", "E24", "E48" or "E96" chooses
    whether the S-parameters are computed with exact or standard part values.
    data_format chooses how each S-parameter is written:
      "MA" - magnitude and angle (degrees), the default
      "RI" - real and imaginary parts
      "DB" - magnitude in dB (20 log10 |S|) and angle (degrees)
    q_inductor / q_capacitor / q_overrides set the component Q for the analysis
    (constant-Q model, None = ideal); they do not change the part values.
    band = (f1_mhz, f2_mhz) makes it a band-pass / band-stop duplexer between those
    band edges (fc_mhz is then not used). fc_mhz = (f_lp, f_hp) gives a diplexer with
    separate low-pass and high-pass cutoffs. elements = (arm 2, arm 3) uses those exact
    element lists instead of synthesizing them (a band-pass / band-pass duplexer, with
    band = (f1, f2, f3, f4)).
    """
    data_format = data_format.upper()
    if data_format not in TOUCHSTONE_FORMATS:
        raise ValueError(f"data_format must be one of {TOUCHSTONE_FORMATS}.")
    fc_mhz, split = split_fc(fc_mhz)
    fc_hz = fc_mhz * 1e6
    series = _part_mode(series)
    if elements is not None:
        lpf_els, hpf_els = elements
    elif band:
        lpf_els, hpf_els = calculate_duplexer_elements(band[0] * 1e6, band[1] * 1e6, r0, order,
                                                       response_type, ripple_db, crossover,
                                                       stopband_db)
    else:
        lpf_els, hpf_els = calculate_diplexer_elements(
            split[0] * 1e6 if split else fc_hz, r0, order, response_type, ripple_db, crossover,
            stopband_db, split[1] * 1e6 if split else None)
    names = arm_names(lpf_els, hpf_els)
    bpbp = design_kind_of(lpf_els, hpf_els) == "bpbp"
    kind_txt = ("Duplexer (band-pass / band-pass)" if bpbp else
                "Duplexer (band-pass / band-stop)" if band else "Diplexer")
    freq_txt = (band_text(lpf_els, hpf_els, None, *band) if band
                else f"Cutoff Frequencies: {cutoff_text(*split)}" if split
                else f"Crossover Freq: {fc_mhz:.2f} MHz")
    lpf_els = standardize_elements(lpf_els, series)
    hpf_els = standardize_elements(hpf_els, series)
    lpf_els, hpf_els = apply_component_q(lpf_els, hpf_els, q_inductor, q_capacitor, q_overrides)
    lossy = has_losses(lpf_els, hpf_els)
    parts_txt = "exact values" if series == "exact" else f"nearest {series} values"
    fixed_txt = fixed_parts_text(lpf_els, hpf_els)
    cross_txt = ("3 dB point at crossover" if crossover == "3db"
                 else "ripple edge at crossover")
    if band or bpbp:
        cross_txt = ("3 dB points at the band edges" if crossover == "3db"
                     else "ripple edges at the band edges")
    elif split:
        cross_txt = ("3 dB point at each arm's cutoff" if crossover == "3db"
                     else "ripple edge at each arm's cutoff")

    print("=" * 60)
    print(f" DESIGN: {kind_txt}" if bpbp else
          f" DESIGN: {order}-Order {response_type.upper()} {kind_txt}")
    if response_type.lower() in ("chebyshev", "elliptic") and not bpbp:
        print(f" Passband Ripple: {ripple_db:.2f} dB ({cross_txt})")
    if response_type.lower() == "elliptic":
        print(f" Stopband Attenuation: {stopband_db:.1f} dB")
    print(f" {freq_txt} | Impedance: {r0} Ohms")
    if lossy:
        print(" " + q_summary(q_inductor, q_capacitor, q_overrides))
    print("=" * 60)
    print(f"\nPhysical Values ({parts_txt}):")
    pair_txt = {"shunt_LC": (("shunt series resonator", "+", "resonant at") if band else
                             ("shunt trap", "+", "notch")),
                "series_LC": ("series resonator", "+", "resonant at"),
                "shunt_LCp": ("shunt tank", "||", "resonant at"),
                "series_LCp": ("series tank", "||", "resonant at")}
    for label, els in ((f" [{names['s2']} Path Elements]", lpf_els),
                       (f"\n [{names['s3']} Path Elements]", hpf_els)):
        print(label)
        for idx, (el, val) in enumerate(els, 1):
            if is_pair(el):
                what, join, res = pair_txt[el]
                print(f"  {what} {idx}: {val[0]*1e9:.3f} nH {join} {val[1]*1e12:.3f} pF "
                      f"({res} {trap_notch_hz(val)/1e6:.3f} MHz)")
                continue
            is_l = el.endswith("_L")
            unit = "nH" if is_l else "pF"
            scale = 1e9 if is_l else 1e12
            print(f"  {el.replace('_', ' ')} {idx}: {val*scale:.3f} {unit}")
    print("=" * 60)

    with open(filename, 'w') as f:
        if bpbp:
            f.write(f"! BP/BP Duplexer Network: {response_type}\n")
        else:
            f.write(f"! {order}-Order {response_type.upper()} "
                    f"{'BP/BS Duplexer' if band else 'LPF/HPF Diplexer'} Network\n")
        f.write(f"! Generated by {PROGRAM_NAME} {__version__} ({REVISION_DATE})\n")
        if response_type.lower() in ("chebyshev", "elliptic") and not bpbp:
            f.write(f"! Passband Ripple: {ripple_db:.2f} dB ({cross_txt})\n")
        if response_type.lower() == "elliptic":
            f.write(f"! Stopband Attenuation: {stopband_db:.1f} dB\n")
        f.write(f"! {freq_txt if band or split else f'Crossover Frequency: {fc_mhz:.2f} MHz'}, "
                f"System Impedance: {r0} Ohms\n")
        f.write(f"! Component values: {parts_txt}\n")
        if fixed_txt:
            f.write(f"! Part values entered by hand (used as entered): {fixed_txt}\n")
        f.write(f"! {q_summary(q_inductor, q_capacitor, q_overrides)}\n")
        f.write(f"! Port Map: Port 1 = Common, Port 2 = {names['p2']} Out, "
                f"Port 3 = {names['p3']} Out\n")
        f.write({"MA": "! Data: magnitude, angle (degrees)\n",
                 "RI": "! Data: real, imaginary\n",
                 "DB": "! Data: magnitude (dB), angle (degrees)\n"}[data_format])
        f.write("! Each frequency: rows S11 S12 S13 / S21 S22 S23 / S31 S32 S33\n")
        f.write(f"# MHz S {data_format} R {r0:g}\n")

        for f_mhz in freq_range_mhz:
            if f_mhz == 0:
                f_mhz = 1e-4
            s_mat = compute_full_3port_s_matrix(lpf_els, hpf_els, f_mhz * 1e6, r0)

            row_str = f"{f_mhz:<14.6f}"
            for i in range(3):
                line = "".join(_touchstone_pair(s_mat[i, j], data_format) for j in range(3))
                row_str += (line if i == 0 else " " * 14 + line) + "\n"
            f.write(row_str)

    print(f"\n[Success] Touchstone network ({data_format} format) exported to: {filename}\n")


# =============================================================================
# Schematic drawing
# =============================================================================

E24 = [1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0,
       3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1]


E48 = [1.00, 1.05, 1.10, 1.15, 1.21, 1.27, 1.33, 1.40, 1.47, 1.54, 1.62, 1.69,
       1.78, 1.87, 1.96, 2.05, 2.15, 2.26, 2.37, 2.49, 2.61, 2.74, 2.87, 3.01,
       3.16, 3.32, 3.48, 3.65, 3.83, 4.02, 4.22, 4.42, 4.64, 4.87, 5.11, 5.36,
       5.62, 5.90, 6.19, 6.49, 6.81, 7.15, 7.50, 7.87, 8.25, 8.66, 9.09, 9.53]

E96 = [1.00, 1.02, 1.05, 1.07, 1.10, 1.13, 1.15, 1.18, 1.21, 1.24, 1.27, 1.30,
       1.33, 1.37, 1.40, 1.43, 1.47, 1.50, 1.54, 1.58, 1.62, 1.65, 1.69, 1.74,
       1.78, 1.82, 1.87, 1.91, 1.96, 2.00, 2.05, 2.10, 2.15, 2.21, 2.26, 2.32,
       2.37, 2.43, 2.49, 2.55, 2.61, 2.67, 2.74, 2.80, 2.87, 2.94, 3.01, 3.09,
       3.16, 3.24, 3.32, 3.40, 3.48, 3.57, 3.65, 3.74, 3.83, 3.92, 4.02, 4.12,
       4.22, 4.32, 4.42, 4.53, 4.64, 4.75, 4.87, 4.99, 5.11, 5.23, 5.36, 5.49,
       5.62, 5.76, 5.90, 6.04, 6.19, 6.34, 6.49, 6.65, 6.81, 6.98, 7.15, 7.32,
       7.50, 7.68, 7.87, 8.06, 8.25, 8.45, 8.66, 8.87, 9.09, 9.31, 9.53, 9.76]

E_SERIES = {"E24": E24, "E48": E48, "E96": E96}
PART_VALUE_MODES = ("exact", "E24", "E48", "E96")


def nearest_standard(value, series="E24"):
    """Nearest value from an E-series ("E24" = 5%, "E48" = 2%, "E96" = 1%), any units."""
    if value <= 0:
        return value
    decade = 10 ** math.floor(math.log10(value))
    candidates = [m * decade for m in E_SERIES[series]] + [10 * decade]
    return min(candidates, key=lambda c: abs(math.log(c / value)))


def nearest_e24(value):
    """Nearest E24 standard value (any units)."""
    return nearest_standard(value, "E24")


def nearest_e48(value):
    """Nearest E48 standard value (any units)."""
    return nearest_standard(value, "E48")


def nearest_e96(value):
    """Nearest E96 standard value (any units)."""
    return nearest_standard(value, "E96")


def _part_mode(series=None, e24=False):
    """Resolves the part-value mode; e24=True is kept for older callers."""
    if series is None:
        series = "E24" if e24 else "exact"
    if series not in PART_VALUE_MODES:
        raise ValueError(f"series must be one of {PART_VALUE_MODES}.")
    return series


def standard_part_value(el_type, value, series):
    """
    Rounds an L (H) or C (F) to the E-series in nH / pF terms; 'exact' passes
    through. A 'shunt_LC' trap value (L, C) has each part rounded separately.
    """
    if series == "exact":
        return value
    if is_pair(el_type):
        return (standard_part_value("x_L", value[0], series),
                standard_part_value("x_C", value[1], series))
    if part_fixed(value):                                   # user-entered: as entered
        return value
    scale = 1e9 if el_type.endswith("_L") else 1e12
    return with_q(nearest_standard(value * scale, series) / scale, part_q(value))   # keeps Q


def standardize_elements(elements, series):
    """Returns a copy of an element list with values rounded to an E-series."""
    return [(t, standard_part_value(t, v, series)) for t, v in elements]


def element_parts(el_type, value):
    """
    Splits an element into its physical parts: [(kind, value)] with kind "L"
    or "C". A pair element (a trap, resonator or tank) gives two parts, its
    inductor then its capacitor.
    """
    if is_pair(el_type):
        return [("L", value[0]), ("C", value[1])]
    return [("L" if el_type.endswith("_L") else "C", value)]


def part_refs(lpf_els, hpf_els):
    """
    Reference designators (L1, C1, ...) for every part, numbered through the
    low-pass arm and then the high-pass arm. Returns (lpf_refs, hpf_refs), one
    list of designators per element. Shared by the schematic, the SPICE
    netlist and the GUI tables so they always agree.
    """
    counters = {"L": 0, "C": 0}
    out = []
    for elements in (lpf_els, hpf_els):
        arm = []
        for el_type, val in elements:
            refs = []
            for kind, _ in element_parts(el_type, val):
                counters[kind] += 1
                refs.append(f"{kind}{counters[kind]}")
            arm.append(refs)
        out.append(arm)
    return out[0], out[1]


def apply_component_q(lpf_els, hpf_els, q_inductor=None, q_capacitor=None, overrides=None):
    """
    Element lists whose part values carry a Q for the analysis (QValue): an
    individual override by designator if given (math.inf = ideal), otherwise
    the global Q for inductors or capacitors (None = ideal). The values
    themselves are unchanged. Returns (lpf, hpf).
    """
    overrides = overrides or {}
    lpf_refs, hpf_refs = part_refs(lpf_els, hpf_els)

    def q_of(ref, kind):
        return overrides.get(ref, q_inductor if kind == "L" else q_capacitor)

    out = []
    for elements, refs in ((lpf_els, lpf_refs), (hpf_els, hpf_refs)):
        arm = []
        for (el_type, val), ref_list in zip(elements, refs):
            if is_pair(el_type):
                arm.append((el_type, (with_q(val[0], q_of(ref_list[0], "L")),
                                      with_q(val[1], q_of(ref_list[1], "C")))))
            else:
                kind = "L" if el_type.endswith("_L") else "C"
                arm.append((el_type, with_q(val, q_of(ref_list[0], kind))))
        out.append(arm)
    return out[0], out[1]


def parse_part_value(text, kind):
    """A part value typed by the user, in henries (kind 'L') or farads ('C'): a number with
    an optional prefix and unit, e.g. '1.25uH', '1.25 µH', '330p', '0.33nF', '82e-9'. A bare
    number is nH for an inductor and pF for a capacitor (below 0.001: H or F). Raises
    ValueError."""
    t = str(text).strip().replace("µ", "u").replace("μ", "u").replace(" ", "")
    m = re.fullmatch(r"([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)([pnumfPNUMF]?)([hHfF]?)", t)
    if not m:
        raise ValueError(f"'{text}' is not a value (e.g. 1.25uH, 330pF, or a number in "
                         f"{'nH' if kind == 'L' else 'pF'})")
    num, prefix, unit = m.groups()
    if unit and unit.upper() != ("H" if kind == "L" else "F"):
        raise ValueError(f"an {'inductor' if kind == 'L' else 'capacitor'} value needs "
                         f"{'H' if kind == 'L' else 'F'}, not {unit}")
    if prefix and not unit and prefix in "fF" and kind == "C":
        prefix, unit = "", "F"                  # '1F' read as farads, not femto
    v = float(num)
    if prefix:
        v *= {"f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6, "m": 1e-3}[prefix.lower()]
    elif not unit and abs(v) >= 1e-3:
        v *= 1e-9 if kind == "L" else 1e-12     # bare number: nH / pF (82e-9: henries)
    if not (math.isfinite(v) and v > 0):
        raise ValueError("the value must be positive")
    return v


def apply_value_overrides(lpf_els, hpf_els, overrides=None):
    """
    Element lists with the user-entered part values (designator -> H or F) put in place
    of the designed ones, as fixed values (used as entered in every part-value mode).
    Designators that do not exist are ignored. Returns (lpf, hpf).
    """
    if not overrides:
        return list(lpf_els), list(hpf_els)
    lpf_refs, hpf_refs = part_refs(lpf_els, hpf_els)
    out = []
    for elements, refs in ((lpf_els, lpf_refs), (hpf_els, hpf_refs)):
        arm = []
        for (el_type, val), ref_list in zip(elements, refs):
            if is_pair(el_type):
                arm.append((el_type, tuple(fixed_value(overrides[r]) if r in overrides else v
                                           for r, v in zip(ref_list, val))))
            else:
                r = ref_list[0]
                arm.append((el_type, fixed_value(overrides[r]) if r in overrides else val))
        out.append(arm)
    return out[0], out[1]


def fixed_parts_text(lpf_els, hpf_els):
    """'L1 = 1.250 uH, C3 = 330.0 pF' for the user-entered parts, or ''."""
    out = []
    for elements, refs in zip((lpf_els, hpf_els), part_refs(lpf_els, hpf_els)):
        for (el, val), ref_list in zip(elements, refs):
            for r, (k, v) in zip(ref_list, element_parts(el, val)):
                if part_fixed(v):
                    out.append(f"{r} = {format_component('x_' + k, v).replace('µ', 'u')}")
    return ", ".join(out)


def has_losses(lpf_els, hpf_els):
    """True if any part in the element lists carries a finite Q."""
    for el_type, val in list(lpf_els) + list(hpf_els):
        for v in (val if is_pair(el_type) else (val,)):
            if part_q(v):
                return True
    return False


def q_summary(q_inductor=None, q_capacitor=None, overrides=None):
    """One line describing the component Q used, for file headers and the GUI."""
    def txt(q):
        return "ideal" if q is None or q == math.inf else f"{q:g}"
    out = f"Component Q (constant-Q model): inductors {txt(q_inductor)}, capacitors {txt(q_capacitor)}"
    if overrides:
        out += "; individual: " + ", ".join(f"{k}={txt(v)}" for k, v in sorted(
            overrides.items(), key=lambda kv: (kv[0][0], int(kv[0][1:]) if kv[0][1:].isdigit() else 0)))
    return out


def trap_notch_hz(value):
    """Resonant (notch) frequency of a series-LC trap value (L, C)."""
    return 1.0 / (2 * math.pi * math.sqrt(value[0] * value[1]))


def _component_unit(el_type, value):
    """(scale, unit) for an L in henries or a C in farads: nH below 1 µH, else µH;
    pF below 1 nF, else nF."""
    if el_type.endswith('_L'):
        return (1e9, "nH") if value < 1e-6 * (1 - 1e-9) else (1e6, "µH")
    return (1e12, "pF") if value < 1e-9 * (1 - 1e-9) else (1e9, "nF")


def format_component(el_type, value, e24=False, series=None, precise=False):
    """
    Engineering-unit string for an L (henries) or C (farads); el_type ends in _L or _C.
    With an E series the value is rounded first and the unit chosen for the rounded
    value, so 1183 nH reads 1.2 µH (never 1.2e+03 nH). precise=True gives the exact
    value to 1 pH / 1 fF (as the component tables show it); otherwise 4 digits.
    """
    series = _part_mode(series, e24)
    if series != "exact" and part_fixed(value):            # a user-entered value: as is
        scale, unit = _component_unit(el_type, value)
        return f"{value * scale:.4g} {unit}"
    if series != "exact":
        base, _ = _component_unit(el_type, 0.0)            # nH or pF: the E-series grid
        value = nearest_standard(value * base, series) / base
        scale, unit = _component_unit(el_type, value)
        return f"{value * scale:.3g} {unit}"
    scale, unit = _component_unit(el_type, value)
    v = value * scale
    if precise:
        return f"{v:.{3 if unit in ('nH', 'pF') else 6}f} {unit}"
    decimals = max(0, 3 - math.floor(math.log10(v))) if v > 0 else 0
    return f"{v:.{decimals}f} {unit}"


_SYM = 0.62      # length of a component body along its axis
_LW = 1.6        # line width
_INK = "black"


def _line(ax, xs, ys):
    ax.plot(xs, ys, color=_INK, lw=_LW, solid_capstyle="round", zorder=2)


def _dot(ax, x, y):
    ax.plot(x, y, "o", color=_INK, ms=5.5, zorder=3)


def _ground(ax, x, y):
    _line(ax, [x, x], [y, y - 0.12])
    for i, half in enumerate((0.22, 0.14, 0.06)):
        yy = y - 0.12 - i * 0.07
        _line(ax, [x - half, x + half], [yy, yy])


def _inductor(ax, x, y, horizontal=True, length=_SYM, humps=4):
    """Coil of semicircular humps centered at (x, y)."""
    r = length / (2 * humps)
    t = np.linspace(np.pi, 0, 30)
    pts_a, pts_b = [], []
    for k in range(humps):
        c = -length / 2 + r * (2 * k + 1)
        pts_a.extend(c + r * np.cos(t))
        pts_b.extend(r * 1.15 * np.sin(t))
    a, b = np.array(pts_a), np.array(pts_b)
    if horizontal:
        ax.plot(x + a, y + b, color=_INK, lw=_LW, zorder=2)
    else:
        ax.plot(x + b, y - a, color=_INK, lw=_LW, zorder=2)


def _capacitor(ax, x, y, horizontal=True, gap=0.09, plate=0.36):
    if horizontal:
        for dx in (-gap, gap):
            _line(ax, [x + dx, x + dx], [y - plate / 2, y + plate / 2])
    else:
        for dy in (-gap, gap):
            _line(ax, [x - plate / 2, x + plate / 2], [y + dy, y + dy])


def _component(ax, kind, x0, y0, x1, y1):
    """Draws a component (with leads) between two points on one axis."""
    horizontal = abs(y1 - y0) < 1e-9
    xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
    body = _SYM if kind == "L" else 0.18
    if horizontal:
        _line(ax, [x0, xm - body / 2], [y0, y0])
        _line(ax, [xm + body / 2, x1], [y0, y0])
    else:
        top, bot = max(y0, y1), min(y0, y1)
        _line(ax, [x0, x0], [top, ym + body / 2])
        _line(ax, [x0, x0], [ym - body / 2, bot])
    if kind == "L":
        _inductor(ax, xm, ym, horizontal)
    else:
        _capacitor(ax, xm, ym, horizontal)
    return xm, ym


def _port(ax, x, y, text, side):
    ax.plot(x, y, "o", ms=9, mfc="white", mec=_INK, mew=_LW, zorder=4)
    ha = "right" if side == "left" else "left"
    dx = -0.18 if side == "left" else 0.18
    ax.text(x + dx, y, text, ha=ha, va="center", fontsize=9.5, linespacing=1.3)


# Names of the two arms of each design kind
ARM_NAMES = {
    "diplexer": {"p2": "Low-pass", "p3": "High-pass", "s2": "LPF", "s3": "HPF",
                 "a2": "low-pass", "a3": "high-pass"},
    "duplexer": {"p2": "Band-pass", "p3": "Band-stop", "s2": "BPF", "s3": "BSF",
                 "a2": "band-pass", "a3": "band-stop"},
    "bpbp": {"p2": "Band-pass 1", "p3": "Band-pass 2", "s2": "BPF1", "s3": "BPF2",
             "a2": "band-pass 1", "a3": "band-pass 2"},
}


def design_kind_of(lpf_els, hpf_els):
    """'bpbp' if both arms are band-pass ladders, 'duplexer' for a band-pass / band-stop
    pair, else 'diplexer'."""
    if any(t in ("series_LC", "shunt_LCp") for t, _ in hpf_els):
        return "bpbp"
    band = ("series_LC", "shunt_LCp", "series_LCp")
    return "duplexer" if any(t in band for t, _ in list(lpf_els) + list(hpf_els)) else "diplexer"


def arm_center_hz(elements):
    """Band center of a band-pass arm: the resonance of its last pair (never retuned)."""
    return trap_notch_hz(elements[-1][1])


def arm_names(lpf_els, hpf_els):
    return ARM_NAMES[design_kind_of(lpf_els, hpf_els)]


def band_text(lpf_els, hpf_els, fc_mhz, f1_mhz=None, f2_mhz=None, f3_mhz=None, f4_mhz=None):
    """'Crossover 145 MHz' for a diplexer ('Cutoffs LP 140 / HP 150 MHz' when fc_mhz is a
    pair); 'Band 90 - 110 MHz (f0 99.5 MHz)' for a duplexer (band edges from f1/f2 if
    given, else only the center is known)."""
    fc_mhz, split = split_fc(fc_mhz)
    if design_kind_of(lpf_els, hpf_els) == "bpbp":
        if f4_mhz:
            return f"Bands {f1_mhz:g} - {f2_mhz:g} / {f3_mhz:g} - {f4_mhz:g} MHz"
        return (f"Band centers {arm_center_hz(lpf_els) / 1e6:.5g} / "
                f"{arm_center_hz(hpf_els) / 1e6:.5g} MHz")
    if design_kind_of(lpf_els, hpf_els) == "duplexer":
        if f1_mhz and f2_mhz:
            return (f"Band edges {f1_mhz:g} - {f2_mhz:g} MHz "
                    f"(f0 {math.sqrt(f1_mhz * f2_mhz):.5g} MHz)")
        return f"Center {fc_mhz:.5g} MHz"
    if split:
        return f"Cutoffs {cutoff_text(*split)}"
    return f"Crossover {fc_mhz:g} MHz"


def draw_schematic(ax, lpf_els, hpf_els, r0=50.0, title=None, e24=False, series=None):
    """
    Draws the diplexer (or duplexer) schematic on a matplotlib Axes.
    Port 1 (common) at left; the low-pass (band-pass) arm on top to Port 2 and
    the high-pass (band-stop) arm below to Port 3.
    series = "exact" (default), "E24", "E48" or "E96" chooses the value labels;
    e24=True is the same as series="E24".
    """
    ax.clear()
    ax.set_aspect("equal")
    ax.axis("off")
    series = _part_mode(series, e24)
    names = arm_names(lpf_els, hpf_els)
    kind = design_kind_of(lpf_els, hpf_els)
    duplexer = kind in ("duplexer", "bpbp")

    # E-series tolerance on its own line under each value; none for exact values
    tol = SERIES_TOL_PCT.get(series) if series != "exact" else None
    extra = 0.35 if tol else 0.0                 # room for the extra label line

    all_els = list(lpf_els) + list(hpf_els)
    has_trap = any(t == "shunt_LC" for t, _ in all_els)
    tank_h = 1.0 + 2.0 * extra                   # height of a series L||C tank
    shunt_len = (2.3 + extra * (1.0 if duplexer else 2.0)) if has_trap else 1.25  # L over C
    bot_tanks = any(t == "series_LCp" for t, _ in hpf_els)
    top_tanks = any(t == "series_LCp" for t, _ in lpf_els)
    y_bot = 0.0
    y_top = 1.75 + 1.7 * extra + shunt_len + (tank_h + 0.9 if bot_tanks else 0.0)
    step_series = 2.45 if has_trap else 1.5      # room for the trap's labels
    x_split = 0.9
    x_start = 1.5

    # Common port and the split into the two arms
    y_mid = (y_top + y_bot) / 2
    _port(ax, 0.0, y_mid, f"Port 1\nCommon\n{r0:g} Ω", "left")
    _line(ax, [0.0, x_split], [y_mid, y_mid])
    _dot(ax, x_split, y_mid)
    _line(ax, [x_split, x_split], [y_bot, y_top])
    _line(ax, [x_split, x_start], [y_top, y_top])
    _line(ax, [x_split, x_start], [y_bot, y_bot])

    lpf_refs, hpf_refs = part_refs(lpf_els, hpf_els)
    x_end = 0
    arms = ((lpf_els, lpf_refs, y_top, f"Port 2\n{names['p2']} out", names["p2"].upper(),
             top_tanks),
            (hpf_els, hpf_refs, y_bot, f"Port 3\n{names['p3']} out", names["p3"].upper(),
             bot_tanks))

    def label(ref, kind, v, inline=False):
        txt = f"{ref}\n{format_component('x_' + kind, v, series=series)}"
        if part_fixed(v):                    # a user-entered value: no series tolerance
            return txt + ("\n(set)" if tol and not inline else " (set)" if tol else "")
        if tol:
            txt += f" ±{tol:g}%" if inline else f"\n±{tol:g}%"
        return txt

    for elements, refs, y, port_text, arm_name, tanks in arms:
        x = x_start
        prev_shunt = False
        # each arm spaced on its own: wide only where a trap's labels need the room
        step_series = (2.45 if any(t == "shunt_LC" for t, _ in elements) else 1.5)

        def shunt_part(kind, ref, v):
            nonlocal x, prev_shunt
            if prev_shunt:                       # keep shunt parts apart (room for labels)
                gap = (1.6 if duplexer else 0.6) + (0.2 if tol and duplexer else 0.0)
                _line(ax, [x, x + gap], [y, y])
                x += gap
            _dot(ax, x, y)
            _, ym = _component(ax, kind, x, y, x, y - shunt_len)
            _ground(ax, x, y - shunt_len)
            ax.text(x + 0.3, ym, label(ref, kind, v), ha="left", va="center", fontsize=9,
                    linespacing=1.2)
            prev_shunt = True

        def series_part(kind, ref, v):
            nonlocal x, prev_shunt
            xm, _ = _component(ax, kind, x, y, x + step_series, y)
            ax.text(xm, y + 0.3, label(ref, kind, v), ha="center", va="bottom", fontsize=9,
                    linespacing=1.2)
            x += step_series
            prev_shunt = False

        for (el_type, val), ref_list in zip(elements, refs):
            if el_type == "shunt_LC":
                if prev_shunt:
                    _line(ax, [x, x + 0.6], [y, y])
                    x += 0.6
                _dot(ax, x, y)
                y_mid_trap = y - shunt_len / 2
                _, ym_l = _component(ax, "L", x, y, x, y_mid_trap)
                _, ym_c = _component(ax, "C", x, y_mid_trap, x, y - shunt_len)
                _ground(ax, x, y - shunt_len)
                lv = standard_part_value("x_L", val[0], series)
                cv = standard_part_value("x_C", val[1], series)
                ax.text(x + 0.3, ym_l, label(ref_list[0], "L", val[0]),
                        ha="left", va="center", fontsize=9, linespacing=1.2)
                ax.text(x + 0.3, ym_c, label(ref_list[1], "C", val[1])
                        + ("" if duplexer else f"\nnotch {trap_notch_hz((lv, cv)) / 1e6:.4g} MHz"),
                        ha="left", va="center", fontsize=9, linespacing=1.2)
                prev_shunt = True
            elif el_type == "series_LC":         # series resonator: L then C in the path
                series_part("L", ref_list[0], val[0])
                series_part("C", ref_list[1], val[1])
            elif el_type == "shunt_LCp":         # shunt tank: L and C side by side to ground
                shunt_part("L", ref_list[0], val[0])
                shunt_part("C", ref_list[1], val[1])
            elif el_type == "series_LCp":        # series tank: L in the path, C bridging it
                x1 = x + step_series
                _dot(ax, x, y)
                _dot(ax, x1, y)
                xm, _ = _component(ax, "L", x, y, x1, y)
                _line(ax, [x, x], [y, y + tank_h])
                _line(ax, [x1, x1], [y, y + tank_h])
                _component(ax, "C", x, y + tank_h, x1, y + tank_h)
                ax.text(xm, y + 0.45 + 1.35 * extra, label(ref_list[0], "L", val[0]), ha="center",
                        va="center", fontsize=8.5, linespacing=1.15)
                ax.text(xm, y + tank_h + 0.3, label(ref_list[1], "C", val[1]), ha="center",
                        va="bottom", fontsize=9, linespacing=1.2)
                x = x1
                prev_shunt = False
            else:
                kind = "L" if el_type.endswith("_L") else "C"
                if el_type.startswith("series"):
                    series_part(kind, ref_list[0], val)
                else:
                    shunt_part(kind, ref_list[0], val)
        x_out = x + (0.9 if prev_shunt else 0.5)
        _line(ax, [x, x_out], [y, y])
        _port(ax, x_out, y, f"{port_text}\n{r0:g} Ω", "right")
        ax.text(x_start, y + (tank_h + 1.0 if tanks else 1.05) + 1.7 * extra, arm_name,
                ha="left", va="bottom", fontsize=8, color="#666", fontweight="bold")
        x_end = max(x_end, x_out)

    if kind == "bpbp":
        ax.text(x_start, y_bot - shunt_len - 0.5,
                f"L-C pairs resonate at {arm_center_hz(lpf_els) / 1e6:.4g} MHz ({names['s2']}) "
                f"and {arm_center_hz(hpf_els) / 1e6:.4g} MHz ({names['s3']}); the first pair "
                "of each arm may be retuned for the junction (exact values)",
                ha="left", va="top", fontsize=8, color="#666")
    elif duplexer:
        f0 = 1 / (2 * math.pi * math.sqrt(lpf_els[0][1][0] * lpf_els[0][1][1]))
        ax.text(x_start, y_bot - shunt_len - 0.5,
                f"Every L-C pair resonates at f0 = {f0 / 1e6:.4g} MHz (exact values)",
                ha="left", va="top", fontsize=8, color="#666")
    if title:
        ax.set_title(title, fontsize=11, pad=8)
    ax.set_xlim(-1.4, x_end + 1.9)
    ax.set_ylim(y_bot - shunt_len - (0.9 if duplexer else 0.45),
                y_top + (tank_h + 1.4 if top_tanks else 1.4) + 1.7 * extra)


def save_schematic(filename, lpf_els, hpf_els, r0=50.0, title=None, e24=False, series=None):
    """Saves the schematic as PNG, SVG or PDF (chosen by file extension)."""
    from matplotlib.figure import Figure
    def arm_width(els):
        trap = any(t == "shunt_LC" for t, _ in els)
        step = 2.45 if trap else 1.55
        return sum(2 * step if t == "series_LC" else (2 * 1.4 if t == "shunt_LCp" else step)
                   for t, _ in els)
    has_trap = any(t == "shunt_LC" for t, _ in list(lpf_els) + list(hpf_els))
    tanks = any(t == "series_LCp" for t, _ in list(lpf_els) + list(hpf_els))
    fig = Figure(figsize=(3.6 + max(arm_width(lpf_els), arm_width(hpf_els)),
                          (7.0 if has_trap else 5.2) + (1.6 if tanks else 0.0)), dpi=150)
    ax = fig.add_subplot(111)
    draw_schematic(ax, lpf_els, hpf_els, r0, title, e24, series)
    fig.tight_layout()
    fig.savefig(filename, facecolor="white")


# =============================================================================
# SPICE netlist
# =============================================================================

def spice_value(value, digits=5):
    """Formats a value with a SPICE engineering suffix (e.g. 84.796n, 1.2u)."""
    for scale, suffix in ((1e-15, "f"), (1e-12, "p"), (1e-9, "n"), (1e-6, "u"),
                          (1e-3, "m"), (1.0, ""), (1e3, "k"), (1e6, "meg"), (1e9, "g")):
        if value < scale * 1000:
            return f"{value / scale:.{digits}g}{suffix}"
    return f"{value:.{digits}g}"


def export_spice_netlist(filename, lpf_els, hpf_els, r0, fc_mhz, title=None,
                         fstart_mhz=10.0, fstop_mhz=400.0, npts=401, e24=False,
                         series=None, q_ref_mhz=None, band=None):
    """
    Writes a SPICE netlist (LTspice / ngspice / PSpice compatible).

    Contains a .SUBCKT DIPLEXER P1 P2 P3 plus a test bench: a 2 V AC source
    behind R0 drives Port 1 and Ports 2/3 are loaded with R0, so the incident
    wave is 1 V and V(P2) = S21, V(P3) = S31, V(P1)-1 = S11 directly.
    Part numbering (L1, C1, ...) matches the schematic.
    series = "exact" (default), "E24" or "E48"; e24=True is the same as "E24".
    Part values that carry a Q (see apply_component_q) get a loss resistor, sized
    at q_ref_mhz (default: fc_mhz, the crossover, or for a duplexer its center f0).
    band = (f1_mhz, f2_mhz) of a duplexer, for the header.
    """
    series = _part_mode(series, e24)

    def value_of(el_type, val):
        return standard_part_value(el_type, val, series)

    lpf_refs, hpf_refs = part_refs(lpf_els, hpf_els)
    lines = []
    w_q = 2 * math.pi * (q_ref_mhz or split_fc(fc_mhz)[0]) * 1e6
    lossy = []

    def part_lines(ref, a, b, v):
        """A part between nodes a and b; a finite Q adds its loss resistor, set for
        q_ref_mhz: inductor series R = wL/Q, capacitor parallel R = Q/(wC)."""
        q = part_q(v)
        if not q:
            return [f"{ref:<5} {a:<7} {b:<7} {spice_value(v, 7)}"]
        lossy.append(ref)
        if ref.startswith("L"):
            mid = f"{ref}_R"
            return [f"{ref:<5} {a:<7} {mid:<7} {spice_value(v, 7)}",
                    f"{'RQ' + ref:<5} {mid:<7} {b:<7} {spice_value(w_q * v / q)}   ; Q={q:g}"]
        return [f"{ref:<5} {a:<7} {b:<7} {spice_value(v, 7)}",
                f"{'RQ' + ref:<5} {a:<7} {b:<7} {spice_value(q / (w_q * v))}   ; Q={q:g}"]
    names = arm_names(lpf_els, hpf_els)
    dc_edges = []          # (a, b) of every part that conducts at DC (inductors, resistors)

    def add(ref, a, b, v, note=""):
        out = part_lines(ref, a, b, v)
        if note:
            out[0] += note
        lines.extend(out)
        if ref.startswith("L") or part_q(v):       # an L, or a C with its parallel loss R
            dc_edges.append((a, b))

    for arm, elements, refs, port in ((names["s2"], lpf_els, lpf_refs, "P2"),
                                      (names["s3"], hpf_els, hpf_refs, "P3")):
        lines.append(f"* {names['a2' if port == 'P2' else 'a3']} arm: common (P1) -> {port}")
        node = "P1"
        n_series = 0
        n_mid = 0
        for k, ((el_type, val), ref_list) in enumerate(zip(elements, refs)):
            v = value_of(el_type, val)
            if el_type.startswith("series"):
                n_series += 1
                # After the last series element the arm's node *is* the output port;
                # any trailing shunt element then goes directly across the port.
                more_series = any(e.startswith("series") for e, _ in elements[k + 1:])
                nxt = f"{arm}_{n_series}" if more_series else port
            if el_type == "shunt_LC":                # series L-C to ground (trap)
                n_mid += 1
                mid = f"{arm}_M{n_mid}"
                add(ref_list[0], node, mid, v[0])
                add(ref_list[1], mid, "0", v[1],
                    f"   ; {'resonant at' if names['s3'] == 'BSF' else 'trap notch'} "
                    f"{trap_notch_hz(v) / 1e6:.4g} MHz")
            elif el_type == "shunt_LCp":             # parallel L||C to ground
                add(ref_list[0], node, "0", v[0])
                add(ref_list[1], node, "0", v[1], f"   ; tank, resonant at "
                                                  f"{trap_notch_hz(v) / 1e6:.4g} MHz")
            elif el_type == "series_LC":             # series L-C in the path
                n_mid += 1
                mid = f"{arm}_M{n_mid}"
                add(ref_list[0], node, mid, v[0])
                add(ref_list[1], mid, nxt, v[1], f"   ; series resonant at "
                                                 f"{trap_notch_hz(v) / 1e6:.4g} MHz")
                node = nxt
            elif el_type == "series_LCp":            # parallel L||C in the path
                add(ref_list[0], node, nxt, v[0])
                add(ref_list[1], node, nxt, v[1], f"   ; tank, resonant at "
                                                  f"{trap_notch_hz(v) / 1e6:.4g} MHz")
                node = nxt
            elif el_type.startswith("series"):
                add(ref_list[0], node, nxt, v)
                node = nxt
            else:
                add(ref_list[0], node, "0", v)

    # Nodes with no DC path to ground or to a port (which the test bench terminates)
    # make SPICE report a singular matrix: give them a 1 Gohm resistor (no effect at RF).
    parent = {}

    def find(n):
        parent.setdefault(n, n)
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n
    for n in ("0", "P1", "P2", "P3"):
        parent[find(n)] = find("0")
    for x, y in dc_edges:
        parent[find(x)] = find(y)
    nodes = []
    for ln in lines:
        if not ln.startswith("*"):
            for n in ln.split()[1:3]:
                if n not in nodes:
                    nodes.append(n)
    floating = [n for n in nodes if find(n) != find("0")]

    fstart_hz = max(fstart_mhz, 1e-3) * 1e6
    fstop_hz = fstop_mhz * 1e6
    title = title or "LC LPF/HPF diplexer"

    with open(filename, "w", encoding="ascii", errors="replace") as f:
        f.write(f"* {title}\n")
        f.write(f"* {band_text(lpf_els, hpf_els, fc_mhz, *(band or ()))}, system impedance {r0:g} ohm"
                f"{', exact values' if series == 'exact' else f', nearest {series} values'}\n")
        f.write(f"* Port 1 = common, Port 2 = {names['a2']} out, Port 3 = {names['a3']} out\n")
        f.write(f"* Generated by {PROGRAM_NAME} {__version__} ({REVISION_DATE})\n")
        f.write("* Test bench: V(P2) = S21, V(P3) = S31, V(P1)-1 = S11 (2 V source behind R0)\n")
        if lossy:
            f.write(f"* Component Q modeled as fixed loss resistors (RQ<part>) set for "
                    f"{w_q / 2e6 / math.pi:g} MHz:\n")
            f.write("*   inductor: series R = 2*pi*f*L/Q, capacitor: parallel R = Q/(2*pi*f*C).\n")
            f.write("*   The designer itself uses constant Q, so the two agree exactly at that "
                    "frequency only.\n")
        f.write("*\n")
        f.write(".SUBCKT DIPLEXER P1 P2 P3\n")
        for line in lines:
            f.write(line + "\n")
        if floating:
            f.write("* DC paths for nodes isolated by capacitors (no effect at RF)\n")
            for i, nd in enumerate(floating, 1):
                f.write(f"RDC{i:<2} {nd:<7} {'0':<7} 1G\n")
        f.write(".ENDS DIPLEXER\n\n")
        f.write("* ---- Test bench ----\n")
        f.write("VSRC SRC 0 AC 2\n")
        f.write(f"RSRC SRC P1 {r0:g}\n")
        f.write("XDIP P1 P2 P3 DIPLEXER\n")
        f.write(f"RL2  P2 0 {r0:g}\n")
        f.write(f"RL3  P3 0 {r0:g}\n\n")
        f.write(f".AC LIN {int(npts)} {spice_value(fstart_hz)} {spice_value(fstop_hz)}\n")
        f.write(".END\n")


# =============================================================================
# LTspice schematic (.asc)
# =============================================================================
# Same method as ladder_asc.py: every part type has a fixed drawing template
# built from the pin positions of LTspice's own symbols, so the wiring is
# correct by construction. The diplexer uses two rails: the low-pass arm runs
# along the top rail and the high-pass arm along a second rail below it, joined
# to the common port by a vertical wire. Each rail has its own ground line.

ASC_RAIL_Y = 80          # the low-pass (top) rail
ASC_LEAD = 32            # short wire either side of a series part
ASC_SHUNT_DROP = 80      # rail to the top pin of a shunt part
ASC_SHUNT_INSET = 48     # rail length before a shunt branch
ASC_SHUNT_EXIT = 112     # rail length after a shunt branch (room for labels)
ASC_GND_CLEAR = 96       # bottom of the deepest shunt part to the ground line
ASC_ARM_GAP = 192        # low-pass ground line to the high-pass rail
ASC_MIN_DEPTH = 176      # minimum rail-to-ground drop
ASC_TANK_H = 96          # rail to the bridge of a series L||C tank

# Built-in LTspice symbols: pin offsets at orientation R0 (from their .asy files).
ASC_SYMBOLS = {
    "R": ("res", [(16, 16), (16, 96)]),
    "L": ("ind", [(16, 16), (16, 96)]),
    "C": ("cap", [(16, 0), (16, 64)]),
    "V": ("voltage", [(0, 16), (0, 96)]),
}
# Label windows LTspice writes for a part rotated 90 degrees (horizontal part).
ASC_H_WINDOWS = {
    "R": ["WINDOW 0 0 56 VBottom 2", "WINDOW 3 32 56 VTop 2"],
    "L": ["WINDOW 0 0 56 VBottom 2", "WINDOW 3 32 56 VTop 2"],
    "C": ["WINDOW 0 0 32 VBottom 2", "WINDOW 3 32 32 VTop 2"],
}
SPICE_FORMATS = ("cir", "asc", "sch")


def _asc_rotate(x, y, orient):
    """Apply an LTspice orientation (R0/R90/R180/R270, M0/M90/...)."""
    if orient.startswith("M"):
        x = -x
    for _ in range(int(orient[1:]) // 90):
        x, y = -y, x
    return x, y


def _asc_span(kind):
    """Distance between the two pins of a part."""
    (_, (a, b)) = ASC_SYMBOLS[kind]
    return abs(b[1] - a[1])


def _asc_eng(v, digits=6):
    """Value with an LTspice suffix: 3.183e-10 -> '318.3p'."""
    if v == 0:
        return "0"
    for scale, suffix in ((1e9, "G"), (1e6, "Meg"), (1e3, "k"), (1.0, ""), (1e-3, "m"),
                          (1e-6, "u"), (1e-9, "n"), (1e-12, "p"), (1e-15, "f")):
        if abs(v) >= scale * 0.9999995:
            return f"{v / scale:.{digits}g}{suffix}"
    return f"{v:.{digits}g}"


class _AscSheet:
    """Collects WIRE / FLAG / SYMBOL / TEXT lines and the netlist it draws."""

    def __init__(self):
        self.wires, self.flags, self.syms, self.texts = [], [], [], []
        self.parts = []          # (name, kind, value, spiceline, node_a, node_b)
        self._k = 0

    def new_node(self):
        self._k += 1
        return f"n{self._k:03d}"

    def wire(self, x1, y1, x2, y2):
        if (x1, y1) != (x2, y2):
            self.wires.append(f"WIRE {x1} {y1} {x2} {y2}")

    def flag(self, x, y, name):
        self.flags.append(f"FLAG {x} {y} {name}")

    def text(self, x, y, s, align="Left"):
        self.texts.append(f"TEXT {x} {y} {align} 2 {s}")

    def _place(self, part, orient, pin_idx, target, windows=()):
        kind, name, value, spice = part
        sym, pins = ASC_SYMBOLS[kind]
        pts = [_asc_rotate(px, py, orient) for px, py in pins]
        ox, oy = target[0] - pts[pin_idx][0], target[1] - pts[pin_idx][1]
        self.syms.append(f"SYMBOL {sym} {ox} {oy} {orient}")
        self.syms.extend(windows)
        self.syms.append(f"SYMATTR InstName {name}")
        self.syms.append(f"SYMATTR Value {value}")
        if spice:
            self.syms.append(f"SYMATTR SpiceLine {spice}")
        return [(ox + x, oy + y) for x, y in pts]

    def vertical(self, part, x, ytop):
        """Upright part with its top pin at (x, ytop). Returns (top, bottom)."""
        top, bot = self._place(part, "R0", 0, (x, ytop))
        return top, bot

    def horizontal(self, part, xl, y):
        """Part rotated R90 with its left pin at (xl, y): (left pin index, left, right)."""
        _, pins = ASC_SYMBOLS[part[0]]
        pts = [_asc_rotate(px, py, "R90") for px, py in pins]
        idx = min(range(2), key=lambda i: pts[i][0])
        p = self._place(part, "R90", idx, (xl, y), ASC_H_WINDOWS[part[0]])
        return idx, p[idx], p[1 - idx]

    def record(self, part, a, b):
        self.parts.append((part[1], part[0], part[2], part[3], a, b))

    # ---- section templates (as in ladder_asc.py) ----------------------------
    def series(self, x, y, node, part):
        """One part along the rail. Returns (new x, output node)."""
        out = self.new_node()
        self.wire(x, y, x + ASC_LEAD, y)
        idx, left, right = self.horizontal(part, x + ASC_LEAD, y)
        self.record(part, node, out) if idx == 0 else self.record(part, out, node)
        x = right[0]
        self.wire(x, y, x + ASC_LEAD, y)
        return x + ASC_LEAD, out

    def tank(self, x, y, node, part_l, part_c):
        """Parallel L||C in the signal path: the L on the rail, the C on a bridge
        ASC_TANK_H above it. Returns (new x, output node)."""
        out = self.new_node()
        self.wire(x, y, x + ASC_LEAD, y)
        xl = x + ASC_LEAD
        idx, left, right = self.horizontal(part_l, xl, y)
        self.record(part_l, node, out) if idx == 0 else self.record(part_l, out, node)
        xr = right[0]
        yb = y - ASC_TANK_H
        cidx, cl, cr = self.horizontal(part_c, xl + 16, yb)
        self.record(part_c, node, out) if cidx == 0 else self.record(part_c, out, node)
        self.wire(xl, y, xl, yb)
        self.wire(xl, yb, cl[0], yb)
        self.wire(cr[0], yb, xr, yb)
        self.wire(xr, yb, xr, y)
        self.wire(xr, y, xr + ASC_LEAD, y)
        return xr + ASC_LEAD, out

    def shunt(self, x, y, node, stack, gnd, exit=True):
        """Parts in series from the rail to ground (one part, or a trap).
        Returns (new x, branch x)."""
        bx = x + ASC_SHUNT_INSET
        self.wire(x, y, bx, y)
        top = y + ASC_SHUNT_DROP
        self.wire(bx, y, bx, top)
        yy, n = top, node
        for i, part in enumerate(stack):
            _, bot = self.vertical(part, bx, yy)
            nxt = "0" if i == len(stack) - 1 else self.new_node()
            self.record(part, n, nxt)
            n, yy = nxt, bot[1]
            if i < len(stack) - 1:
                self.wire(bx, yy, bx, yy + ASC_LEAD)
                yy += ASC_LEAD
        self.wire(bx, yy, bx, gnd)
        self.flag(bx, gnd, "0")
        end = bx + (ASC_SHUNT_EXIT if exit else 0)
        self.wire(bx, y, end, y)
        return end, bx

    @staticmethod
    def stack_depth(stack):
        spans = [_asc_span(p[0]) for p in stack]
        return ASC_SHUNT_DROP + sum(spans) + ASC_LEAD * (len(spans) - 1)


def _asc_loss(kind, v, w_q):
    """SpiceLine for a part's Q: inductor Rser = wL/Q, capacitor Rpar = Q/(wC)."""
    q = part_q(v)
    if not q:
        return ""
    return f"Rser={_asc_eng(w_q * v / q)}" if kind == "L" else f"Rpar={_asc_eng(q / (w_q * v))}"


def _asc_arm_sections(elements, refs, series, w_q=None):
    """Element list -> [('series', part) | ('shunt', [parts])], values as LTspice text.
    Series capacitors whose far node has no DC path to ground get Rpar=1G; parts
    with a Q get Rser (L) or Rpar (C) set at angular frequency w_q."""
    secs = []
    for k, ((el_type, val), ref_list) in enumerate(zip(elements, refs)):
        v = standard_part_value(el_type, val, series)
        if is_pair(el_type):
            lp = ("L", ref_list[0], _asc_eng(v[0], 7), _asc_loss("L", v[0], w_q))
            cp = ("C", ref_list[1], _asc_eng(v[1], 7), _asc_loss("C", v[1], w_q))
            if el_type == "shunt_LC":            # series L-C to ground: one stacked branch
                secs.append(("shunt", [lp, cp]))
            elif el_type == "shunt_LCp":         # L||C to ground: two branches at one node
                secs.append(("shunt", [lp]))
                secs.append(("shunt", [cp]))
            elif el_type == "series_LC":         # series L-C in the path
                secs.append(("series", lp))
                secs.append(("series", cp))
            else:                                # series_LCp: L||C in the path
                secs.append(("tank", (lp, cp)))
        elif el_type.startswith("series"):
            kind = "L" if el_type.endswith("_L") else "C"
            spice = ""
            if kind == "C":
                rest = elements[k + 1:]
                nxt_shunt = rest[0][0] if rest and not rest[0][0].startswith("series") else None
                is_last_series = not any(e.startswith("series") for e, _ in rest)
                if nxt_shunt != "shunt_L" and not is_last_series:
                    spice = "Rpar=1G"          # DC path only; no effect at RF
            spice = _asc_loss(kind, v, w_q) or spice   # a loss Rpar is a DC path too
            secs.append(("series", (kind, ref_list[0], _asc_eng(v, 7), spice)))
        else:
            kind = "L" if el_type.endswith("_L") else "C"
            secs.append(("shunt", [(kind, ref_list[0], _asc_eng(v, 7), _asc_loss(kind, v, w_q))]))
    return secs


def build_diplexer_asc(lpf_els, hpf_els, r0, fc_mhz, title=None, fstart_mhz=10.0,
                       fstop_mhz=400.0, npts=401, series="exact", q_ref_mhz=None, band=None):
    """
    Returns (asc_text, parts) for a fully wired LTspice schematic of the diplexer
    with its test bench: a 2 V AC source behind R0 (RS) drives the common port,
    and each output is loaded with R0, so V(lpf_out) = S21, V(hpf_out) = S31
    and V(common) - 1 = S11. parts lists (name, kind, value, spiceline, node_a,
    node_b) as drawn. Part names match the schematic, tables and netlist.
    """
    series = _part_mode(series)
    lpf_refs, hpf_refs = part_refs(lpf_els, hpf_els)
    w_q = 2 * math.pi * (q_ref_mhz or split_fc(fc_mhz)[0]) * 1e6
    arms = [_asc_arm_sections(lpf_els, lpf_refs, series, w_q),
            _asc_arm_sections(hpf_els, hpf_refs, series, w_q)]
    r_txt = _asc_eng(r0)
    load = [("R", "RL2", r_txt, ""), ("R", "RL3", r_txt, "")]

    def arm_depth(secs, extra):
        d = max([ASC_MIN_DEPTH, extra] +
                [_AscSheet.stack_depth(st) for kind, st in secs if kind == "shunt"])
        return d + ASC_GND_CLEAR

    sh = _AscSheet()
    y1 = ASC_RAIL_Y
    v_part = ("V", "VSRC", "AC 2", "")
    gnd1 = y1 + arm_depth(arms[0] + [("shunt", [load[0]])], _AscSheet.stack_depth([v_part]))
    tanks2 = any(k == "tank" for k, _ in arms[1])
    y2 = gnd1 + ASC_ARM_GAP + (ASC_TANK_H + 64 if tanks2 else 0)
    names = arm_names(lpf_els, hpf_els)
    out2, out3 = f"{names['s2'].lower()}_out", f"{names['s3'].lower()}_out"
    gnd2 = y2 + arm_depth(arms[1] + [("shunt", [load[1]])], 0)

    # Source with RS along the top rail to the common port
    sh.wire(0, y1, 0, y1 + ASC_SHUNT_DROP)
    _, bot = sh.vertical(v_part, 0, y1 + ASC_SHUNT_DROP)
    sh.record(v_part, "gen", "0")
    sh.wire(*bot, 0, gnd1)
    sh.flag(0, gnd1, "0")
    xc, common = sh.series(0, y1, "gen", ("R", "RS", r_txt, ""))
    sh.flag(xc, y1, "common")

    rename = {common: "common"}
    x_end = 0
    for secs, y, gnd, rl, port, label in ((arms[0], y1, gnd1, load[0], out2,
                                          f"{names['p2']} arm"),
                                         (arms[1], y2, gnd2, load[1], out3,
                                          f"{names['p3']} arm")):
        if y != y1:
            sh.wire(xc, y1, xc, y)                 # common port down to the second rail
        tanks = any(k == "tank" for k, _ in secs)
        sh.text(xc + 16, y - 128 - (ASC_TANK_H if tanks else 0), f";{label}  (common -> {port})")
        x, node = xc, common
        for kind, item in secs:
            if kind == "series":
                x, node = sh.series(x, y, node, item)
            elif kind == "tank":
                x, node = sh.tank(x, y, node, *item)
            else:
                x, _ = sh.shunt(x, y, node, item, gnd)
        _, bx = sh.shunt(x, y, node, [rl], gnd, exit=False)
        sh.flag(bx, y, port)
        rename[node] = port
        x_end = max(x_end, bx)

    # Text: title, how to read the result, analysis directive
    ty = gnd2 + 64
    title = title or "LC LPF/HPF diplexer"
    parts_txt = "exact values" if series == "exact" else f"nearest {series} values"
    for line in (f";{title}",
                 f";{band_text(lpf_els, hpf_els, fc_mhz, *(band or ()))}, Z0 = {r0:g} ohm, "
                 f"{parts_txt}",
                 f";2 V source behind RS: S21 = V({out2}), S31 = V({out3}), "
                 "S11 = V(common) - 1",
                 f";Generated by {PROGRAM_NAME} {__version__} ({REVISION_DATE})"):
        sh.text(0, ty, line)
        ty += 32
    if has_losses(lpf_els, hpf_els):
        sh.text(0, ty, f";Part Q as Rser (inductors) / Rpar (capacitors) set for "
                       f"{w_q / 2e6 / math.pi:g} MHz; the designer uses constant Q, so they "
                       "agree exactly there only")
        ty += 32
    rpar = [p[1] for _, secs_ in (("", arms[0]), ("", arms[1])) for kind, p in secs_
            if kind == "series" and "Rpar=1G" in p[3]]
    if rpar:
        sh.text(0, ty, f";{', '.join(rpar)}: SpiceLine Rpar=1G gives the DC path SPICE needs "
                       "(no effect at RF)")
        ty += 32
    fstart_hz = max(fstart_mhz, 1e-3) * 1e6
    sh.text(0, ty + 16, f"!.ac lin {int(npts)} {_asc_eng(fstart_hz)} {_asc_eng(fstop_mhz * 1e6)}")
    ty += 48

    parts = [(n, k, v, sp, rename.get(a, a), rename.get(b, b)) for n, k, v, sp, a, b in sh.parts]
    width, height = x_end + 192, ty + 64
    lines = ["Version 4", f"SHEET 1 {width} {height}"]
    lines += sh.wires + sh.flags + sh.syms + sh.texts
    return "\n".join(lines) + "\n", parts


def export_ltspice_asc(filename, lpf_els, hpf_els, r0, fc_mhz, title=None,
                       fstart_mhz=10.0, fstop_mhz=400.0, npts=401, series="exact",
                       q_ref_mhz=None, band=None):
    """Writes the diplexer as a fully wired LTspice schematic (.asc)."""
    asc, _ = build_diplexer_asc(lpf_els, hpf_els, r0, fc_mhz, title, fstart_mhz, fstop_mhz,
                                npts, series, q_ref_mhz, band)
    with open(filename, "w", encoding="ascii", errors="replace", newline="\n") as f:
        f.write(asc)



# =============================================================================
# uSimmics / QucsStudio schematic (.sch)
# =============================================================================
# ---------------------------------------------------------------------------
# uSimmics 5.9 / QucsStudio schematic writer (from usimmics_sch.py)
#
# File format (as written by uSimmics 5.9):
#     <QucsStudio Schematic 5.9>
#     <Properties> key=value lines </Properties>
#     <Symbol> </Symbol>
#     <Components>
#       TYPE NAME ACTIVE X Y TEXT_DX TEXT_DY ROTATE "val"vis"val"vis...
#     </Components>
#     <Wires>  X1 Y1 X2 Y2  </Wires>
#     <Diagrams> </Diagrams>
#     <Paintings>  Text X Y SIZE #COLOR ANGLE text-with-\n-escapes  </Paintings>
# Component properties are positional: uSimmics matches them by order, not by
# name. Wires only connect at their end points, so any wire that has a pin or
# another wire's end point in its middle is split automatically.
# ---------------------------------------------------------------------------

USIM_GRID = 10


@dataclass
class UsimComponentType:
    type: str                     # type keyword in the file, e.g. "L", ".SP"
    prefix: str                   # name prefix for auto-numbering, e.g. "L"
    props: list                   # [(name, default_value, visible), ...]
    ports: list                   # pin offsets at rotation 0: [(dx, dy), ...]
    text: dict                    # rotation -> (text_dx, text_dy)
    fixed_name: Optional[str] = None  # e.g. "*" for GND


# Default label offsets: horizontal parts put the label below, vertical parts to the right
_USIM_DEFAULT_TEXT = {0: (-26, 10), 1: (17, -26), 2: (-26, 10), 3: (17, -26)}

USIM_LIBRARY: dict = {}               # type keyword -> UsimComponentType


def usim_register(type_, prefix, props, ports=(), text=None, fixed_name=None):
    """Add or replace a component type in the library"""
    if text is None:
        text = dict(_USIM_DEFAULT_TEXT)
    elif isinstance(text, tuple):
        text = {r: text for r in range(4)}
    else:
        text = {**_USIM_DEFAULT_TEXT, **text}
    ct = UsimComponentType(type_, prefix, list(props), list(ports), text, fixed_name)
    USIM_LIBRARY[type_] = ct
    return ct


# Types and property lists taken verbatim from a uSimmics 5.9 file.
# Names after the first property are descriptive labels only.
usim_register("Pac", "P",
         [("Num", "1", 1), ("Z", "50", 1), ("P", "0 dBm", 0),
          ("f", "1 GHz", 0), ("Temp", "26.85", 0), ("Symbol", "con_2", 0)],
         ports=[(0, -30), (0, 30)],            # pin 1 (+) on top
         text={0: (18, -26), 2: (18, -26), 1: (-26, 10), 3: (-26, 10)})

usim_register("L", "L",
         [("L", "1 nH", 1), ("I", "0", 0), ("p3", "", 0),
          ("Model", "inductor_1mH", 0)],
         ports=[(-30, 0), (30, 0)],
         text={0: (-26, 10), 1: (17, -26)})

usim_register("C", "C",
         [("C", "1 pF", 1), ("V", "0", 0), ("p3", "", 0),
          ("Polarity", "neutral", 0), ("Package", "SMD0603", 0)],
         ports=[(-30, 0), (30, 0)],
         text={0: (-27, 10), 1: (17, -26)})

usim_register("GND", "GND", [], ports=[(0, 0)], text=(0, 0), fixed_name="*")

usim_register(".SP", "SP",
         [("Type", "log", 1), ("Start", "1MHz", 1), ("Stop", "100MHz", 1),
          ("Points", "500", 1), ("Noise", "no", 0), ("NoiseIP", "1", 0),
          ("NoiseOP", "2", 0), ("Mode", "none", 0)],
         ports=[], text=(0, 9))


_USIM_PROP_RE = re.compile(r'"([^"]*)"(\d)')
_USIM_COMP_RE = re.compile(
    r'^(\S+) (\S+) (\d) (-?\d+) (-?\d+) (-?\d+) (-?\d+) (-?\d+)\s*(.*)$')


def _usim_parse_props(s: str):
    return [(v, int(f)) for v, f in _USIM_PROP_RE.findall(s)]


def usim_register_from_line(line, prop_names=None, ports=(), prefix=None, text=None):
    """Register a component type by pasting its line from a .sch file.
    The values in the line become the defaults for new instances."""
    m = _USIM_COMP_RE.match(line.strip())
    if not m:
        raise ValueError(f"not a component line: {line!r}")
    type_, name = m.group(1), m.group(2)
    rot = int(m.group(8))
    vals = _usim_parse_props(m.group(9))
    names = list(prop_names or [])
    names += [f"p{i + 1}" for i in range(len(names), len(vals))]
    props = [(n, v, f) for n, (v, f) in zip(names, vals)]
    if text is None:
        text = {rot: (int(m.group(6)), int(m.group(7)))}
    if prefix is None:
        prefix = re.sub(r"\d+$", "", name) or type_.lstrip(".")
    fixed = name if name == "*" else None
    return usim_register(type_, prefix, props, ports, text, fixed)


def _usim_rotate(dx, dy, r):
    # uSimmics/Qucs rotation: each step maps (x, y) -> (y, -x)
    for _ in range(r % 4):
        dx, dy = dy, -dx
    return dx, dy


@dataclass
class UsimComponent:
    ctype: UsimComponentType
    name: str
    x: int
    y: int
    rotate: int = 0
    active: bool = True
    props: list = field(default_factory=list)   # [[value, visible], ...]
    text_dx: Optional[int] = None
    text_dy: Optional[int] = None

    def pin(self, n: int = 1):
        """Absolute (x, y) of pin n (1-based)"""
        if not self.ctype.ports:
            raise ValueError(f"no pin geometry known for type {self.ctype.type}")
        dx, dy = _usim_rotate(*self.ctype.ports[n - 1], self.rotate)
        return (self.x + dx, self.y + dy)

    @property
    def pins(self):
        return [self.pin(i + 1) for i in range(len(self.ctype.ports))]

    def __getitem__(self, key):
        return self.props[self._idx(key)][0]

    def __setitem__(self, key, value):
        self.props[self._idx(key)][0] = str(value)

    def show(self, key, visible=True):
        self.props[self._idx(key)][1] = int(visible)

    def _idx(self, key):
        if isinstance(key, int):
            return key
        for i, (n, _, _) in enumerate(self.ctype.props):
            if n == key:
                return i
        raise KeyError(key)

    def to_line(self):
        tdx, tdy = self.ctype.text.get(self.rotate % 4, (0, 0))
        if self.text_dx is not None:
            tdx = self.text_dx
        if self.text_dy is not None:
            tdy = self.text_dy
        head = (f"{self.ctype.type} {self.name} {int(self.active)} "
                f"{self.x} {self.y} {tdx} {tdy} {self.rotate}")
        if not self.props:
            return head
        return head + " " + "".join(f'"{v}"{int(f)}' for v, f in self.props)


def _usim_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace("\n", "\\n")


def _usim_unescape(s: str) -> str:
    return re.sub(r"\\(\\|n)", lambda m: "\n" if m.group(1) == "n" else "\\", s)


USIM_DEFAULT_PROPERTIES = {
    "View": "0,0,1039,800,1,0,0",
    "Grid": "10,10,1",
    "DataSet": "*.dat",
    "DataDisplay": "*.dpl",
    "OpenDisplay": "1",
    "showFrame": "0",
    "FrameText0": r"Title \n @PATH@@FILE@",
    "FrameText1": "Drawn By:",
    "FrameText2": "Date: @DATE@",
    "FrameText3": "Revision:",
}


class UsimSchematic:
    VERSION = "5.9"

    def __init__(self, properties: Optional[dict] = None):
        self.properties = dict(USIM_DEFAULT_PROPERTIES)
        if properties:
            self.properties.update(properties)
        self.components = []          # [UsimComponent]
        self.wires = []               # [(x1, y1, x2, y2)]
        self.paintings: list = []      # ("Text", x, y, size, color, angle, text) or raw str
        self.symbol = []
        self.diagrams = []
        self.split_wires = True

    def add(self, type_, x, y, *values, name=None, rotate=0, active=True,
            text_offset=None, **kw):
        """Place a component. Positional values fill properties in order;
        keyword values set properties by name (e.g. Z="75")."""
        ct = USIM_LIBRARY[type_]
        props = [[str(d), int(v)] for _, d, v in ct.props]
        for i, val in enumerate(values):
            props[i][0] = str(val)
        names = [p[0] for p in ct.props]
        for k, val in kw.items():
            if k not in names:
                raise KeyError(f"{type_} has no property {k!r}; has {names}")
            props[names.index(k)][0] = str(val)
        if name is None:
            name = ct.fixed_name or self._next_name(ct.prefix)
        tdx, tdy = text_offset if text_offset else (None, None)
        c = UsimComponent(ct, name, int(x), int(y), rotate, active, props, tdx, tdy)
        self.components.append(c)
        return c

    def gnd(self, x, y=None):
        """Ground symbol at a point: gnd(x, y) or gnd(comp.pin(2))"""
        if y is None:
            x, y = x
        return self.add("GND", x, y)

    def wire(self, *points):
        """Polyline through the given (x, y) points"""
        for (x1, y1), (x2, y2) in zip(points, points[1:]):
            if (x1, y1) != (x2, y2):
                self.wires.append((int(x1), int(y1), int(x2), int(y2)))

    def connect(self, a, b, route="hv"):
        (x1, y1), (x2, y2) = a, b
        if x1 == x2 or y1 == y2:
            self.wire(a, b)
        elif route == "hv":
            self.wire(a, (x2, y1), b)
        else:
            self.wire(a, (x1, y2), b)

    def text(self, x, y, text, size=12, color="#000000", angle=0):
        self.paintings.append(("Text", int(x), int(y), size, color, angle, text))

    def _next_name(self, prefix):
        used = {c.name for c in self.components}
        n = 1
        while f"{prefix}{n}" in used:
            n += 1
        return f"{prefix}{n}"

    def _final_wires(self):
        wires = []
        seen = set()
        for w in self.wires:
            key = (min(w[:2], w[2:]), max(w[:2], w[2:]))
            if key not in seen:
                seen.add(key)
                wires.append(w)
        if not self.split_wires:
            return wires
        points = set()
        for x1, y1, x2, y2 in wires:
            points.add((x1, y1))
            points.add((x2, y2))
        for c in self.components:
            if c.ctype.ports:
                points.update(c.pins)
        out = []
        for x1, y1, x2, y2 in wires:
            if x1 == x2:
                lo, hi = sorted((y1, y2))
                cuts = sorted(py for px, py in points if px == x1 and lo < py < hi)
                pts = [(x1, y) for y in [y1] + (cuts if y1 < y2 else cuts[::-1]) + [y2]]
            elif y1 == y2:
                lo, hi = sorted((x1, x2))
                cuts = sorted(px for px, py in points if py == y1 and lo < px < hi)
                pts = [(x, y1) for x in [x1] + (cuts if x1 < x2 else cuts[::-1]) + [x2]]
            else:
                pts = [(x1, y1), (x2, y2)]
            for (a, b), (c_, d) in zip(pts, pts[1:]):
                out.append((a, b, c_, d))
        return out

    def to_string(self, newline="\n"):
        L = [f"<QucsStudio Schematic {self.VERSION}>", "<Properties>"]
        L += [f"{k}={v}" for k, v in self.properties.items()]
        L += ["</Properties>", "<Symbol>", *self.symbol, "</Symbol>",
              "<Components>"]
        L += [c.to_line() for c in self.components]
        L += ["</Components>", "<Wires>"]
        L += [f"{a} {b} {c} {d}" for a, b, c, d in self._final_wires()]
        L += ["</Wires>", "<Diagrams>", *self.diagrams, "</Diagrams>",
              "<Paintings>"]
        for p in self.paintings:
            if isinstance(p, str):
                L.append(p)
            else:
                _, x, y, size, color, angle, text = p
                L.append(f"Text {x} {y} {size} {color} {angle} "
                         f"{_usim_escape(text)}")
        L += ["</Paintings>"]
        return newline.join(L) + newline

    def save(self, path, newline="\n"):
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(self.to_string(newline))

    @classmethod
    def load(cls, path):
        """Read a uSimmics .sch file. Unknown component types are registered
        automatically (without pin geometry)."""
        with open(path, encoding="utf-8") as f:
            lines = [ln.rstrip("\r\n") for ln in f]
        sch = cls(properties={})
        sch.properties = {}
        section = None
        for ln in lines:
            s = ln.strip()
            if s.startswith("<QucsStudio Schematic"):
                sch.VERSION = s[len("<QucsStudio Schematic"):].strip(" >")
                continue
            m = re.fullmatch(r"<(/?)(\w+)>", s)
            if m:
                section = None if m.group(1) else m.group(2)
                continue
            if not s:
                continue
            if section == "Properties":
                k, _, v = s.partition("=")
                sch.properties[k] = v
            elif section == "Symbol":
                sch.symbol.append(s)
            elif section == "Components":
                m = _USIM_COMP_RE.match(s)
                type_ = m.group(1)
                if type_ not in USIM_LIBRARY:
                    usim_register_from_line(s)
                ct = USIM_LIBRARY[type_]
                c = UsimComponent(ct, m.group(2), int(m.group(4)), int(m.group(5)),
                              int(m.group(8)), m.group(3) == "1",
                              [[v, f] for v, f in _usim_parse_props(m.group(9))],
                              int(m.group(6)), int(m.group(7)))
                sch.components.append(c)
            elif section == "Wires":
                sch.wires.append(tuple(int(t) for t in s.split()[:4]))
            elif section == "Diagrams":
                sch.diagrams.append(s)
            elif section == "Paintings":
                m = re.match(r"Text (-?\d+) (-?\d+) (\d+) (#\w+) (-?\d+) (.*)$", s)
                if m:
                    sch.paintings.append(("Text", int(m.group(1)), int(m.group(2)),
                                          int(m.group(3)), m.group(4),
                                          int(m.group(5)), _usim_unescape(m.group(6))))
                else:
                    sch.paintings.append(s)
        return sch


# ---------------------------------------------------------------------------
# Diplexer -> uSimmics schematic
#
# Same layout as the LTspice export: the common port P1 at the left drives two
# rails, the low-pass arm along the top rail to P2 and the high-pass arm along a
# second rail below it to P3, joined to the common node by a vertical wire.
# Series parts sit on the rail; shunt parts (and the L-C traps of an elliptic
# design) hang down from it to a ground symbol. An S-parameter simulation (.SP)
# over the current sweep is added.
# ---------------------------------------------------------------------------

USIM_RAIL_Y = 200
USIM_PART = 60                    # pin-to-pin length of L / C
USIM_LEAD = 30                    # wire either side of a series part (room for labels)
USIM_INSET = 40                   # rail before a shunt branch
USIM_DROP = 30                    # rail down to the top of a shunt branch
USIM_STACK = 20                   # wire between the L and the C of a trap
USIM_EXIT = 80                    # rail after a shunt branch (room for labels)
USIM_PORT_DROP = 80               # rail to the center of a power port symbol
USIM_ARM_GAP = 120                # deepest part of the low-pass arm to the high-pass rail
USIM_TANK_H = 60                  # rail to the bridge of a series L||C tank


def _usim_value(v, unit):
    """'4.91789 nH' style value for uSimmics (7 significant digits)."""
    for scale, suffix in ((1e-15, "f"), (1e-12, "p"), (1e-9, "n"), (1e-6, "u"),
                          (1e-3, "m"), (1.0, ""), (1e3, "k"), (1e6, "M"), (1e9, "G")):
        if abs(v) < scale * 1000:
            return f"{v / scale:.7g} {suffix}{unit}"
    return f"{v:.7g} {unit}"


def _usim_arm_parts(elements, refs, series):
    """[('series', (kind, ref, value)) | ('shunt', [(kind, ref, value), ...]) |
    ('tank', (L part, C part))], standard values applied. A trap is a shunt stack of
    its L and C; a shunt tank is two shunt branches at one node; a series resonator is
    two series parts."""
    out = []
    for (el_type, val), ref_list in zip(elements, refs):
        v = standard_part_value(el_type, val, series)
        if is_pair(el_type):
            lp, cp = ("L", ref_list[0], v[0]), ("C", ref_list[1], v[1])
            if el_type == "shunt_LC":
                out.append(("shunt", [lp, cp]))
            elif el_type == "shunt_LCp":
                out += [("shunt", [lp]), ("shunt", [cp])]
            elif el_type == "series_LC":
                out += [("series", lp), ("series", cp)]
            else:
                out.append(("tank", (lp, cp)))
        else:
            kind = "L" if el_type.endswith("_L") else "C"
            out.append(("series" if el_type.startswith("series") else "shunt",
                        (kind, ref_list[0], v) if el_type.startswith("series")
                        else [(kind, ref_list[0], v)]))
    return out


def _usim_stack_depth(stack):
    return USIM_DROP + len(stack) * USIM_PART + (len(stack) - 1) * USIM_STACK


def build_usimmics_diplexer(lpf_els, hpf_els, r0, fc_mhz, title=None, fstart_mhz=10.0,
                            fstop_mhz=400.0, npts=401, series="exact", q_info=None, band=None):
    """
    uSimmics 5.9 / QucsStudio schematic of the diplexer (a UsimSchematic): power
    ports P1 (common), P2 (low-pass output) and P3 (high-pass output), all of R0,
    the two arms with the same part names and values as the schematic, tables and
    SPICE files, and a linear S-parameter simulation over the given sweep. In
    uSimmics, S[2,1] is the low-pass response, S[3,1] the high-pass response and
    S[1,1] the common-port match. The L and C are ideal: a component Q set in the
    designer is listed in a note (q_info), not modelled.
    """
    series = _part_mode(series)
    lpf_refs, hpf_refs = part_refs(lpf_els, hpf_els)
    arms = [_usim_arm_parts(lpf_els, lpf_refs, series),
            _usim_arm_parts(hpf_els, hpf_refs, series)]
    sch = UsimSchematic()
    unit = {"L": "H", "C": "F"}

    def arm_depth(secs):
        d = USIM_PORT_DROP + 30                         # the output port symbol
        for kind, item in secs:
            if kind == "shunt":
                d = max(d, _usim_stack_depth(item))
        return d

    names = arm_names(lpf_els, hpf_els)
    tanks = [any(k == "tank" for k, _ in a) for a in arms]
    y1 = USIM_RAIL_Y + (USIM_TANK_H if tanks[0] else 0)
    y2 = y1 + arm_depth(arms[0]) + USIM_ARM_GAP + (USIM_TANK_H + 40 if tanks[1] else 0)
    x0 = 100
    p1 = sch.add("Pac", x0, y1 + USIM_PORT_DROP, Num=1, Z=f"{r0:g}", name="P1")
    sch.gnd(p1.pin(2))
    sch.wire(p1.pin(1), (x0, y1))
    xc = x0 + 80                                        # the common node
    sch.wire((x0, y1), (xc, y1))
    sch.wire((xc, y1), (xc, y2))                        # down to the high-pass rail

    def place_series(x, y, kind, ref, v):
        sch.wire((x, y), (x + USIM_LEAD, y))
        part = sch.add(kind, x + USIM_LEAD + USIM_PART // 2, y, _usim_value(v, unit[kind]),
                       name=ref)
        x2 = part.pin(2)[0]
        sch.wire((x2, y), (x2 + USIM_LEAD, y))
        return x2 + USIM_LEAD

    def place_tank(x, y, lp, cp):
        """Parallel L||C in the path: the L on the rail, the C on a bridge above it."""
        sch.wire((x, y), (x + USIM_LEAD, y))
        xl = x + USIM_LEAD
        cx = xl + USIM_PART // 2
        lk, lref, lv = lp
        ck, cref, cv = cp
        sch.add(lk, cx, y, _usim_value(lv, unit[lk]), name=lref)
        sch.add(ck, cx, y - USIM_TANK_H, _usim_value(cv, unit[ck]), name=cref,
                text_offset=(-27, -48))                       # label above the bridge
        xr = xl + USIM_PART
        sch.wire((xl, y), (xl, y - USIM_TANK_H))
        sch.wire((xr, y - USIM_TANK_H), (xr, y))
        sch.wire((xr, y), (xr + USIM_LEAD, y))
        return xr + USIM_LEAD

    def place_shunt(x, y, stack):
        bx = x + USIM_INSET
        sch.wire((x, y), (bx, y))
        top = y + USIM_DROP
        sch.wire((bx, y), (bx, top))
        for i, (kind, ref, v) in enumerate(stack):
            # rotate 1: pin 2 on top, pin 1 below
            part = sch.add(kind, bx, top + USIM_PART // 2, _usim_value(v, unit[kind]),
                           name=ref, rotate=1)
            bottom = part.pin(1)
            if i < len(stack) - 1:
                sch.wire(bottom, (bx, bottom[1] + USIM_STACK))
                top = bottom[1] + USIM_STACK
            else:
                sch.gnd(bottom)
        end = bx + USIM_EXIT
        sch.wire((bx, y), (end, y))
        return end

    x_end = 0
    for secs, y, num, tank in ((arms[0], y1, 2, tanks[0]), (arms[1], y2, 3, tanks[1])):
        x = xc
        for kind, item in secs:
            if kind == "series":
                x = place_series(x, y, *item)
            elif kind == "tank":
                x = place_tank(x, y, *item)
            else:
                x = place_shunt(x, y, item)
        xe = x + 60
        port = sch.add("Pac", xe, y + USIM_PORT_DROP, Num=num, Z=f"{r0:g}", name=f"P{num}")
        sch.gnd(port.pin(2))
        sch.wire((x, y), (xe, y), port.pin(1))
        x_end = max(x_end, xe)
        sch.text(xc + 20, y - 60 - (USIM_TANK_H + 30 if tank else 0),
                 f"{names['p2']} arm: P1 (common) -> P2" if num == 2
                 else f"{names['p3']} arm: P1 (common) -> P3", size=12, color="#404040")

    # simulation and notes
    ty = y2 + arm_depth(arms[1]) + 80
    start = max(fstart_mhz, 1e-3) * 1e6
    sch.add(".SP", x0, ty, "lin", _usim_value(start, "Hz").replace(" ", ""),
            _usim_value(fstop_mhz * 1e6, "Hz").replace(" ", ""), str(int(npts)))
    parts_txt = "exact values" if series == "exact" else f"nearest {series} values"
    notes = [title or "LC LPF/HPF diplexer",
             f"{band_text(lpf_els, hpf_els, fc_mhz, *(band or ()))}, Z0 = {r0:g} ohm, {parts_txt}",
             f"P1 = common, P2 = {names['a2']} output, P3 = {names['a3']} output:",
             "plot dB(S[2,1]), dB(S[3,1]) and dB(S[1,1])",
             f"Generated by {PROGRAM_NAME} {__version__} ({REVISION_DATE})"]
    if q_info:
        notes.append("L and C are ideal here; the designer's component Q is not included:")
        notes.append(f"  {q_info}")
    # one Text item per line: uSimmics 5.9 shows a "\n" inside a text literally
    for k, line in enumerate(notes):
        sch.text(x0 + 260, ty - 10 + 20 * k, line, size=12)
    sch.properties["View"] = f"0,0,{max(1039, x_end + 200)},{max(800, ty + 200)},1,0,0"
    return sch


def export_usimmics_sch(filename, lpf_els, hpf_els, r0, fc_mhz, title=None, fstart_mhz=10.0,
                        fstop_mhz=400.0, npts=401, series="exact", q_info=None, band=None):
    """Writes the diplexer as a uSimmics 5.9 / QucsStudio schematic (.sch)."""
    if q_info is None and has_losses(lpf_els, hpf_els):
        q_info = "finite Q on some parts"
    build_usimmics_diplexer(lpf_els, hpf_els, r0, fc_mhz, title, fstart_mhz, fstop_mhz, npts,
                            series, q_info, band).save(filename)


# =============================================================================
# Smith chart
# =============================================================================

SMITH_TRACES = {            # name: (row, col, color)
    "S11": (0, 0, "#2ca02c"),
    "S22": (1, 1, "#1f77b4"),
    "S33": (2, 2, "#d62728"),
}


def draw_smith_grid(ax):
    """Draws a normalized impedance Smith chart grid on a matplotlib Axes."""
    from matplotlib.patches import Circle
    ax.clear()
    ax.set_aspect("equal")
    ax.axis("off")
    grid = dict(fill=False, ec="#c8c8c8", lw=0.8, zorder=1)
    boundary = Circle((0, 0), 1, fill=False, ec="#555", lw=1.3, zorder=2)
    ax.add_patch(boundary)
    clip = Circle((0, 0), 1, transform=ax.transData)
    ax.plot([-1, 1], [0, 0], color="#c8c8c8", lw=0.8, zorder=1)

    for r in (0.2, 0.5, 1.0, 2.0, 5.0):
        ax.add_patch(Circle((r / (1 + r), 0), 1 / (1 + r), **grid))
        ax.text((r - 1) / (r + 1) + 0.01, 0.015, f"{r:g}", fontsize=7.5,
                color="#777", ha="left", va="bottom", zorder=3)

    for x in (0.2, 0.5, 1.0, 2.0, 5.0):
        for sign in (1, -1):
            arc = Circle((1, sign / x), 1 / x, **grid)
            ax.add_patch(arc)
            arc.set_clip_path(clip)
            g = (complex(0, sign * x) - 1) / (complex(0, sign * x) + 1)   # gamma at z = jx
            ax.text(g.real * 1.08, g.imag * 1.08, f"{'+' if sign > 0 else '−'}j{x:g}",
                    fontsize=7.5, color="#777", ha="center", va="center", zorder=3)
    ax.plot(0, 0, "+", color="#999", ms=8, zorder=2)
    ax.set_xlim(-1.18, 1.18)
    ax.set_ylim(-1.18, 1.18)


MAX_MARKERS = 6
MARKER_COLORS = ("#111111", "#e07b00", "#8e44ad", "#00838f", "#c2185b", "#5d6d00")


def marker_s_params(lpf_els, hpf_els, r0, marker_freqs_mhz):
    """
    S-matrices at the exact marker frequencies (not snapped to the sweep).
    Returns [(label, color, f_mhz, 3x3 S)], labels M1.. in the order given;
    entries of None are skipped but keep their number.
    """
    out = []
    for k, f in enumerate(marker_freqs_mhz):
        if f is None:
            continue
        s = compute_full_3port_s_matrix(lpf_els, hpf_els, f * 1e6, r0)
        out.append((f"M{k + 1}", MARKER_COLORS[k % len(MARKER_COLORS)], f, s))
    return out


_LEVEL_SPEC = re.compile(
    r"^\s*S\s*([123])\s*([123])\s*[=@]\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*(?:dB)?"
    r"\s*(?:[:#]\s*(\d+))?\s*$", re.IGNORECASE)


def parse_marker_spec(text):
    """
    A marker is either a frequency in MHz ("145") or a level on a trace:
    "S21=-20" places it where |S21| crosses -20 dB; "S11=-20:2" picks the
    second crossing (counting up in frequency). '@' may replace '=', and a
    trailing "dB" is allowed. Returns a dict; raises ValueError if unreadable.
    """
    txt = str(text).strip()
    try:
        f = float(txt)
    except ValueError:
        m = _LEVEL_SPEC.match(txt)
        if not m:
            raise ValueError(f"'{txt}' is neither a frequency in MHz nor a level such as S21=-20")
        i, j = int(m.group(1)), int(m.group(2))
        n = int(m.group(4)) if m.group(4) else None
        if n is not None and n < 1:
            raise ValueError("the crossing number after ':' starts at 1")
        return {"kind": "level", "ij": (i - 1, j - 1), "name": f"S{i}{j}",
                "level": float(m.group(3)), "n": n}
    if f <= 0:
        raise ValueError("frequency must be positive")
    return {"kind": "freq", "f": f}


def level_crossings(lpf_els, hpf_els, r0, ij, level_db, freqs_mhz, s_grid=None):
    """
    Frequencies (MHz, ascending) within the sweep where |S_ij| crosses level_db.
    Sign changes on the sweep grid are refined by bisection on the exact
    S-parameters, so the result does not depend on the number of points
    (crossings closer together than one sweep step can be missed).
    """
    i, j = ij
    freqs = np.asarray(freqs_mhz, dtype=float)
    if s_grid is None:
        s_grid = np.array([compute_full_3port_s_matrix(lpf_els, hpf_els, f * 1e6, r0)
                           for f in freqs])
    g = 20 * np.log10(np.maximum(np.abs(s_grid[:, i, j]), 1e-300)) - level_db

    def exact(f):
        s = compute_full_3port_s_matrix(lpf_els, hpf_els, f * 1e6, r0)
        return 20 * math.log10(max(abs(s[i, j]), 1e-300)) - level_db

    out = []
    for k in range(len(freqs) - 1):
        a, b = g[k], g[k + 1]
        if a == 0:
            out.append(float(freqs[k]))
        elif a * b < 0:
            lo, hi, glo = freqs[k], freqs[k + 1], a
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                gm = exact(mid)
                if gm == 0:
                    lo = hi = mid
                    break
                if (gm < 0) == (glo < 0):
                    lo, glo = mid, gm
                else:
                    hi = mid
            out.append(float(0.5 * (lo + hi)))
    if len(g) and g[-1] == 0:
        out.append(float(freqs[-1]))
    return out


def resolve_marker_specs(texts, lpf_els, hpf_els, r0, freqs_mhz, s_grid=None):
    """
    Turns up to MAX_MARKERS marker entries (frequencies or level specs) into
    frequencies. Returns one item per slot: None for a blank slot, else a dict
    with label, color, desc (what defines it), f (MHz, or None if a level is
    not reached) and note. Raises ValueError naming the slot for bad input.
    """
    out, cache = [], {}
    for k, text in enumerate(list(texts)[:MAX_MARKERS]):
        if text is None or str(text).strip() == "":
            out.append(None)
            continue
        label = f"M{k + 1}"
        try:
            spec = parse_marker_spec(text)
        except ValueError as exc:
            raise ValueError(f"Marker {label}: {exc}.")
        item = {"label": label, "color": MARKER_COLORS[k % len(MARKER_COLORS)],
                "spec": spec, "note": ""}
        if spec["kind"] == "freq":
            item.update(f=spec["f"], desc=f"{spec['f']:g} MHz")
        else:
            key = (spec["ij"], spec["level"])
            if key not in cache:
                cache[key] = level_crossings(lpf_els, hpf_els, r0, spec["ij"], spec["level"],
                                             freqs_mhz, s_grid)
            hits = cache[key]
            n = spec["n"] or 1
            desc = f"{spec['name']} = {spec['level']:g} dB"
            if spec["n"] or len(hits) > 1:
                desc += f" #{n}"
            item["desc"] = desc
            if n <= len(hits):
                item["f"] = hits[n - 1]
            else:
                item["f"] = None
                item["note"] = ("not reached in sweep" if not hits
                                else f"only {len(hits)} crossing{'s' if len(hits) > 1 else ''}")
        out.append(item)
    return out


def format_impedance(gamma, r0):
    """'R ± jX' string for a reflection coefficient (or 'open' at |Γ| = 1, Γ = 1)."""
    if abs(1 - gamma) < 1e-12:
        return "open"
    z = r0 * (1 + gamma) / (1 - gamma)
    return f"{z.real:.2f} {'+' if z.imag >= 0 else '−'} j{abs(z.imag):.2f}"


def db_text(z, decimals=3, floor_db=-200.0):
    """|z| in dB as text; values below floor_db (numerical nulls) shown as '< floor'."""
    db = 20 * math.log10(max(abs(z), 1e-300))
    return f"< {floor_db:g}" if db < floor_db else f"{db:.{decimals}f}"


def vswr_of(gamma):
    m = abs(gamma)
    return float("inf") if m >= 1 - 1e-12 else (1 + m) / (1 - m)


def draw_smith_chart(ax, freqs_mhz, s_params, r0, fc_mhz=None, traces=("S11", "S22", "S33"),
                     title=None, markers=None, fc_label="fc"):
    """
    Plots reflection parameters on a Smith chart.
    s_params: array of shape (n_freq, 3, 3). Returns {trace name: line artist}.
    markers: optional list from marker_s_params(), drawn as labeled points.
    """
    draw_smith_grid(ax)
    lines = {}
    placed = []                     # marker label positions, to avoid stacked labels
    for name in traces:
        i, j, color = SMITH_TRACES[name]
        g = s_params[:, i, j]
        (line,) = ax.plot(g.real, g.imag, color=color, lw=1.8, label=name, zorder=4)
        lines[name] = line
        ax.plot(g.real[0], g.imag[0], "o", ms=5, mfc="white", mec=color, zorder=5)
        ax.plot(g.real[-1], g.imag[-1], "s", ms=5, mfc=color, mec=color, zorder=5)
        if fc_mhz is not None and freqs_mhz[0] <= fc_mhz <= freqs_mhz[-1]:
            k = int(np.argmin(np.abs(freqs_mhz - fc_mhz)))
            ax.plot(g.real[k], g.imag[k], "D", ms=6, mfc="#ffd400", mec="black", zorder=6)
        for label, color_m, _f, sm in (markers or []):
            gm = sm[i, j]
            ax.plot(gm.real, gm.imag, "o", ms=7, mfc=color_m, mec="white", mew=1.2, zorder=8)
            if all(abs(gm - q) > 0.07 for q in placed):     # label only if not crowded
                ax.annotate(label, (gm.real, gm.imag), xytext=(5, 5), textcoords="offset points",
                            fontsize=8, fontweight="bold", color=color_m, zorder=9)
                placed.append(gm)
    if lines:
        handles = list(lines.values())
        from matplotlib.lines import Line2D
        handles += [Line2D([], [], ls="", marker="o", mfc="white", mec="#444", label=f"{freqs_mhz[0]:g} MHz"),
                    Line2D([], [], ls="", marker="s", mfc="#444", mec="#444", label=f"{freqs_mhz[-1]:g} MHz")]
        if fc_mhz is not None:
            handles.append(Line2D([], [], ls="", marker="D", mfc="#ffd400", mec="black",
                                  label=f"{fc_label} {fc_mhz:.6g} MHz"))
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.98, 1.0),
                  fontsize=8.5, frameon=False)
    ax.set_title(title or f"Smith chart (Z0 = {r0:g} Ω)", fontsize=11)
    return lines


def save_smith_chart(filename, freqs_mhz, s_params, r0, fc_mhz=None,
                     traces=("S11", "S22", "S33"), title=None, markers=None, fc_label="fc"):
    """Saves a Smith chart as PNG, SVG or PDF (chosen by file extension)."""
    from matplotlib.figure import Figure
    fig = Figure(figsize=(7.5, 6), dpi=150)
    ax = fig.add_subplot(111)
    draw_smith_chart(ax, np.asarray(freqs_mhz), s_params, r0, fc_mhz, traces, title, markers,
                     fc_label)
    fig.tight_layout()
    fig.savefig(filename, facecolor="white")


# =============================================================================
# Monte Carlo tolerance analysis
# =============================================================================
# Same method as RF_filter_LC_designer_GUI rev34+: every part gets its own
# random multiplier (1 + delta) per trial, with delta uniform in [-tol, +tol]
# or Gaussian with sigma = tol/3 clipped at +/-tol. The nominal values are the
# analyzed ones (exact or E-series). Each trial is a full 3-port analysis.

MC_MAX_ITERATIONS = 5000
MC_MAX_DRAWN = 1000          # trial curves drawn in 'All curves' mode (extremes use every trial)
MC_MAX_STORED = 4_000_000    # iterations x sweep points kept for plotting
MC_DISTRIBUTIONS = (("uniform", "Uniform (±tol)"), ("gaussian", "Gaussian (tol = 3σ)"))
MC_TRACES = {                # trace: (row, col, trial color, label)
    "S21": (1, 0, "#1f77b4", "S21 LPF"),
    "S31": (2, 0, "#d62728", "S31 HPF"),
    "S11": (0, 0, "#2ca02c", "S11 common"),
    "S23": (1, 2, "#9467bd", "S23 isolation"),
}
MC_PANELS = (("thru", "S21 / S31", ("S21", "S31")),
             ("S11", "S11 common port", ("S11",)),
             ("S23", "S23 isolation", ("S23",)))
_DB3 = -10 * math.log10(2.0)


def mc_draw_factors(tol_frac, dist, rng):
    """
    Random multipliers (1 + delta) for one Monte Carlo trial.
    tol_frac : array of tolerances as fractions (0.05 = 5 %)
    dist     : 'uniform'  - delta uniformly distributed in [-tol, +tol]
               'gaussian' - normal with sigma = tol/3, clipped at +/-tol
    """
    tol = np.asarray(tol_frac, dtype=float)
    if dist == "gaussian":
        d = np.clip(rng.normal(0.0, 1.0, tol.size) * tol / 3.0, -tol, tol)
    else:
        d = rng.uniform(-1.0, 1.0, tol.size) * tol
    return 1.0 + d


# How each part of a pair element is described in the tables ("trap L", "tank C", ...)
PART_ROLE = {"shunt_LC": "trap", "series_LC": "series", "shunt_LCp": "shunt",
             "series_LCp": "tank"}


def mc_parts(lpf_els, hpf_els):
    """
    Every physical part of the diplexer, in the order the factors are applied:
    [(ref, kind "L"/"C", description, value)], low-pass arm first. A trap gives
    two parts (its L and its C).
    """
    lpf_refs, hpf_refs = part_refs(lpf_els, hpf_els)
    dup = design_kind_of(lpf_els, hpf_els) == "duplexer"
    out = []
    for elements, refs in ((lpf_els, lpf_refs), (hpf_els, hpf_refs)):
        for (el_type, val), ref_list in zip(elements, refs):
            where = PART_ROLE.get(el_type, el_type.split("_")[0])
            if dup and el_type == "shunt_LC":
                where = "shunt"          # a shunt series resonator, not a notch trap
            for ref, (kind, v) in zip(ref_list, element_parts(el_type, val)):
                out.append((ref, kind, f"{where} {kind}", v))
    return out


def mc_apply_factors(lpf_els, hpf_els, factors):
    """Element lists with every part value multiplied by its factor (mc_parts order)."""
    it = iter(factors)
    out = []
    for elements in (lpf_els, hpf_els):
        arm = []
        for el_type, val in elements:
            if is_pair(el_type):
                arm.append((el_type, (with_q(val[0] * next(it), part_q(val[0])),
                                      with_q(val[1] * next(it), part_q(val[1])))))
            else:
                arm.append((el_type, with_q(val * next(it), part_q(val))))
        out.append(arm)
    return out[0], out[1]


def _mc_crossing(f, y, level, direction, pick, refine=None):
    """
    Frequency where y crosses level in the given direction (+1 rising, -1
    falling); pick 0 = first, -1 = last. None if there is none. With refine (a
    function giving y on any frequency array), the bracketing sweep interval is
    re-evaluated on a 33-point grid before interpolating, which makes the
    result independent of the sweep spacing to a few Hz.
    """
    above = y >= level
    idx = np.nonzero(above[1:] != above[:-1])[0]
    hits = [i for i in idx if (y[i + 1] > y[i]) == (direction > 0)]
    if not hits:
        return None
    i = hits[pick]
    if refine is not None:
        ff = np.linspace(f[i], f[i + 1], 33)
        yy = refine(ff)
        sub = _mc_crossing(ff, yy, level, direction, pick)
        if sub is not None:
            return sub
    y0, y1 = y[i], y[i + 1]
    t = 0.0 if y1 == y0 else (level - y0) / (y1 - y0)
    return float(f[i] + t * (f[i + 1] - f[i]))


def _db(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-300))


def mc_trial_summary(freqs_mhz, s, s_ref, lpf_els=None, hpf_els=None, r0=None, band=False,
                     s11_mask=None):
    """
    The scalar results of one trial.
    s     : (n_freq, 3, 3) S-matrices over the sweep
    s_ref : (k, 3, 3) S-matrices at the reference frequencies (fc first, or for a
            duplexer f1 and f2, then the markers)
    With the element lists and r0, the -3 dB and crossover frequencies are
    refined on the exact S-parameters; otherwise they are interpolated. A
    duplexer (band=True) has two edges per arm: bp_lo / bp_hi (where S21 rises
    above and falls below -3 dB), bs_lo / bs_hi (S31 falls below and rises
    above -3 dB) and the two crossovers cross_lo / cross_hi. A band-pass / band-pass
    duplexer (band="bpbp") uses the same keys for the edges of its two pass bands
    (bp_* = S21, bs_* = S31, both rising then falling), cross_lo for the S21 = S31
    crossing between the bands, and takes the worst S11 only where s11_mask is True
    (inside the two bands).
    """
    s21, s31, s11 = _db(s[:, 1, 0]), _db(s[:, 2, 0]), _db(s[:, 0, 0])
    if lpf_els is not None:
        sp = lambda ff: sweep_s_params(lpf_els, hpf_els, ff * 1e6, r0)
        r21 = lambda ff: _db(sp(ff)[:, 1, 0])
        r31 = lambda ff: _db(sp(ff)[:, 2, 0])

        def rx(ff):
            m = sp(ff)
            return _db(m[:, 1, 0]) - _db(m[:, 2, 0])
    else:
        r21 = r31 = rx = None
    if band == "bpbp":
        m = s11_mask if s11_mask is not None and np.any(s11_mask) else slice(None)
        return {
            "bp_lo_3db": _mc_crossing(freqs_mhz, s21, _DB3, +1, 0, r21),
            "bp_hi_3db": _mc_crossing(freqs_mhz, s21, _DB3, -1, -1, r21),
            "bs_lo_3db": _mc_crossing(freqs_mhz, s31, _DB3, +1, 0, r31),
            "bs_hi_3db": _mc_crossing(freqs_mhz, s31, _DB3, -1, -1, r31),
            "cross_lo": _mc_crossing(freqs_mhz, s21 - s31, 0.0, +1, 0, rx) or
                        _mc_crossing(freqs_mhz, s21 - s31, 0.0, -1, 0, rx),
            "cross_hi": None,
            "worst_s11": float(np.max(s11[m])),
            "worst_s23": float(np.max(_db(s[:, 1, 2]))),
            "ref": np.stack([_db(s_ref[:, 1, 0]), _db(s_ref[:, 2, 0]), _db(s_ref[:, 0, 0])],
                            axis=1),
        }
    if band:
        return {
            "bp_lo_3db": _mc_crossing(freqs_mhz, s21, _DB3, +1, 0, r21),
            "bp_hi_3db": _mc_crossing(freqs_mhz, s21, _DB3, -1, -1, r21),
            "bs_lo_3db": _mc_crossing(freqs_mhz, s31, _DB3, -1, 0, r31),
            "bs_hi_3db": _mc_crossing(freqs_mhz, s31, _DB3, +1, -1, r31),
            "cross_lo": _mc_crossing(freqs_mhz, s21 - s31, 0.0, +1, 0, rx),
            "cross_hi": _mc_crossing(freqs_mhz, s21 - s31, 0.0, -1, -1, rx),
            "worst_s11": float(np.max(s11)),
            "worst_s23": float(np.max(_db(s[:, 1, 2]))),
            "ref": np.stack([_db(s_ref[:, 1, 0]), _db(s_ref[:, 2, 0]), _db(s_ref[:, 0, 0])],
                            axis=1),
        }
    return {
        "lpf_3db": _mc_crossing(freqs_mhz, s21, _DB3, -1, 0, r21),
        "hpf_3db": _mc_crossing(freqs_mhz, s31, _DB3, +1, -1, r31),
        "cross": _mc_crossing(freqs_mhz, s21 - s31, 0.0, -1, 0, rx),
        "worst_s11": float(np.max(s11)),
        "worst_s23": float(np.max(_db(s[:, 1, 2]))),
        "ref": np.stack([_db(s_ref[:, 1, 0]), _db(s_ref[:, 2, 0]), _db(s_ref[:, 0, 0])], axis=1),
    }


class MonteCarloRun:
    """
    One Monte Carlo run: nominal analysis plus trials added in batches (so a GUI
    can draw while it runs). Plotted traces are stored as |S| (float32).
    """

    def __init__(self, lpf_els, hpf_els, r0, freqs_mhz, tolerances_pct, dist="uniform",
                 seed=None, fc_mhz=None, marker_freqs_mhz=(), marker_labels=(), limits=(),
                 band=None):
        self.lpf, self.hpf, self.r0 = lpf_els, hpf_els, r0
        self.f = np.asarray(freqs_mhz, dtype=float)
        self.parts = mc_parts(lpf_els, hpf_els)
        tol = np.asarray(tolerances_pct, dtype=float)
        if tol.size != len(self.parts):
            raise ValueError("one tolerance per part is needed")
        if np.any(tol < 0) or np.any(tol >= 100):
            raise ValueError("tolerances must be from 0 to 99 %")
        self.tol = tol / 100.0
        self.dist = dist
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        # band = (f1, f2) in MHz for a band-pass / band-stop duplexer: its results are
        # the two edges of each arm, and the reference levels are taken at f1 and f2
        # band = (f1, f2, f3, f4) for a band-pass / band-pass duplexer: the edges of its
        # two pass bands; S11 is then judged inside the bands only
        self.band = tuple(band) if band else None
        self.kind = ("bpbp" if self.band and len(self.band) == 4 else
                     "duplexer" if self.band else "diplexer")
        self.fc = None if self.band else fc_mhz
        self.names = ARM_NAMES[self.kind]
        self.s11_mask = (bpbp_passband_mask(self.f, (self.band[:2], self.band[2:]))
                         if self.kind == "bpbp" else None)
        ref = list(self.band) if self.band else ([fc_mhz] if fc_mhz else [])
        self.ref_f = np.array(ref + list(marker_freqs_mhz), dtype=float)
        self.marker_labels = list(marker_labels)
        self.nominal_s = sweep_s_params(lpf_els, hpf_els, self.f * 1e6, r0)
        self.nominal = {k: np.abs(self.nominal_s[:, r, c]) for k, (r, c, _, _) in MC_TRACES.items()}
        self.nominal_summary = mc_trial_summary(self.f, self.nominal_s, self._ref_s(lpf_els, hpf_els),
                                                lpf_els, hpf_els, r0, self._band_mode(),
                                                self.s11_mask)
        self.runs = {k: [] for k in MC_TRACES}
        self.s11_complex = []            # complex S11 of every trial, for its sensitivity
        self.summaries = []
        self.factors = []
        # Limit lines tested in every trial (shown lines only); group delay is
        # computed only if a delay line needs it.
        self.limits = [normalize_limit_line(l) for l in limits if l.get("show", True)]
        self._need_gd = any(l["plot"] == "gd" for l in self.limits)
        self.limit_margins = []          # per trial: worst margin of each line (NaN = untested)
        self.nominal_limits = self._limit_margins(lpf_els, hpf_els, self.nominal_s)

    def _limit_margins(self, lpf, hpf, s):
        """Worst margin of every limit line for one circuit (NaN where a line is not tested)."""
        if not self.limits:
            return np.zeros(0)
        gd = None
        if self._need_gd:
            _, tau = sweep_group_delay(lpf, hpf, self.f * 1e6, self.r0)
            gd = tau * 1e9
        out = np.full(len(self.limits), np.nan)
        for k, line in enumerate(self.limits):
            res = check_limit_line(line, self.f, limit_trace(line["plot"], line["target"], s, gd))
            if res["passed"] is not None:
                out[k] = res["margin"]
        return out

    def limit_yield(self, s11_spec_db=None):
        """
        (per-line pass fractions, fraction of trials passing every tested line,
        same with worst S11 <= s11_spec_db as well), or None without limit lines.
        """
        if not self.limits or not self.limit_margins:
            return None
        m = np.array(self.limit_margins)                 # (n, lines)
        tested = np.isfinite(m)
        ok = ~tested | (m >= 0)
        per_line = [float(np.mean(ok[:, k])) if tested[:, k].any() else None
                    for k in range(m.shape[1])]
        all_ok = ok.all(axis=1)
        both = None
        if s11_spec_db is not None:
            s11_ok = np.array([t["worst_s11"] <= s11_spec_db for t in self.summaries])
            both = float(np.mean(all_ok & s11_ok))
        return per_line, float(np.mean(all_ok)), both

    def _band_mode(self):
        return "bpbp" if self.kind == "bpbp" else bool(self.band)

    def _ref_s(self, lpf, hpf):
        if self.ref_f.size == 0:
            return np.zeros((0, 3, 3), dtype=complex)
        return sweep_s_params(lpf, hpf, self.ref_f * 1e6, self.r0)

    @property
    def n(self):
        return len(self.summaries)

    def run(self, count, keep_traces=True):
        """Runs count more trials."""
        for _ in range(count):
            fac = mc_draw_factors(self.tol, self.dist, self.rng)
            lpf, hpf = mc_apply_factors(self.lpf, self.hpf, fac)
            s = sweep_s_params(lpf, hpf, self.f * 1e6, self.r0)
            self.summaries.append(mc_trial_summary(self.f, s, self._ref_s(lpf, hpf), lpf, hpf,
                                                   self.r0, self._band_mode(), self.s11_mask))
            self.factors.append(fac)
            s11 = s[:, 0, 0] if self.s11_mask is None else s[self.s11_mask, 0, 0]
            self.s11_complex.append(s11.astype(np.complex64))
            if self.limits:
                self.limit_margins.append(self._limit_margins(lpf, hpf, s))
            if keep_traces:
                for k, (r, c, _, _) in MC_TRACES.items():
                    self.runs[k].append(np.abs(s[:, r, c]).astype(np.float32))

    def statistics(self, s11_spec_db=None):
        """Text table of the spread of the key results over all trials."""
        if not self.summaries:
            return ""
        nom = self.nominal_summary
        dist = dict(MC_DISTRIBUTIONS)[self.dist]
        tol_txt = (f"±{100 * self.tol[0]:g} % on every part" if np.all(self.tol == self.tol[0])
                   else f"±{100 * self.tol.min():g} to ±{100 * self.tol.max():g} % per part")
        lines = [f"{self.n} trials, {dist}, {tol_txt}"
                 + (f", seed {self.seed}" if self.seed is not None else ""), "",
                 f"{'':22}{'nominal':>10}{'mean':>10}{'σ':>9}{'min':>10}{'max':>10}"]

        def row(name, key, unit, pct=False, idx=None):
            if idx is None:
                vals = np.array([t[key] for t in self.summaries if t[key] is not None], dtype=float)
                n0 = nom[key]
            else:
                vals = np.array([t["ref"][idx] for t in self.summaries], dtype=float)
                n0 = nom["ref"][idx]
            missing = self.n - vals.size
            if vals.size == 0 or n0 is None:
                lines.append(f"{name:22}{'not found in the sweep':>49}")
                return
            fmt = (lambda v: f"{v:10.3f}") if unit == "MHz" else (
                lambda v: f"{'< -100':>10}" if v < -100 else f"{v:10.2f}")
            sd = vals.std(ddof=1) if vals.size > 1 else 0.0
            txt = (f"{name:22}{fmt(n0)}{fmt(vals.mean())}{sd:9.3f}{fmt(vals.min())}"
                   f"{fmt(vals.max())}")
            if pct and n0:
                txt += f"  ({(vals.min() / n0 - 1) * 100:+.2f} / {(vals.max() / n0 - 1) * 100:+.2f} %)"
            lines.append(txt)
            if missing:
                lines.append(f"{'':22}({missing} trial{'s' if missing != 1 else ''} without it, excluded)")

        k = 0
        if self.kind == "bpbp":
            n2, n3 = self.names["s2"], self.names["s3"]
            row(f"{n2} lower −3 dB (MHz)", "bp_lo_3db", "MHz", pct=True)
            row(f"{n2} upper −3 dB (MHz)", "bp_hi_3db", "MHz", pct=True)
            row(f"{n3} lower −3 dB (MHz)", "bs_lo_3db", "MHz", pct=True)
            row(f"{n3} upper −3 dB (MHz)", "bs_hi_3db", "MHz", pct=True)
            row("S21 = S31 at (MHz)", "cross_lo", "MHz", pct=True)
            f1, f2, f3, f4 = self.band
            row(f"S21 at {f1:g} MHz (dB)", None, "dB", idx=(0, 0))
            row(f"S21 at {f2:g} MHz (dB)", None, "dB", idx=(1, 0))
            row(f"S31 at {f3:g} MHz (dB)", None, "dB", idx=(2, 1))
            row(f"S31 at {f4:g} MHz (dB)", None, "dB", idx=(3, 1))
            k = 4
        elif self.band:
            row("BPF lower −3 dB (MHz)", "bp_lo_3db", "MHz", pct=True)
            row("BPF upper −3 dB (MHz)", "bp_hi_3db", "MHz", pct=True)
            row("BSF lower −3 dB (MHz)", "bs_lo_3db", "MHz", pct=True)
            row("BSF upper −3 dB (MHz)", "bs_hi_3db", "MHz", pct=True)
            row("Lower S21 = S31 (MHz)", "cross_lo", "MHz", pct=True)
            row("Upper S21 = S31 (MHz)", "cross_hi", "MHz", pct=True)
            row("S21 at f1 (dB)", None, "dB", idx=(0, 0))
            row("S31 at f1 (dB)", None, "dB", idx=(0, 1))
            row("S21 at f2 (dB)", None, "dB", idx=(1, 0))
            row("S31 at f2 (dB)", None, "dB", idx=(1, 1))
            k = 2
        else:
            row("LPF −3 dB (MHz)", "lpf_3db", "MHz", pct=True)
            row("HPF −3 dB (MHz)", "hpf_3db", "MHz", pct=True)
            row("S21 = S31 at (MHz)", "cross", "MHz", pct=True)
            if self.fc:
                row("S21 at fc (dB)", None, "dB", idx=(0, 0))
                row("S31 at fc (dB)", None, "dB", idx=(0, 1))
                k = 1
        row("Worst S11 in bands (dB)" if self.kind == "bpbp" else "Worst S11 (dB)",
            "worst_s11", "dB")
        row("Worst S23 (dB)", "worst_s23", "dB")
        if s11_spec_db is not None:
            ok = sum(1 for t in self.summaries if t["worst_s11"] <= s11_spec_db)
            nom_ok = "meets" if nom["worst_s11"] <= s11_spec_db else "fails"
            lines += ["", f"Yield: {100 * ok / self.n:.1f} % of trials ({ok} of {self.n}) have "
                          f"worst S11{' in the bands' if self.kind == 'bpbp' else ''} ≤ "
                          f"{s11_spec_db:g} dB (nominal {nom_ok} it)"]
        ly = self.limit_yield(s11_spec_db)
        if ly is not None:
            per_line, all_ok, both = ly
            m = np.array(self.limit_margins)
            lines += ["", "Limit lines: worst margin per trial (+ = inside the limit)",
                      f"{'':22}{'nominal':>10}{'mean':>10}{'σ':>9}{'min':>10}{'max':>10}"
                      f"{'yield':>9}"]
            for j, line in enumerate(self.limits):      # (j: k is the marker offset)
                unit = "ns" if line["plot"] == "gd" else "dB"
                name = f"{line['name'][:15]} ({unit})"
                col = m[:, j][np.isfinite(m[:, j])]
                if col.size == 0 or per_line[j] is None:
                    lines.append(f"{name:22}{'outside the sweep, not tested':>49}")
                    continue
                sd = col.std(ddof=1) if col.size > 1 else 0.0
                n0 = self.nominal_limits[j]
                lines.append(f"{name:22}{n0:+10.2f}{col.mean():+10.2f}{sd:9.3f}{col.min():+10.2f}"
                             f"{col.max():+10.2f}{100 * per_line[j]:8.1f}%")
            nom_ok = bool(np.all(~np.isfinite(self.nominal_limits) | (self.nominal_limits >= 0)))
            n_ok = int(round(all_ok * self.n))
            lines.append(f"Mask yield: {100 * all_ok:.1f} % of trials ({n_ok} of {self.n}) pass "
                         f"every limit line (nominal {'passes' if nom_ok else 'fails'})")
            if both is not None:
                lines.append(f"Mask and worst S11 ≤ {s11_spec_db:g} dB together: "
                             f"{100 * both:.1f} %")
        if self.marker_labels:
            lines += ["", "At the markers (nominal frequencies):"]
            for m, label in enumerate(self.marker_labels):
                head = f"{label} {self.ref_f[k + m]:.5g} MHz "
                for c, nm in enumerate(("S21", "S31", "S11")):
                    row(f"{head if c == 0 else ' ' * len(head)}{nm} (dB)", None, "dB",
                        idx=(k + m, c))
        return "\n".join(lines)


# Results analyzed for sensitivity: key, label, unit, kind ("freq" = normalized)
MC_SENS_METRICS_BAND = (("bp_lo_3db", "BPF lower −3 dB", "S21"),
                        ("bp_hi_3db", "BPF upper −3 dB", "S21"),
                        ("bs_lo_3db", "BSF lower −3 dB", "S31"),
                        ("bs_hi_3db", "BSF upper −3 dB", "S31"),
                        ("s11", "S11 response", "S11"))
MC_SENS_METRICS = (("lpf_3db", "LPF −3 dB", "S21"), ("s21_fc", "S21 at fc", "S21"),
                   ("hpf_3db", "HPF −3 dB", "S31"), ("s31_fc", "S31 at fc", "S31"),
                   ("s11", "S11 response", "S11"))
MC_SENS_MIN_EXTRA = 10       # trials needed beyond the number of parts


def mc_sensitivity(run):
    """
    Component sensitivities from the trials of a Monte Carlo run.

    Each result y (the -3 dB frequencies and S21 / S31 at fc) is fitted by
    least squares to all the part deviations at once,
        y ≈ y0 + Σ b_i δ_i,      δ_i = x_i / x_i,nominal - 1,
    and each part's share of the spread is b_i² var(δ_i) / (Σ_j b_j² var(δ_j) +
    residual variance). The deviations are drawn independently, so their
    covariance is zero and these terms make up the variance; the shares add up
    to about the fit's R² (the part of the spread the linear model explains). For a frequency the slope is
    given normalized, S_i = (∂f/f)/(∂x/x) in %/%; for a level in dB per +1 %.

    S11 is treated as the complex reflection over the whole sweep, not as its
    worst value: the worst S11 is a maximum that jumps between ripple peaks, and
    for a perfectly matched (Butterworth) design it worsens with a deviation of
    either sign, so a straight-line fit to it explains almost nothing. Instead
    ΔS11(f) ≈ Σ g_i(f) δ_i is fitted at every frequency (g_i complex), and each
    part's share is Σ_f |g_i|² var(δ_i) / Σ_f E|ΔS11|²: its part of the mean
    square change in S11. Its "slope" is the rms |g_i| for +1 % on that part,
    in dB (the size of the reflection a 1 % error adds).

    Returns None if there are too few trials, else a dict:
      parts: [(ref, kind, description)],  n: trials used,
      metrics: {key: {label, unit, slope (array), share (array, fraction),
                      effect (array: the σ of the result caused by that part
                      alone, in MHz or dB; for S11 the rms ΔS11 in dB),
                      r2, sigma (of y), sum_slope (frequencies), n}}
    """
    if run is None or run.n < len(run.parts) + MC_SENS_MIN_EXTRA:
        return None
    X = np.array(run.factors, dtype=float) - 1.0                 # (n, parts)
    out = {"parts": [(ref, kind, desc) for ref, kind, desc, _ in run.parts], "n": run.n,
           "metrics": {}}
    nom = run.nominal_summary
    names = getattr(run, "names", ARM_NAMES["diplexer"])
    for key, label, _trace in (MC_SENS_METRICS_BAND if getattr(run, "band", None)
                               else MC_SENS_METRICS):
        if getattr(run, "kind", "") == "bpbp":
            label = label.replace("BPF", names["s2"]).replace("BSF", names["s3"])
        if key == "s11":
            if len(run.s11_complex) != run.n:
                continue
            Y = np.array(run.s11_complex, dtype=complex)            # (n, freqs)
            Xc = X - X.mean(axis=0)
            Yc = Y - Y.mean(axis=0)
            G, *_ = np.linalg.lstsq(Xc, Yc, rcond=None)              # (parts, freqs)
            var_x = (Xc * Xc).sum(axis=0) / (run.n - 1)
            tot = float(np.sum(np.abs(Yc) ** 2)) / (run.n - 1)
            res = Yc - Xc @ G
            contrib = (np.abs(G) ** 2).sum(axis=1) * var_x
            g_rms = np.sqrt((np.abs(G) ** 2).mean(axis=1))
            eff_lin = np.sqrt(contrib / Y.shape[1])          # rms ΔS11 from this part alone
            out["metrics"][key] = dict(
                effect=20 * np.log10(np.maximum(eff_lin, 1e-12)), effect_unit="dB rms",
                label=label, unit="dB",
                share=contrib / (contrib.sum() + float(np.sum(np.abs(res) ** 2)) / (run.n - 1))
                if tot > 0 else 0 * contrib,
                slope=20 * np.log10(np.maximum(g_rms * 0.01, 1e-12)),
                r2=1.0 - float(np.sum(np.abs(res) ** 2)) / float(np.sum(np.abs(Yc) ** 2))
                if tot > 0 else 0.0,
                sigma=20 * math.log10(max(math.sqrt(tot / Y.shape[1]), 1e-12)), n=run.n,
                sum_slope=None)
            continue
        if key in ("s21_fc", "s31_fc"):
            if not run.fc:
                continue
            col = 0 if key == "s21_fc" else 1
            y = np.array([t["ref"][0, col] for t in run.summaries], dtype=float)
            y0 = float(nom["ref"][0, col])
            keep = np.isfinite(y)
        else:
            raw = [t[key] for t in run.summaries]
            keep = np.array([v is not None for v in raw])
            y = np.array([v if v is not None else np.nan for v in raw], dtype=float)
            y0 = nom[key]
        if y0 is None or keep.sum() < len(run.parts) + MC_SENS_MIN_EXTRA:
            continue
        Xk, yk = X[keep], y[keep]
        Xc = Xk - Xk.mean(axis=0)
        yc = yk - yk.mean()
        b, *_ = np.linalg.lstsq(Xc, yc, rcond=None)
        var_y = float(yc @ yc) / (yk.size - 1)
        var_x = (Xc * Xc).sum(axis=0) / (yk.size - 1)
        res = yc - Xc @ b
        r2 = 1.0 - float(res @ res) / float(yc @ yc) if var_y > 0 else 0.0
        # each part's variance term over the modeled total (all terms + the residual): the
        # deviations are independent, so chance correlations in a finite sample are dropped
        terms = b * b * var_x
        total = terms.sum() + float(res @ res) / (yk.size - 1)
        share = terms / total if total > 0 else np.zeros_like(b)
        freq = key.endswith("3db")
        slope = b / y0 if freq else b * 0.01                     # %/%, or dB per +1 %
        out["metrics"][key] = dict(effect=np.abs(b) * np.sqrt(var_x),
                                   effect_unit="MHz" if freq else "dB",
                                   label=label, unit="%/%" if freq else "dB/%", slope=slope,
                                   share=share, r2=r2, sigma=math.sqrt(var_y), n=int(yk.size),
                                   sum_slope=float(slope.sum()) if freq else None)
    # The worst margin of each limit line, fitted the same way: which parts decide
    # whether the mask is met
    if getattr(run, "limits", None) and len(run.limit_margins) == run.n:
        M = np.array(run.limit_margins, dtype=float)
        for k, line in enumerate(run.limits):
            y = M[:, k]
            keep = np.isfinite(y)
            if keep.sum() < len(run.parts) + MC_SENS_MIN_EXTRA:
                continue
            Xk, yk = X[keep], y[keep]
            Xc = Xk - Xk.mean(axis=0)
            yc = yk - yk.mean()
            b, *_ = np.linalg.lstsq(Xc, yc, rcond=None)
            var_y = float(yc @ yc) / (yk.size - 1)
            var_x = (Xc * Xc).sum(axis=0) / (yk.size - 1)
            res = yc - Xc @ b
            r2 = 1.0 - float(res @ res) / float(yc @ yc) if var_y > 0 else 0.0
            terms = b * b * var_x
            total = terms.sum() + float(res @ res) / (yk.size - 1)
            unit = "ns" if line["plot"] == "gd" else "dB"
            out["metrics"][f"lim{k}"] = dict(
                effect=np.abs(b) * np.sqrt(var_x), effect_unit=unit,
                label=line["name"], unit=f"{unit}/%", slope=b * 0.01,
                share=terms / total if total > 0 else np.zeros_like(b), r2=r2,
                sigma=math.sqrt(var_y), n=int(yk.size), sum_slope=None, limit=True,
                color=line["color"], target=line["target"], ltype=line["type"])
    return out


def mc_sensitivity_text(sens):
    """Text table of mc_sensitivity() results (part rows, one column pair per result)."""
    if not sens or not sens["metrics"]:
        return ""
    m = sens["metrics"]
    keys = [k for k in m if not m[k].get("limit")]
    lim_keys = [k for k in m if m[k].get("limit")]
    w = 17
    lines = [f"Component sensitivity, {sens['n']} trials: each result fitted to all part "
             "deviations at once.",
             "slope: %/% for a frequency, dB per +1 % for a level; for S11, the rms reflection "
             "that +1 % adds.",
             "share: the part's fraction of the result's variance (for S11, of the mean square "
             "change in S11).", "",
             f"{'':14}" + "".join(f"{m[k]['label']:>{w}}" for k in keys),
             f"{'Ref  Part':14}" + "".join(f"{'slope':>10}{'share':>7}" for k in keys)]
    for p, (ref, kind, desc) in enumerate(sens["parts"]):
        row = f"{ref:5}{desc:9}"
        for k in keys:
            big = m[k]["share"][p] == np.max(m[k]["share"])
            sl = (f"{m[k]['slope'][p]:10.1f}" if k == "s11" else f"{m[k]['slope'][p]:+10.3f}")
            row += f"{sl}{100 * m[k]['share'][p]:6.1f}{'*' if big else ' '}"
        lines.append(row)
    lines.append(f"{'σ of result':14}" + "".join(
        f"{m[k]['sigma']:>10.3f}{'MHz' if m[k]['unit'] == '%/%' else 'dB':>7}" for k in keys))
    lines.append(f"{'Fit R²':14}" + "".join(f"{m[k]['r2']:>10.3f}{'':7}" for k in keys))
    sums = [m[k]["sum_slope"] for k in keys]
    if any(v is not None for v in sums):
        lines.append(f"{'Σ slope':14}" + "".join(
            (f"{v:+10.3f}" if v is not None else f"{'':10}") + f"{'':7}" for v in sums))
    lines.append("")
    lines.append("* = largest contributor. The shares of a result add up to about its R². Σ slope of a")
    lines.append("frequency should be close to −1: all parts 1 % high move every frequency 1 % down.")
    if "s11" in m:
        lines.append("σ of the S11 response is the rms change in S11 over the sweep, in dB.")
    low = [m[k]["label"] for k in keys if m[k]["r2"] < 0.9]
    if low:
        lines.append(f"R² < 0.9 for {', '.join(low)}: at these tolerances the result is clearly")
        lines.append("non-linear in the part values, so the shares are approximate.")
    if lim_keys:
        lines += ["", "Limit lines: worst margin of each line (slope in dB or ns per +1 % on the "
                      "part; + = more margin)",
                  f"{'':14}" + "".join(f"{m[k]['label'][:15]:>{w}}" for k in lim_keys),
                  f"{'Ref  Part':14}" + "".join(f"{'slope':>10}{'share':>7}" for k in lim_keys)]
        for p, (ref, kind, desc) in enumerate(sens["parts"]):
            row = f"{ref:5}{desc:9}"
            for k in lim_keys:
                big = m[k]["share"][p] == np.max(m[k]["share"])
                row += (f"{m[k]['slope'][p]:+10.4f}{100 * m[k]['share'][p]:6.1f}"
                        f"{'*' if big else ' '}")
            lines.append(row)
        lines.append(f"{'σ of margin':14}" + "".join(
            f"{m[k]['sigma']:>10.3f}{m[k]['effect_unit']:>7}" for k in lim_keys))
        lines.append(f"{'Fit R²':14}" + "".join(f"{m[k]['r2']:>10.3f}{'':7}" for k in lim_keys))
        low = [m[k]["label"] for k in lim_keys if m[k]["r2"] < 0.9]
        if low:
            lines.append(f"R² < 0.9 for {', '.join(low)}: the worst point moves along the line "
                         "from trial to trial, so the shares are approximate.")
    top = []
    for k in keys + lim_keys:
        order = np.argsort(m[k]["share"])[::-1][:3]
        top.append(f"{m[k]['label']}{' margin' if m[k].get('limit') else ''}: " + ", ".join(
            f"{sens['parts'][i][0]} {100 * m[k]['share'][i]:.0f} %" for i in order))
    lines += ["", "Largest contributors —"] + [f"  {t}" for t in top]
    return "\n".join(lines)


MC_SENS_VIEWS = (("main", "−3 dB edges + S11", ("lpf_3db", "hpf_3db", "s11")),
                 ("fc", "Levels at fc + S11", ("s21_fc", "s31_fc", "s11")),
                 ("all", "All five results", ("lpf_3db", "s21_fc", "hpf_3db", "s31_fc", "s11")),
                 ("limits", "Limit-line margins", None))
MC_SENS_VIEWS_BAND = (("main", "Pass-band edges + S11", ("bp_lo_3db", "bp_hi_3db", "s11")),
                      ("fc", "Stop-band edges + S11", ("bs_lo_3db", "bs_hi_3db", "s11")),
                      ("all", "All five results", ("bp_lo_3db", "bp_hi_3db", "bs_lo_3db",
                                                   "bs_hi_3db", "s11")),
                      ("limits", "Limit-line margins", None))


MC_SENS_VIEWS_BPBP = (("main", "Band 1 edges + S11", ("bp_lo_3db", "bp_hi_3db", "s11")),
                      ("fc", "Band 2 edges + S11", ("bs_lo_3db", "bs_hi_3db", "s11")),
                      ("all", "All five results", ("bp_lo_3db", "bp_hi_3db", "bs_lo_3db",
                                                   "bs_hi_3db", "s11")),
                      ("limits", "Limit-line margins", None))


def mc_sens_views(band=False):
    """The sensitivity chart views (id, label, result keys) for a diplexer, a duplexer
    (band True) or a band-pass / band-pass duplexer (band "bpbp")."""
    if band == "bpbp":
        return MC_SENS_VIEWS_BPBP
    return MC_SENS_VIEWS_BAND if band else MC_SENS_VIEWS


MC_SENS_VALUES = (("effect", "Effect (1σ)"), ("share", "Share of variance"),
                  ("slope", "Slope per 1 %"))
_SENS_COLORS = {"S21": "#1f77b4", "S31": "#d62728", "S11": "#2ca02c"}


def _sens_value_text(m, k, value, v):
    if value == "share":
        return f"{100 * v:.1f} %"
    if value == "slope":
        return f"{v:.0f} dB" if k == "s11" else f"{v:+.3f} {m['unit']}"
    if k == "s11":
        return f"{v:.0f} dB"
    return f"{v:.3f} {m['effect_unit']}" if v < 10 else f"{v:.2f} {m['effect_unit']}"


def mc_draw_sensitivity(fig, sens, title=None, keys=("lpf_3db", "hpf_3db", "s11"),
                        value="effect"):
    """
    Bar charts of the component sensitivities, one panel per result: a rounded
    bar per part on a light track, scaled to the largest part in that panel,
    with the value at the right.
      value = "effect": the 1σ change of the result that the part causes alone
              (MHz or dB; for S11 the rms change in S11, in dB),
              "share" : its fraction of the result's variance,
              "slope" : the change for +1 % on the part (%/% or dB/%).
    """
    fig.clear()
    if not sens or not sens["metrics"]:
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.5, 0.5, "Run more trials to see the sensitivities\n"
                          f"(at least the number of parts + {MC_SENS_MIN_EXTRA}).",
                ha="center", va="center", fontsize=11, color="#555")
        return
    if keys is None:                                     # the limit-line margins
        keys = [k for k, v in sens["metrics"].items() if v.get("limit")][:6]
    keys = [k for k in keys if k in sens["metrics"]]
    if not keys:
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.5, 0.5, "No limit lines were tested in this run.\nDefine them with "
                          "Limit lines… on the Response or Group delay tab, then run again.",
                ha="center", va="center", fontsize=11, color="#555")
        return
    axes = fig.subplots(1, len(keys), sharey=True, squeeze=False)[0]
    refs = [p[0] for p in sens["parts"]]
    n = len(refs)
    y = np.arange(n)
    fig_h = fig.get_size_inches()[1] * fig.dpi
    lw = float(np.clip(0.45 * fig_h / (n + 3), 3.0, 11.0))      # bar thickness in points
    for ax, k in zip(axes, keys):
        m = sens["metrics"][k]
        if m.get("limit"):
            trace, color = m["target"], m["color"]
        else:
            trace = dict((a, c) for a, _b, c in MC_SENS_METRICS + MC_SENS_METRICS_BAND)[k]
            color = _SENS_COLORS[trace]
        raw = np.asarray(m[value], dtype=float)
        if value == "slope" and k == "s11":
            mag = 10 ** (raw / 20)             # dB values: scale the bars by the linear size
        elif value == "effect" and k == "s11":
            mag = 10 ** (raw / 20)
        else:
            mag = np.abs(raw)
        top = float(mag.max()) or 1.0
        frac = mag / top
        big = int(np.argmax(mag))
        for yi in y:
            ax.plot([0, 1], [yi, yi], color="#e6eaf0", lw=lw, solid_capstyle="round", zorder=1)
            if frac[yi] > 0:
                ax.plot([0, max(frac[yi], 1e-3)], [yi, yi], color=color, lw=lw,
                        solid_capstyle="round", zorder=2, alpha=1.0 if yi == big else 0.8)
            ax.annotate(_sens_value_text(m, k, value, raw[yi]), (1.0, yi),
                        xytext=(lw / 2 + 4, 0), textcoords="offset points", va="center",
                        ha="left", fontsize=7.5, color="#333",
                        fontweight="bold" if yi == big else "normal")
        # room on the right for the value text (~80 px) and on the left for the round cap
        ax_px = ax.get_position().width * fig.get_size_inches()[0] * fig.dpi
        text_px = 82 + lw
        ax.set_xlim(-lw / max(ax_px - text_px, 40), 1 + text_px / max(ax_px - text_px, 40))
        ax.set_ylim(n - 0.4, -0.6)
        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_visible(False)
        ax.set_xticks([])
        ax.tick_params(axis="y", length=0, labelsize=8.5)
        if value == "effect":
            sig = (f"total σ {m['sigma']:.3g} MHz" if m["unit"] == "%/%" else
                   f"total rms ΔS11 {m['sigma']:.1f} dB" if k == "s11" else
                   f"total σ {m['sigma']:.3g} {m['effect_unit']}")
        else:
            sig = f"R² = {m['r2']:.2f}"
        name = ("S11 over the sweep" if k == "s11" else
                f"{m['label'][:16]}\n{trace} {m['ltype']} margin" if m.get("limit") else
                f"{trace}: {m['label']}")
        ax.set_title(f"{name}\n{sig}", fontsize=8.5 if len(keys) > 3 else 9, color=color,
                     loc="left")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(refs)
    for lab in axes[0].get_yticklabels():
        lab.set_color("#1f4e9c")
        lab.set_fontweight("bold")
    fig.suptitle((f"{title} — component sensitivity" if title else "Component sensitivity")
                 + f", {sens['n']} trials", fontsize=10)
    notes = {"effect": "Effect: the 1σ change each part causes on its own (S11: the rms change).",
             "share": "Share: each part's fraction of the variance of the result.",
             "slope": "Slope: change for +1 % on the part (S11: the reflection a 1 % error adds)."}
    fig.text(0.5, 0.005, notes[value] + "  Bars: relative to the largest part.",
             ha="center", va="bottom", fontsize=7.5, color="#555")


def mc_draw(fig, run, panels=("thru", "S11"), extremes=False, floor_db=-60.0,
            max_drawn=MC_MAX_DRAWN, title=None, markers=(), ham=False):
    """
    Draws a Monte Carlo run: nominal curves and either every trial (up to
    max_drawn) or the min / max envelope of all trials. Returns {panel: axes}.
    markers: the Response plot's markers, [{'label', 'color', 'f' (MHz), 'level':
    (trace name, dB) or None}], drawn as labeled dotted lines on every panel (a level
    marker also as a dotted horizontal line on the panel of its trace).
    ham: amateur band zones on every panel (named on the bottom one).
    """
    from matplotlib.lines import Line2D
    fig.clear()
    panels = [p for p in panels if p in {k for k, _, _ in MC_PANELS}] or ["thru"]
    axes = fig.subplots(len(panels), 1, sharex=True, squeeze=False)[:, 0]
    f = run.f
    n = run.n
    for i, (key, ax) in enumerate(zip(panels, axes)):
        _, label, traces = next(p for p in MC_PANELS if p[0] == key)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(f[0], f[-1])
        ax.set_ylim(min(floor_db, -5), 2)
        ax.set_ylabel(f"{label} (dB)", fontsize=9)
        if ham:
            draw_ham_bands(ax, label=i == len(panels) - 1)
        for fv in ((getattr(run, "band", None) or ()) or ([run.fc] if run.fc else [])):
            if f[0] <= fv <= f[-1]:
                ax.axvline(fv, color="#888", linestyle="--", linewidth=0.9)
        if key == "thru":
            ax.axhline(_DB3, color="#bbb", linestyle=":", linewidth=0.9)
        handles = []
        for tr in traces:
            color, tlabel = MC_TRACES[tr][2], MC_TRACES[tr][3]
            if getattr(run, "band", None):           # S21 BPF / S31 BSF for a duplexer
                nm = getattr(run, "names", ARM_NAMES["duplexer"])
                tlabel = tlabel.replace("LPF", nm["s2"]).replace("HPF", nm["s3"])
            ys = run.runs[tr]
            if ys and extremes:
                arr = 20 * np.log10(np.maximum(np.array(ys, dtype=float), 1e-15))
                lo, hi = arr.min(axis=0), arr.max(axis=0)
                ax.fill_between(f, lo, hi, color=color, alpha=0.15, linewidth=0)
                ax.plot(f, lo, color=color, linewidth=1.0)
                ax.plot(f, hi, color=color, linewidth=1.0)
                handles.append(Line2D([], [], color=color, linewidth=1.0, label=f"{tlabel} min / max"))
            elif ys:
                mc_add_collection(ax, f, ys[:max_drawn], color)
                handles.append(Line2D([], [], color=color, linewidth=1.0, label=f"{tlabel} trials"))
            ax.plot(f, 20 * np.log10(np.maximum(run.nominal[tr], 1e-15)), color="#111",
                    linewidth=1.4, zorder=5)
        handles.append(Line2D([], [], color="#111", linewidth=1.4, label="nominal"))
        panel_limits = [l for l in getattr(run, "limits", ())
                        if l["plot"] == "response" and l["target"] in traces]
        if panel_limits:
            from matplotlib import patheffects
            for line in panel_limits:
                xs, ys = zip(*line["points"])
                ticks = patheffects.withTickedStroke(spacing=9, length=0.55,
                                                     angle=135 if line["type"] == "max" else -135)
                ax.plot(xs, ys, color=line["color"], linewidth=1.8, zorder=6,
                        path_effects=[ticks, patheffects.Normal()])
            handles.append(Line2D([], [], color=panel_limits[0]["color"], linewidth=1.8,
                                  label="limit lines"))
        for m in markers:
            fm = m.get("f")
            if fm is None or not f[0] <= fm <= f[-1]:
                continue
            ax.axvline(fm, color=m["color"], linestyle=":", linewidth=1.2, zorder=7,
                       gid=f"marker:{m['label']}")          # gid: found when dragged
            if i == 0:
                ax.annotate(m["label"], (fm, 1.0), xycoords=("data", "axes fraction"),
                            xytext=(0, -3), textcoords="offset points", ha="center",
                            va="top", fontsize=8, fontweight="bold", color=m["color"],
                            zorder=9, bbox=dict(boxstyle="round,pad=0.15", fc="white",
                                                ec=m["color"], lw=0.8),
                            gid=f"marker:{m['label']}")
            lev = m.get("level")
            if lev and _mc_trace_name(lev[0]) in traces:
                ax.axhline(lev[1], color=m["color"], linestyle=":", linewidth=1.0, zorder=7)
        ax.legend(handles=handles, loc="center right" if key == "thru" else "upper right",
                  fontsize=7.5)
        if i == 0 and n and getattr(run, "limits", None):
            ly = run.limit_yield()
            if ly is not None:
                y_all = 100 * ly[1]
                color = "#008a00" if y_all >= 99.95 else ("#d00000" if y_all < 90 else "#b06000")
                ax.text(1.0, 1.012, f"Mask yield {y_all:.1f} %", transform=ax.transAxes,
                        ha="right", va="bottom", fontsize=9, fontweight="bold", color=color,
                        zorder=8, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color,
                                            lw=1.0))
        if i == 0:
            t = title or "Monte Carlo"
            if n:
                t += f" — {n} trial{'s' if n != 1 else ''}"
                if extremes:
                    t += " (extremes)"
                elif n > max_drawn:
                    t += f" (first {max_drawn} drawn)"
            badge = bool(n and getattr(run, "limits", None))
            ax.set_title(t, fontsize=9.5 if badge else 10.5,
                         loc="left" if badge else "center")      # room for the yield badge
    axes[-1].set_xlabel("Frequency (MHz)")
    return dict(zip(panels, axes))


def _mc_trace_name(name):
    """S12 -> S21, S13 -> S31, S32 -> S23 (reciprocal): the Monte Carlo trace keys."""
    return {"S12": "S21", "S13": "S31", "S32": "S23"}.get(name.upper(), name.upper())


def mc_marker_list(items):
    """mc_draw() markers from resolve_marker_specs() items (frequencies resolved)."""
    out = []
    for it in items:
        if not it or it.get("f") is None:
            continue
        spec = it.get("spec") or {}
        out.append({"label": it["label"], "color": it["color"], "f": it["f"],
                    "level": ((spec["name"], spec["level"]) if spec.get("kind") == "level"
                              else None)})
    return out


def mc_add_collection(ax, f, ys, color):
    """Adds trial curves (|S| values) to an axes as one LineCollection."""
    from matplotlib.collections import LineCollection
    if len(ys) == 0:
        return
    arr = 20 * np.log10(np.maximum(np.array(ys, dtype=float), 1e-15))
    segs = np.stack([np.broadcast_to(f, arr.shape), arr], axis=-1)
    ax.add_collection(LineCollection(segs, colors=color, linewidths=0.5, alpha=0.3, zorder=3),
                      autolim=False)


# =============================================================================
# Limit lines (spec masks)
# =============================================================================
# A limit line is a dict:
#   name    : text shown on the plot and in the results
#   plot    : "response" (dB) or "gd" (group delay, ns)
#   target  : the S-parameter it tests: S21, S31, S11, S23, S22 or S33
#   type    : "max" (the trace must stay at or below the line) or "min" (at or above)
#   points  : [(f_mhz, level), ...], at least 2; joined by straight segments in
#             frequency and level, and it applies only between its first and last
#             frequency. Two points at the same frequency make a vertical step.
#   color  : any matplotlib color (default red)
#   show    : False hides it and leaves it out of the pass/fail result

LIMIT_PLOTS = (("response", "Response (dB)"), ("gd", "Group delay (ns)"))
LIMIT_TARGETS = ("S21", "S31", "S11", "S23", "S22", "S33")
LIMIT_TYPES = ("max", "min")
LIMIT_COLORS = (("Red", "#d00000"), ("Orange", "#ff8c00"), ("Magenta", "#c000c0"),
                 ("Blue", "#0050d0"), ("Green", "#008a00"), ("Black", "#000000"),
                 ("Gray", "#808080"))
_LIMIT_IJ = {"S11": (0, 0), "S21": (1, 0), "S31": (2, 0), "S22": (1, 1), "S33": (2, 2),
             "S23": (1, 2)}


def normalize_limit_line(line):
    """A complete, validated copy of a limit-line dict (raises ValueError if unusable)."""
    out = {"name": str(line.get("name") or "Limit"),
           "plot": str(line.get("plot", "response")).lower(),
           "target": str(line.get("target", "S21")).upper(),
           "type": str(line.get("type", "max")).lower(),
           "color": line.get("color", line.get("colour", "#d00000")),   # "colour": older files
           "show": bool(line.get("show", True))}
    if out["plot"] in ("group delay", "group_delay", "delay"):
        out["plot"] = "gd"
    if out["plot"] not in dict(LIMIT_PLOTS):
        raise ValueError(f"limit line '{out['name']}': plot must be 'response' or 'gd'")
    if out["target"] == "S32":
        out["target"] = "S23"
    if out["target"] in ("S12", "S13"):
        out["target"] = "S" + out["target"][2] + out["target"][1]
    if out["target"] not in LIMIT_TARGETS:
        raise ValueError(f"limit line '{out['name']}': target must be one of {LIMIT_TARGETS}")
    if out["type"] not in LIMIT_TYPES:
        raise ValueError(f"limit line '{out['name']}': type must be 'max' or 'min'")
    pts = []
    for p in line.get("points", ()):
        f, y = float(p[0]), float(p[1])
        if not (math.isfinite(f) and math.isfinite(y)) or f < 0:
            raise ValueError(f"limit line '{out['name']}': bad point ({p[0]}, {p[1]})")
        pts.append((f, y))
    pts.sort(key=lambda p: p[0])            # stable: equal frequencies keep their order
    if len(pts) < 2 or pts[-1][0] <= pts[0][0]:
        raise ValueError(f"limit line '{out['name']}' needs at least 2 points at different "
                         "frequencies")
    out["points"] = pts
    return out


def limit_values(points, freqs_mhz, limit_type="max"):
    """
    The limit at each frequency: linear interpolation between the points, NaN
    outside the line's span. At a vertical step (two points at one frequency)
    the stricter of the two levels applies at that frequency.
    """
    f = np.asarray(freqs_mhz, dtype=float)
    out = np.full(f.shape, np.nan)
    for (f0, y0), (f1, y1) in zip(points[:-1], points[1:]):
        if f1 == f0:
            at = f == f0
            lev = min(y0, y1) if limit_type == "max" else max(y0, y1)
            out[at] = lev if not np.any(np.isfinite(out[at])) else (
                np.fmin(out[at], lev) if limit_type == "max" else np.fmax(out[at], lev))
            continue
        m = (f >= f0) & (f <= f1)
        v = y0 + (y1 - y0) * (f[m] - f0) / (f1 - f0)
        old = out[m]
        out[m] = np.where(np.isfinite(old), np.fmin(old, v) if limit_type == "max"
                          else np.fmax(old, v), v)
    return out


def limit_trace(plot, target, s, gd_ns):
    """The trace a limit line tests: |S| in dB, or group delay in ns."""
    i, j = _LIMIT_IJ[target]
    if plot == "gd":
        return gd_ns[:, i, j]
    return 20 * np.log10(np.maximum(np.abs(s[:, i, j]), 1e-15))


def check_limit_line(line, freqs_mhz, trace):
    """
    Tests one trace against a limit line at every sweep frequency inside the
    line's span. Returns a dict: passed (True / False, or None if no sweep point
    lies in the span), margin (worst margin: positive = inside the limit, in dB
    or ns), f_worst, n_points, n_fail and fail (bool array over the sweep).
    """
    f = np.asarray(freqs_mhz, dtype=float)
    lim = limit_values(line["points"], f, line["type"])
    y = np.asarray(trace, dtype=float)
    ok = np.isfinite(lim) & np.isfinite(y)
    margin = np.where(ok, (lim - y) if line["type"] == "max" else (y - lim), np.nan)
    fail = ok & (margin < 0)
    if not np.any(ok):
        return {"passed": None, "margin": None, "f_worst": None, "n_points": 0, "n_fail": 0,
                "fail": fail}
    k = int(np.nanargmin(margin))
    return {"passed": not bool(np.any(fail)), "margin": float(margin[k]), "f_worst": float(f[k]),
            "n_points": int(ok.sum()), "n_fail": int(fail.sum()), "fail": fail}


def check_limits(lines, freqs_mhz, s, gd_ns=None, plot=None):
    """[(line, result)] for every shown line (of one plot, if plot is given)."""
    out = []
    for line in lines:
        if not line.get("show", True) or (plot and line["plot"] != plot):
            continue
        if line["plot"] == "gd" and gd_ns is None:
            continue
        out.append((line, check_limit_line(line, freqs_mhz,
                                           limit_trace(line["plot"], line["target"], s, gd_ns))))
    return out


def limit_result_text(line, res, unit=None):
    unit = unit or ("ns" if line["plot"] == "gd" else "dB")
    head = f"{line['name']} ({line['target']} {line['type']})"
    if res["passed"] is None:
        return f"{head}: outside the sweep"
    word = "PASS" if res["passed"] else "FAIL"
    return (f"{head}: {word}, margin {res['margin']:+.2f} {unit} at {res['f_worst']:.4g} MHz"
            + (f" ({res['n_fail']} of {res['n_points']} points over)" if res["n_fail"] else ""))


def draw_limit_lines(ax, lines, freqs_mhz, s, gd_ns, plot, show_badge=True):
    """
    Draws the shown limit lines of one plot ("response" or "gd"), with ticks on
    the forbidden side, puts an amber glow under every stretch of the target
    trace that violates a line, marks the worst violation of each failing line
    with its margin, and puts a PASS / FAIL badge (lines passed / tested) above
    the top right corner. Returns the check results [(line, result)].
    """
    results = check_limits(lines, freqs_mhz, s, gd_ns, plot)
    f = np.asarray(freqs_mhz, dtype=float)
    from matplotlib import patheffects
    for line, res in results:
        xs, ys = zip(*line["points"])
        # ticks on the forbidden side: above a max line, below a min line
        ticks = patheffects.withTickedStroke(spacing=9, length=0.55,
                                             angle=135 if line["type"] == "max" else -135)
        ax.plot(xs, ys, color=line["color"], linewidth=1.8, zorder=4, solid_capstyle="butt",
                path_effects=[ticks, patheffects.Normal()])
        if np.any(res["fail"]):
            # failing stretch of the trace: a wide amber glow under it
            y = limit_trace(plot, line["target"], s, gd_ns)
            yy = np.where(res["fail"], y, np.nan)
            ax.plot(f, yy, color="#ffa000", linewidth=7, alpha=0.55, zorder=1.5,
                    solid_capstyle="round")
    for line, res in results:
        if res["passed"] is False:              # label the worst violation in place
            y = limit_trace(plot, line["target"], s, gd_ns)
            k = int(np.argmin(np.abs(f - res["f_worst"])))
            unit = "ns" if plot == "gd" else "dB"
            right = (f[k] - f[0]) > 0.7 * (f[-1] - f[0])     # keep the label inside the plot
            note = ax.annotate(f"{line['name']}: {res['margin']:+.2f} {unit}", (f[k], y[k]),
                               xytext=(-6 if right else 6, 8 if line["type"] == "max" else -8),
                               textcoords="offset points", ha="right" if right else "left",
                               va="bottom" if line["type"] == "max" else "top", fontsize=7.5,
                               color="#b00000", zorder=8, annotation_clip=True,
                               bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#ffa000",
                                         lw=0.8, alpha=0.9))
            note.set_in_layout(False)
            ax.plot(f[k], y[k], "x", color="#b00000", ms=7, mew=2, zorder=8)
    if show_badge and results:
        tested = [r for _, r in results if r["passed"] is not None]
        if tested:
            failed = any(r["passed"] is False for r in tested)
            word, color = ("FAIL", "#d00000") if failed else ("PASS", "#008a00")
            ax.text(1.0, 1.012, f"{word}  {sum(1 for r in tested if r['passed'])}/{len(tested)}",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=10,
                    fontweight="bold", color=color, zorder=8,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color, lw=1.0))
    return results


normalise_limit_line = normalize_limit_line      # older name, kept for existing scripts


# Band zones: shaded frequency bands on the Response, Monte Carlo and V / I plots. The
# default set is the US amateur bands (MHz); the GUI's band editor (or BAND_ZONES in batch
# mode) replaces it with any set: other countries' allocations, commercial, satcom, ...
HAM_BANDS = (("160m", 1.8, 2.0), ("80m", 3.5, 4.0), ("40m", 7.0, 7.3), ("20m", 14.0, 14.35),
             ("15m", 21.0, 21.45), ("10m", 28.0, 29.7), ("6m", 50.0, 54.0),
             ("2m", 144.0, 148.0), ("1.25m", 222.0, 225.0), ("70cm", 420.0, 450.0),
             ("33cm", 902.0, 928.0), ("23cm", 1240.0, 1300.0))
HAM_BAND_COLOR = "#D4A72C"      # zone fill (light amber)
HAM_BAND_TEXT = "#8A6A10"       # band names


DEFAULT_BAND_SET_NAME = "US amateur bands"
BAND_SET_VERSION = 1
MAX_BAND_ZONES = 200
band_zones = [tuple(b) for b in HAM_BANDS]      # the set in use: [(name, start, stop)] MHz
band_set_name = DEFAULT_BAND_SET_NAME


def normalize_bands(bands):
    """[(name, start, stop)] MHz from tuples, lists or {'name', 'start_mhz', 'stop_mhz'}
    dicts, sorted by start. Raises ValueError on a bad entry."""
    out = []
    for k, b in enumerate(bands, start=1):
        if isinstance(b, dict):
            name, a, z = b.get("name", ""), b.get("start_mhz"), b.get("stop_mhz")
        else:
            name, a, z = b
        try:
            a, z = float(a), float(z)
        except (TypeError, ValueError):
            raise ValueError(f"band {k}: start and stop must be numbers (MHz)")
        if not (math.isfinite(a) and math.isfinite(z)) or a <= 0 or z <= a:
            raise ValueError(f"band {k} ({name or 'unnamed'}): needs 0 < start < stop")
        out.append((str(name or "").strip(), a, z))
    if len(out) > MAX_BAND_ZONES:
        raise ValueError(f"at most {MAX_BAND_ZONES} bands")
    return sorted(out, key=lambda b: (b[1], b[2]))


def set_band_zones(bands, name=None):
    """Makes bands (see normalize_bands) the set drawn by draw_ham_bands()."""
    global band_zones, band_set_name
    band_zones = normalize_bands(bands)
    band_set_name = name if name is not None else band_set_name


def save_band_set(filename, bands, name=""):
    """Writes a band set to a JSON file that the GUI and batch mode can load."""
    import json
    data = {"diplexer_band_set": BAND_SET_VERSION, "name": str(name or ""),
            "bands": [{"name": n, "start_mhz": a, "stop_mhz": z}
                      for n, a, z in normalize_bands(bands)]}
    with open(filename, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)


def load_band_set(filename):
    """(name, bands) from a band-set JSON file, or from a CSV / text file of lines
    'name, start MHz, stop MHz' ('#' starts a comment)."""
    import json
    with open(filename, encoding="utf-8-sig") as fh:
        txt = fh.read()
    if txt.lstrip().startswith("{"):
        data = json.loads(txt)
        if "bands" not in data:
            raise ValueError("not a band-set file (no 'bands' list)")
        return str(data.get("name", "")), normalize_bands(data["bands"])
    rows = []
    for line in txt.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = [p.strip() for p in re.split(r"[,;\t]", line)]
        if len(parts) < 3:
            raise ValueError(f"need: name, start MHz, stop MHz — got '{line}'")
        try:
            float(parts[1])
        except ValueError:
            continue                            # a header line
        rows.append((parts[0], parts[1], parts[2]))
    if not rows:
        raise ValueError("no bands found")
    return os.path.splitext(os.path.basename(filename))[0], normalize_bands(rows)


def draw_ham_bands(ax, label=True, bands=None):
    """Shades every band zone (default: the set in use) inside the axes' frequency range
    (MHz); with label, names them along the bottom (a name too close to the previous one
    is skipped). Call after the x limits are set."""
    xlim = ax.get_xlim()
    lo, hi = sorted(xlim)
    log_x = ax.get_xscale() == "log"
    last = None
    for name, a, b in (band_zones if bands is None else bands):
        if b < lo or a > hi:
            continue
        ax.axvspan(a, b, color=HAM_BAND_COLOR, alpha=0.28, lw=0, zorder=0)
        if not label or not name:
            continue
        a_, b_ = max(a, lo), min(b, hi)
        xm = math.sqrt(a_ * b_) if log_x and a_ > 0 else 0.5 * (a_ + b_)
        px = ax.transData.transform((xm, 0))[0]
        x0, x1 = ax.transData.transform([(lo, 0), (hi, 0)])[:, 0]
        w = len(name) * 4.3 * ax.figure.dpi / 72 + 2      # approximate label width, pixels
        ha = "left" if px - x0 < w / 2 else "right" if x1 - px < w / 2 else "center"
        left = {"left": x0, "right": x1 - w}.get(ha, px - w / 2)
        if last is not None and left < last + 3:          # would overlap the previous name
            continue
        xt = {"left": lo, "right": hi}.get(ha, xm)      # keep a name at an edge on the plot
        ax.text(xt, 0.012, name, transform=ax.get_xaxis_transform(), ha=ha, va="bottom",
                fontsize=7, color=HAM_BAND_TEXT, zorder=1, clip_on=True)
        last = left + w
    ax.set_xlim(xlim)                         # the zones never widen the plot


def save_response_plot(filename, freqs_mhz, s, gd_ns=None, fc_mhz=None, title="",
                       traces=("S21", "S31", "S11"), floor_db=-60.0, limits=(), ham=False):
    """Saves a response plot (dB) of the chosen traces, with any response limit lines
    (ham: amateur band zones)."""
    from matplotlib.figure import Figure
    colors = {"S21": "#1f77b4", "S31": "#d62728", "S11": "#2ca02c", "S23": "#9467bd",
               "S22": "#17becf", "S33": "#ff7f0e"}
    fig = Figure(figsize=(9, 5.2), dpi=120)
    ax = fig.add_subplot(111)
    f = np.asarray(freqs_mhz)
    for name in traces:
        ax.plot(f, limit_trace("response", name, s, gd_ns), color=colors[name], linewidth=1.6,
                label=name)
    for fx in fc_list(fc_mhz):
        ax.axvline(fx, color="#888", linestyle="--", linewidth=1)
    ax.axhline(-3, color="#bbb", linestyle=":", linewidth=1)
    ax.set_ylim(min(floor_db, -5), 2)
    ax.set_xlim(f[0], f[-1])
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel("dB")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    if ham:
        draw_ham_bands(ax)
    ax.legend(loc="lower right", fontsize=9)
    results = draw_limit_lines(ax, limits, f, s, gd_ns, "response") if limits else []
    fig.tight_layout()
    fig.savefig(filename, facecolor="white")
    return results


LIMIT_FILE_VERSION = 1


def save_limit_lines(filename, lines, description=""):
    """
    Writes limit lines to a JSON file (a "limit set") that load_limit_lines(),
    the GUI and batch mode (LIMIT_LINES = "file.json") can read back. Every
    line must be complete (see normalize_limit_line).
    """
    import json
    data = {"diplexer_limit_lines": LIMIT_FILE_VERSION,
            "saved": time.strftime("%Y-%m-%d %H:%M"),
            "description": str(description or ""),
            "lines": [dict(normalize_limit_line(l), points=[list(p) for p in l["points"]])
                      for l in lines]}
    tmp = filename + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    os.replace(tmp, filename)                  # never leaves a half-written file


def load_limit_lines(filename, strict=True, with_info=False):
    """
    Reads a limit set written by save_limit_lines(). A plain JSON list of line
    dicts is accepted too. strict=False skips unusable lines instead of failing.
    Returns the lines, or with with_info=True (lines, info) where info holds
    description, saved and skipped (a list of error messages).
    """
    import json
    with open(filename, encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        raw = data.get("lines")
        if raw is None:
            raise ValueError("not a limit-line file (no 'lines' entry)")
        info = {"description": data.get("description", ""), "saved": data.get("saved", "")}
    elif isinstance(data, list):
        raw, info = data, {"description": "", "saved": ""}
    else:
        raise ValueError("not a limit-line file")
    lines, skipped = [], []
    for k, l in enumerate(raw, 1):
        try:
            if not isinstance(l, dict):
                raise ValueError(f"entry {k} is not a limit line")
            lines.append(normalize_limit_line(l))
        except (ValueError, TypeError) as exc:
            if strict:
                raise
            skipped.append(str(exc))
    info["skipped"] = skipped
    return (lines, info) if with_info else lines


def export_limit_points_csv(filename, line):
    """Writes one line's points as CSV: frequency (MHz), level (dB or ns)."""
    import csv
    unit = "ns" if line.get("plot") == "gd" else "dB"
    with open(filename, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Frequency (MHz)", f"Level ({unit})"])
        for f, y in line["points"]:
            w.writerow([f"{f:g}", f"{y:g}"])


def import_limit_points_csv(filename):
    """
    Reads points from a CSV or text file: two numbers per row (frequency in MHz,
    level), separated by commas, tabs, semicolons or spaces. Header and comment
    rows (anything not starting with two numbers) are skipped.
    """
    pts = []
    with open(filename, encoding="utf-8-sig") as fh:
        for row in fh:
            parts = [p for p in re.split(r"[,\t; ]+", row.strip()) if p]
            if len(parts) < 2:
                continue
            try:
                f, y = float(parts[0]), float(parts[1])
            except ValueError:
                continue
            if math.isfinite(f) and math.isfinite(y) and f >= 0:
                pts.append((f, y))
    if len(pts) < 2:
        raise ValueError("the file needs at least two rows of: frequency (MHz), level")
    return pts


# Small per-user settings file (last limit files, start-up limit set)
SETTINGS_FILE = os.path.join(os.path.expanduser("~"), ".diplexer_designer.json")
MAX_RECENT_LIMIT_FILES = 6


def load_settings():
    import json
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_settings(settings):
    import json
    try:
        with open(SETTINGS_FILE, "w", encoding="utf-8") as fh:
            json.dump(settings, fh, indent=2)
    except OSError:
        pass                                   # settings are a convenience only


# =============================================================================
# Configuration (project) files
# =============================================================================

PROJECT_FORMAT = 1               # format version written in every configuration file
PROJECT_EXT = ".dpx.json"
MAX_RECENT_PROJECTS = 8
MAX_EMBED_BYTES = 20 * 1024 * 1024   # larger Touchstone load files are referenced, not embedded
PROGRAM_DIR = os.path.dirname(os.path.abspath(__file__))   # where diplexer.py is
# fallback when neither the chosen folder nor the program folder can be written
PROJECT_CACHE_DIR = os.path.join(os.path.expanduser("~"), "diplexer_designer_files")


def project_get(data, path, default=None):
    """data['a']['b'] for path 'a.b', or default."""
    cur = data
    for key in path.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def project_set(data, path, value):
    cur = data
    keys = path.split(".")
    for key in keys[:-1]:
        cur = cur.setdefault(key, {})
    cur[keys[-1]] = value


def read_project(filename):
    """The configuration dict from a file written by save_project(); ValueError if the file
    is not one."""
    import json
    with open(filename, encoding="utf-8-sig") as fh:
        try:
            data = json.load(fh)
        except ValueError as exc:
            raise ValueError(f"not a configuration file ({exc})")
    if not isinstance(data, dict) or "diplexer_config" not in data:
        raise ValueError("not a configuration file of this program")
    return data


def write_project(filename, data):
    import json
    tmp = filename + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
    os.replace(tmp, filename)                    # never leaves a half-written file


def embed_text_file(path):
    """{'name', 'path', 'text'} of a text file (a Touchstone load) for a configuration file;
    only the name and path when it is missing or too large."""
    out = {"name": os.path.basename(path), "path": os.path.abspath(path)}
    try:
        if os.path.getsize(path) <= MAX_EMBED_BYTES:
            with open(path, encoding="utf-8", errors="replace") as fh:
                out["text"] = fh.read()
    except OSError:
        pass
    return out


def _folder_writable(folder):
    try:
        os.makedirs(folder, exist_ok=True)
        probe = os.path.join(folder, f".write_test_{os.getpid()}")
        with open(probe, "w") as fh:
            fh.write("")
        os.remove(probe)
        return True
    except OSError:
        return False


def restore_text_file(entry, folder=None):
    """
    A usable path for a file embedded in a configuration: the original when it still holds
    the same text; otherwise the embedded copy, written under its own name to folder
    (default: the folder of diplexer.py). A file of that name holding the same text is
    reused; one holding other text is kept, and the copy gets a numbered name. When the
    folder cannot be written, PROJECT_CACHE_DIR is used. Returns (path, note) or (None, note).
    """
    path, text, name = entry.get("path", ""), entry.get("text"), entry.get("name") or "load.s1p"
    name = os.path.basename(name)
    if text is None:
        if path and os.path.exists(path):
            return path, ""
        return None, f"{name}: not embedded and not found at {path}"
    try:
        if path and os.path.exists(path):
            with open(path, encoding="utf-8", errors="replace") as fh:
                if fh.read() == text:
                    return path, ""
    except OSError:
        pass
    folder = folder or PROGRAM_DIR
    note = ""
    if not _folder_writable(folder):
        note = f" ({folder} could not be written)"
        folder = PROJECT_CACHE_DIR
        if not _folder_writable(folder):
            return None, f"{name}: could not write the embedded copy{note}"
    stem, ext = os.path.splitext(name)
    for k in range(0, 1000):
        copy = os.path.join(folder, name if k == 0 else f"{stem}_{k}{ext}")
        if not os.path.exists(copy):
            break
        try:
            with open(copy, encoding="utf-8", errors="replace") as fh:
                if fh.read() == text:                  # already extracted earlier: reuse
                    return copy, f"{name}: the embedded copy was used ({copy}){note}"
        except OSError:
            continue
    try:
        with open(copy, "w", encoding="utf-8") as fh:
            fh.write(text)
    except OSError as exc:
        return None, f"{name}: could not write the embedded copy ({exc})"
    return copy, f"{name}: the embedded copy was written to {copy}{note}"


# =============================================================================
# Group delay plot
# =============================================================================

GD_TRACES = {               # name: (row, col, color, label)
    "S21": (1, 0, "#1f77b4", "S21 LPF path"),
    "S31": (2, 0, "#d62728", "S31 HPF path"),
    "S23": (1, 2, "#9467bd", "S23 port 2 → 3"),
    "S11": (0, 0, "#2ca02c", "S11 common port"),
    "S22": (1, 1, "#17becf", "S22 LPF port"),
    "S33": (2, 2, "#ff7f0e", "S33 HPF port"),
}
GD_THROUGH = ("S21", "S31", "S23")


def marker_group_delays(lpf_els, hpf_els, r0, marker_freqs_mhz):
    """τ (ns, 3x3) at each marker frequency; same order and skipping as marker_s_params()."""
    fs = [f for f in marker_freqs_mhz if f is not None]
    if not fs:
        return []
    _, tau = sweep_group_delay(lpf_els, hpf_els, np.asarray(fs) * 1e6, r0)
    return list(tau * 1e9)


def group_delay_limits(freqs_mhz, s, gd_ns, traces, f_range=None):
    """
    Automatic y range (ns) for a group delay plot. S21 and S31 are always shown
    in full: in a lossless ladder their delay is smooth everywhere (a
    transmission zero on the jω axis only flips the phase by π). Reflections and
    S23 can have nulls just off the axis, where the delay spikes and its value
    is meaningless, so for those only the points within 30 dB of the trace's
    own peak count. The range always includes 0 and has a small margin.
    """
    f = np.asarray(freqs_mhz)
    lo, hi = 0.0, None
    for name in traces:
        i, j = GD_TRACES[name][:2]
        y = gd_ns[:, i, j]
        mask = np.isfinite(y)
        if f_range is not None:
            mask &= (f >= f_range[0]) & (f <= f_range[1])
        if not np.any(mask):
            continue
        if name not in ("S21", "S31"):
            mag = np.abs(s[:, i, j])
            mask &= mag >= np.max(mag[mask]) * 10 ** (-30 / 20)
        lo = min(lo, float(np.min(y[mask])))
        top = float(np.max(y[mask]))
        hi = top if hi is None else max(hi, top)
    if hi is None:
        return 0.0, 1.0
    hi = max(hi, 0.0)
    span = (hi - lo) or 1.0
    return lo - 0.05 * span * (lo < 0), hi + 0.08 * span


def fc_list(fc_mhz):
    """fc as a list of frequencies for the dashed lines: None, a number, or (f1, f2)."""
    if fc_mhz is None:
        return []
    return [float(x) for x in fc_mhz] if isinstance(fc_mhz, (list, tuple)) else [float(fc_mhz)]


def gd_trace_label(name, names=None):
    """GD_TRACES label with the arm names of the design (LPF / HPF or BPF / BSF)."""
    label = GD_TRACES[name][3]
    if names:
        label = label.replace("LPF", names["s2"]).replace("HPF", names["s3"])
    return label


def draw_group_delay(ax, freqs_mhz, s, gd_ns, traces=("S21", "S31"), fc_mhz=None, title="",
                     markers=(), marker_gd=(), ylim=None, gd_exact=None, limits=(), names=None):
    """
    Plots group delay (ns) of the chosen S-parameters against frequency (MHz).
    markers are (label, color, f, S) tuples as from marker_s_params() and
    marker_gd the matching delays from marker_group_delays(). gd_exact, if
    given, is drawn dashed (the exact-value design when standard parts are
    analyzed). ylim = (lo, hi) in ns; either may be None for automatic.
    limits: limit lines (only those with plot "gd" are drawn); the automatic
    range includes their levels. Returns the limit results [(line, result)].
    """
    ax.clear()
    f = np.asarray(freqs_mhz)
    for name in traces:
        i, j, color, _label = GD_TRACES[name]
        label = gd_trace_label(name, names)
        y = gd_ns[:, i, j]
        if not np.any(np.isfinite(y)):
            label += " (perfect match: no phase)"
        ax.plot(f, y, color=color, linewidth=1.6, label=label)
        if gd_exact is not None:
            ax.plot(f, gd_exact[:, i, j], color=color, linewidth=1.0, linestyle="--", alpha=0.55)
    if gd_exact is not None and traces:
        ax.plot([], [], color="#777", linewidth=1.0, linestyle="--", label="Exact values (dashed)")
    auto = group_delay_limits(f, s, gd_ns, traces)
    levels = [y for l in limits if l.get("show", True) and l["plot"] == "gd"
              for x, y in l["points"] if f[0] <= x <= f[-1]]
    if levels:
        span = auto[1] - auto[0]
        auto = (min(auto[0], min(levels) - 0.05 * span * (min(levels) < 0)),
                max(auto[1], max(levels) + 0.08 * span))
    lo = auto[0] if ylim is None or ylim[0] is None else ylim[0]
    hi = auto[1] if ylim is None or ylim[1] is None else ylim[1]
    if hi <= lo:
        hi = lo + 1.0
    ax.set_ylim(lo, hi)
    ax.set_xlim(f[0], f[-1])
    for fx in fc_list(fc_mhz):
        ax.axvline(fx, color="#888", linestyle="--", linewidth=1)
    ax.axhline(0, color="#bbb", linewidth=0.8)
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel("Group delay (ns)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    for (label, color, fm, _sm), tm in zip(markers, marker_gd):
        if not f[0] <= fm <= f[-1]:
            continue
        ax.axvline(fm, color=color, linestyle=":", linewidth=1.2, zorder=1)
        ax.annotate(label, (fm, 1.0), xycoords=("data", "axes fraction"), xytext=(0, -3),
                    textcoords="offset points", ha="center", va="top", fontsize=8,
                    fontweight="bold", color=color, zorder=7,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=color, lw=0.8))
        for name in traces:
            i, j, tcol, _ = GD_TRACES[name]
            if np.isfinite(tm[i, j]) and lo <= tm[i, j] <= hi:
                ax.plot(fm, tm[i, j], "o", ms=6, mfc=tcol, mec=color, mew=1.6, zorder=6)
    results = draw_limit_lines(ax, limits, f, s, gd_ns, "gd") if limits else []
    ax.set_ylim(lo, hi)
    ax.set_xlim(f[0], f[-1])
    if traces:
        ax.legend(loc="upper right", fontsize=9)
    return results


def _ascii(text):
    """Console-safe text (Windows consoles may not print Ω, µ or dashes)."""
    for a, b in (("Ω", "ohm"), ("µ", "u"), ("—", "-"), ("–", "-"), ("−", "-")):
        text = text.replace(a, b)
    return text


def vi_load_function(spec, r0):
    """
    A port load for the voltage / current analysis from a batch-mode setting:
    "R0" (or None) = the design impedance, "open", "short", a number (ohms), a complex
    number (R + jX ohms) or the path of a Touchstone file. Returns (fn(f_hz) -> Z, text).
    """
    if spec is None or (isinstance(spec, str) and spec.strip().upper() == "R0"):
        return (lambda ff: np.full(len(ff), complex(r0))), f"{r0:g} Ω"
    if isinstance(spec, str):
        key = spec.strip().lower()
        if key == "open":
            return (lambda ff: np.full(len(ff), complex(np.inf, 0))), "open"
        if key == "short":
            return (lambda ff: np.zeros(len(ff), dtype=complex)), "short"
        if os.path.isfile(spec):
            ts = TouchstoneLoad(spec)
            return ts, os.path.basename(spec)
        try:
            spec = complex(spec.replace(" ", "").replace("i", "j"))
        except ValueError:
            raise ValueError(f"Unknown load {spec!r}: use R0, open, short, ohms, "
                             "R+jX or a Touchstone file.")
    z = complex(spec)
    if z.real < 0:
        raise ValueError("A load resistance must not be negative.")
    return (lambda ff: np.full(len(ff), z)), load_text(z)


def draw_vi(fig, data, names, title="", log_x=False, vlines=(), spans=(), inactive=(),
            rows=None, ham=False):
    """Two panels: |V| across and |I| through the named parts, dots at each maximum.
    spans: (lo, hi) MHz of the analysis ranges, shaded when there is more than one.
    inactive: (lo, hi) MHz regions plotted gray and shaded, left out of the maxima.
    rows: vi_summary() rows; when given, the dots are at their maxima.
    ham: amateur band zones on both panels (named on the current panel)."""
    f = data["freq"] / 1e6
    fig.clear()
    ax_v, ax_i = fig.subplots(2, 1, sharex=True)
    cyc = matplotlib_colors(len(names))
    row_of = {r["ref"]: r for r in (rows or [])}
    off = np.zeros(f.shape, dtype=bool)
    for a, b in inactive:
        off |= (f > a * (1 + 1e-9)) & (f < b * (1 - 1e-9))
    for k, name in enumerate(names):
        vv, ii = data["parts"][name]
        c = cyc[k % len(cyc)]
        av, ai = np.abs(vv), np.abs(ii)              # NaN between ranges breaks the line
        if off.any():                                # inactive part: gray, under the rest
            ax_v.plot(f, av, color="#B8B8B8", lw=1.0, zorder=1)
            ax_i.plot(f, ai, color="#B8B8B8", lw=1.0, zorder=1)
            av, ai = np.where(off, np.nan, av), np.where(off, np.nan, ai)
        ax_v.plot(f, av, color=c, lw=1.1, label=name, zorder=2)
        ax_i.plot(f, ai, color=c, lw=1.1, label=name, zorder=2)
        r = row_of.get(name)
        if r is not None:
            ax_v.plot([r["f_v"] / 1e6], [r["v_pk"]], "o", color=c, ms=4, zorder=3)
            ax_i.plot([r["f_i"] / 1e6], [r["i_pk"]], "o", color=c, ms=4, zorder=3)
        else:
            iv = int(np.argmax(np.nan_to_num(av, nan=-1.0)))
            ii_ = int(np.argmax(np.nan_to_num(ai, nan=-1.0)))
            ax_v.plot([f[iv]], [av[iv]], "o", color=c, ms=4)
            ax_i.plot([f[ii_]], [ai[ii_]], "o", color=c, ms=4)
    f_min, f_max = float(np.nanmin(f)), float(np.nanmax(f))
    log_x = log_x and f_min > 0
    for ax in (ax_v, ax_i):
        for a, b in inactive:
            ax.axvspan(a, b, color="#808080", alpha=0.16, lw=0, zorder=0)
    for a, b in inactive:
        xm = math.sqrt(a * b) if log_x else 0.5 * (a + b)
        ax_v.text(xm, 0.5, "inactive", transform=ax_v.get_xaxis_transform(), ha="center",
                  va="center", fontsize=8, style="italic", color="#707070", zorder=1)
    for ax, lab in ((ax_v, "Voltage (V peak)"), (ax_i, "Current (A peak)")):
        ax.set_xscale("log" if log_x else "linear")
        ax.set_ylabel(lab, fontsize=9)
        ax.grid(True, which="both", alpha=0.3)
        ax.set_ylim(bottom=0)
        for fx in vlines:
            if f_min <= fx <= f_max:
                ax.axvline(fx, color="#888", linestyle="--", linewidth=1)
        if len(spans) > 1 and not inactive:
            for lo, hi in spans:
                ax.axvspan(lo, hi, color="#1f77b4", alpha=0.06, lw=0)
        if f_max > f_min:
            ax.set_xlim(f_min, f_max)                # traces across the full width
    ax_i.set_xlabel("Frequency (MHz)", fontsize=9)
    ax_v.set_title(title, fontsize=10, fontweight="bold")
    if ham:
        draw_ham_bands(ax_v, label=False)
        draw_ham_bands(ax_i)
    ncol = 1 + (len(names) - 1) // 14
    ax_v.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7, ncol=ncol,
                borderaxespad=0)
    try:
        fig.tight_layout()
    except Exception:
        pass



# ---------------------------------------------------------------------------
# Markers on the voltage / current plots
#
# A marker is a frequency in MHz, or a level on one part: "C4=100V" puts it where
# the peak voltage across C4 crosses 100 V, "L4=2.5A" where the peak current
# through L4 crosses 2.5 A ("mV" / "mA" allowed, '@' may replace '=', ":2" picks
# the second crossing). Values are calculated exactly at the marker frequency.
# ---------------------------------------------------------------------------

_VI_LEVEL_RE = re.compile(r"^\s*([A-Za-z]+\d+)\s*[=@]\s*([-+]?[0-9.]+(?:[eE][-+]?\d+)?)\s*"
                          r"(m?)([VvAa])\s*(?::\s*(\d+))?\s*$")


def parse_vi_marker(text):
    """None (blank), {'kind': 'freq', 'f': MHz} or {'kind': 'level', 'ref', 'what' ('V' or 'I'),
    'level' (V or A, peak), 'nth'}; ValueError for anything else."""
    t = (text or "").strip()
    if not t:
        return None
    try:
        f = float(t)
    except ValueError:
        m = _VI_LEVEL_RE.match(t)
        if not m:
            raise ValueError(f"'{t}': enter a frequency in MHz or a level such as C4=100V or "
                             "L4=2.5A")
        level = float(m.group(2)) * (1e-3 if m.group(3) else 1.0)
        return {"kind": "level", "ref": m.group(1).upper(), "level": abs(level),
                "what": "V" if m.group(4).upper() == "V" else "I",
                "nth": int(m.group(5) or 1)}
    if f <= 0:
        raise ValueError(f"'{t}': a marker frequency must be positive.")
    return {"kind": "freq", "f": f}


def vi_level_crossings(f_hz, y, level):
    """Frequencies (Hz) where y crosses level between neighboring finite points, by linear
    interpolation (the caller refines them)."""
    out = []
    d = y - level
    for k in range(len(f_hz) - 1):
        a, b = d[k], d[k + 1]
        if not (np.isfinite(a) and np.isfinite(b) and np.isfinite(f_hz[k]) and np.isfinite(f_hz[k + 1])):
            continue
        if a == 0:
            out.append(float(f_hz[k]))
        elif a * b < 0:
            out.append(float(f_hz[k] + (f_hz[k + 1] - f_hz[k]) * a / (a - b)))
    return out


def resolve_vi_markers(specs, data, evaluate):
    """
    Marker items for the voltage / current plot: [{label, color, f (MHz or None), desc,
    note, spec}] for the non-blank entries. data is the shown vi data (for finding level
    crossings); evaluate(freqs_hz) returns element_vi() output at exact frequencies and
    refines each crossing by bisection.
    """
    items = []
    f = data["freq"]
    for k, text in enumerate(specs):
        spec = parse_vi_marker(text)
        if spec is None:
            continue
        label = f"M{k + 1}"
        item = {"label": label, "color": MARKER_COLORS[k % len(MARKER_COLORS)], "spec": spec,
                "f": None, "note": ""}
        if spec["kind"] == "freq":
            item.update(f=spec["f"], desc=f"{spec['f']:g} MHz")
        else:
            ref, j = spec["ref"], 0 if spec["what"] == "V" else 1
            unit = "V" if j == 0 else "A"
            item["desc"] = f"{ref} {spec['what']} = {eng_text(spec['level'], unit, 3)}"
            if ref not in data["parts"]:
                raise ValueError(f"{label}: there is no part {ref}.")
            y = np.abs(data["parts"][ref][j])
            cross = vi_level_crossings(f, y, spec["level"])
            if len(cross) < spec["nth"]:
                item["note"] = "not reached"
            else:
                fc = cross[spec["nth"] - 1]
                # refine on the exact analysis: bisection between the bracketing points
                lo_i = int(np.nanargmin(np.where(f <= fc, fc - f, np.inf)))
                lo, hi = f[lo_i], f[min(lo_i + 1, len(f) - 1)]
                g = lambda x: abs(evaluate(np.array([x]))["parts"][ref][j][0]) - spec["level"]
                if hi > lo and np.isfinite(hi) and g(lo) * g(hi) < 0:
                    glo = g(lo)
                    for _ in range(50):
                        mid = 0.5 * (lo + hi)
                        gm = g(mid)
                        if gm * glo <= 0:
                            hi = mid
                        else:
                            lo, glo = mid, gm
                    fc = 0.5 * (lo + hi)
                item["f"] = fc / 1e6
        items.append(item)
    return items


def draw_vi_markers(fig, items, values, names, f_range, spans=None):
    """Dotted line and label for each marker on both panels of draw_vi()'s figure, with a
    dot on every plotted part at the marker frequency. values: {label: element_vi output
    at that frequency}; f_range: (lo, hi) MHz of the plotted data; spans: the analysis
    ranges (MHz): a marker between them gets its line only, its values are in the table."""
    if len(fig.axes) < 2:
        return
    ax_v, ax_i = fig.axes[0], fig.axes[1]
    colors = dict(zip(names, matplotlib_colors(len(names))))
    for it in items:
        fm = it["f"]
        if fm is None or not (f_range[0] <= fm <= f_range[1]):
            continue
        res = values[it["label"]]
        inside = spans is None or any(a * (1 - 1e-9) <= fm <= b * (1 + 1e-9) for a, b in spans)
        for ax, j in ((ax_v, 0), (ax_i, 1)):
            ax.axvline(fm, color=it["color"], linestyle=":", linewidth=1.2, zorder=1)
            for name in (names if inside else ()):
                ax.plot(fm, abs(res["parts"][name][j][0]), "o", ms=6, mfc=colors[name],
                        mec=it["color"], mew=1.6, zorder=6)
        ax_v.annotate(it["label"], (fm, 1.0), xycoords=("data", "axes fraction"),
                      xytext=(0, -3), textcoords="offset points", ha="center", va="top",
                      fontsize=8, fontweight="bold", color=it["color"], zorder=7,
                      bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=it["color"], lw=0.8))
        spec = it["spec"]
        if spec["kind"] == "level":
            (ax_v if spec["what"] == "V" else ax_i).axhline(
                spec["level"], color=it["color"], linestyle=":", linewidth=1.0, zorder=1)


VI_POINT_COLOR = "#8A5A00"      # clicked frequency points: line and label edge
VI_POINT_FILL = "#FFF2C2"       # their label fill and table rows
VI_MAX_POINTS = 20


def draw_vi_points(fig, points, values, names):
    """Dashed line, label (P1, P2, …) and a diamond on every plotted part for each
    frequency the user clicked on draw_vi()'s figure. points: [(label, MHz, k)] with k the
    index into values, element_vi() output at all the clicked frequencies."""
    if len(fig.axes) < 2 or not points:
        return
    ax_v, ax_i = fig.axes[0], fig.axes[1]
    colors = dict(zip(names, matplotlib_colors(len(names))))
    for lab, fm, k in points:
        for ax, j in ((ax_v, 0), (ax_i, 1)):
            ax.axvline(fm, color=VI_POINT_COLOR, linestyle="--", linewidth=1.1, zorder=1)
            for name in names:
                ax.plot(fm, abs(values["parts"][name][j][k]), "D", ms=5, mfc=colors[name],
                        mec=VI_POINT_COLOR, mew=1.2, zorder=6)
        ax_i.annotate(lab, (fm, 1.0), xycoords=("data", "axes fraction"),
                      xytext=(0, -3), textcoords="offset points", ha="center", va="top",
                      fontsize=8, fontweight="bold", color=VI_POINT_COLOR, zorder=7,
                      bbox=dict(boxstyle="round,pad=0.15", fc=VI_POINT_FILL,
                                ec=VI_POINT_COLOR, lw=0.8))


def vi_marker_cell(res, ref):
    """'136 V / 2.25 A' at one marker for one part"""
    v, i = res["parts"][ref]
    return f"{eng_text(abs(v[0]), 'V', 3)} / {eng_text(abs(i[0]), 'A', 3)}"


def vi_csv_lines(rows, names, range_label=None, header=True):
    """CSV table of vi_summary() rows; names = ARM_NAMES entry (arm labels). With
    range_label, a first column says which frequency range the row is for."""
    pre = "range," if range_label is not None else ""
    cell = f"{range_label}," if range_label is not None else ""
    out = [pre + "part,type,value,v_peak_V,v_rms_V,f_v_MHz,i_peak_A,i_rms_A,f_i_MHz,loss_W,"
           "f_loss_MHz"] if header else []
    for r in rows:
        out.append(f"{cell}{r['ref']},{(names['s2'], names['s3'])[r['arm']]} {r['role']},"
                   f"{format_component('x_' + r['kind'], r['value'])},{r['v_pk']:.6g},"
                   f"{r['v_pk'] / math.sqrt(2):.6g},{r['f_v'] / 1e6:.6g},{r['i_pk']:.6g},"
                   f"{r['i_pk'] / math.sqrt(2):.6g},{r['f_i'] / 1e6:.6g},"
                   f"{r['p_loss']:.6g},{r['f_p'] / 1e6:.6g}")
    return out


def vi_port_lines(data, drive_port, load_texts, names):
    """One line per port: input or load power and the largest voltage (CLI / GUI / CSV)."""
    ff = data["freq"] / 1e6
    lines = []
    for port in (1, 2, 3):
        pp = np.nan_to_num(data["p_port"][:, port - 1])
        vv = np.nan_to_num(np.abs(data["v_port"][:, port - 1]))
        ip, iv = int(np.argmax(pp)), int(np.argmax(vv))
        label = "Port 1 (common)" if port == 1 else \
            f"Port {port} ({names['s2'] if port == 2 else names['s3']})"
        if port == drive_port:
            lines.append(f"{label}, driven: input max {eng_text(pp[ip], 'W')} at "
                         f"{ff[ip]:.5g} MHz; max {eng_text(vv[iv], 'V')} peak at {ff[iv]:.5g} MHz.")
        else:
            ptxt = ("no power (reactive load)" if pp[ip] <= 1e-15 else
                    f"max {eng_text(pp[ip], 'W')} at {ff[ip]:.5g} MHz")
            lines.append(f"{label}, load {load_texts[port]}: {ptxt}; max "
                         f"{eng_text(vv[iv], 'V')} peak at {ff[iv]:.5g} MHz.")
    pl = np.nan_to_num(data["p_loss"])
    if np.any(pl > 0):
        il = int(np.argmax(pl))
        lines.append(f"Total part loss: max {eng_text(pl[il], 'W')} at {ff[il]:.5g} MHz.")
    return lines


def save_group_delay_plot(filename, freqs_mhz, s, gd_ns, traces=("S21", "S31"), fc_mhz=None,
                          title="", markers=(), marker_gd=(), ylim=None, gd_exact=None,
                          limits=(), names=None):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(9, 5.2), dpi=120)
    ax = fig.add_subplot(111)
    draw_group_delay(ax, freqs_mhz, s, gd_ns, traces, fc_mhz, title, markers, marker_gd,
                     ylim, gd_exact, limits, names)
    fig.tight_layout()
    fig.savefig(filename, facecolor="white")


def ns_text(x, decimals=3):
    return "—" if x is None or not np.isfinite(x) else f"{x:.{decimals}f}"


# =============================================================================
# Graphical user interface
# =============================================================================

# Data tab: the six distinct S-parameters of the (reciprocal) diplexer
DATA_PARAMS = (("S11", 0, 0), ("S21", 1, 0), ("S31", 2, 0),
               ("S22", 1, 1), ("S33", 2, 2), ("S23", 1, 2))
DATA_FORMATS = ("dB / angle", "Mag / angle", "Real / imag")

PART_CHOICES = ["Exact", "E24 (5%)", "E48 (2%)", "E96 (1%)"]
# component-table columns -> the Part values choice a click on their header selects
TABLE_PART_COLUMNS = {"value": "Exact", "e24": "E24 (5%)", "e48": "E48 (2%)", "e96": "E96 (1%)"}
TABLE_PART_HEADINGS = {"value": "Exact", "e24": "E24 5%", "e48": "E48 2%", "e96": "E96 1%"}
PART_MODE_OF = {"Exact": "exact", "E24 (5%)": "E24", "E48 (2%)": "E48", "E96 (1%)": "E96"}
# Default Monte Carlo tolerance (%) for each part-value series; exact values use 5 %
SERIES_TOL_PCT = {"exact": 5.0, "E24": 5.0, "E48": 2.0, "E96": 1.0}

# The GUI needs tkinter. It is optional so that batch mode and "import diplexer"
# still work on Python installs without it.
try:
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    _GUI_IMPORT_ERROR = None
    _TkBase = tk.Tk
except ImportError as _exc:
    _GUI_IMPORT_ERROR = _exc
    _TkBase = object


def fmt_value(el_type, value):
    if el_type.endswith('_L'):
        return value * 1e9, "nH"
    return value * 1e12, "pF"


def matplotlib_colors(n):
    """n distinct line colors: the default cycle, or tab20 for more than ten lines."""
    import matplotlib
    cyc = matplotlib.rcParams["axes.prop_cycle"].by_key()["color"]
    if n > len(cyc):
        cyc = [matplotlib.colormaps["tab20"](k) for k in range(20)]
    return cyc


class _BpbpDone(Exception):
    """Internal: the BP / BP synthesis took the place of the ordinary one."""


class StatusBox(ttk.Frame if _GUI_IMPORT_ERROR is None else object):
    """
    The status area under the inputs: a read-only text box that fills the rest of
    the panel and gets a scroll bar only when its message is longer than the space
    (long elliptic notch lists, E-series and Q notes). It takes config(text=...,
    foreground=...) and cget("text") like the ttk.Label it replaces.
    """
    def __init__(self, parent):
        super().__init__(parent)
        bg = ttk.Style(parent).lookup("TFrame", "background") or parent.cget("background")
        self._text = ""
        self.box = tk.Text(self, height=4, width=30, wrap=tk.WORD, relief=tk.FLAT,
                           borderwidth=0, highlightthickness=0, background=bg,
                           foreground="#444", font="TkDefaultFont", cursor="arrow",
                           takefocus=0, padx=0, pady=0)
        self.bar = ttk.Scrollbar(self, orient=tk.VERTICAL, command=self.box.yview)
        self.box.configure(yscrollcommand=self._on_scroll, state=tk.DISABLED)
        self.box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self._bar_shown = False

    def _on_scroll(self, first, last):
        self.bar.set(first, last)
        need = float(first) > 0.0 or float(last) < 1.0
        if need != self._bar_shown:
            self._bar_shown = need
            if need:
                self.bar.pack(side=tk.RIGHT, fill=tk.Y, before=self.box)
            else:
                self.bar.pack_forget()

    def config(self, cnf=None, **kw):
        if "text" in kw:
            self._text = str(kw.pop("text"))
            self.box.configure(state=tk.NORMAL)
            self.box.delete("1.0", tk.END)
            self.box.insert("1.0", self._text)
            self.box.configure(state=tk.DISABLED)
            self.box.yview_moveto(0.0)
        if "foreground" in kw:
            self.box.configure(foreground=kw.pop("foreground"))
        if kw or cnf:
            super().configure(cnf, **kw)

    configure = config

    def cget(self, key):
        if key == "text":
            return self._text
        if key == "foreground":
            return self.box.cget("foreground")
        return super().cget(key)


class DiplexerApp(_TkBase):
    def __init__(self):
        super().__init__()
        self.title(f"{PROGRAM_NAME} {__version__} ({REVISION_DATE})")
        self.geometry("1240x850")
        self.minsize(950, 600)

        self.lpf_els = []
        self.hpf_els = []
        self.lpf_exact = []
        self.hpf_exact = []
        self._marker_items = []
        self.params = None
        self._init_mc_state()
        self._init_vi_state()
        self.limit_lines = []            # raw limit-line dicts (see normalize_limit_line)
        self.lim_win = None
        self.settings = load_settings()
        try:                                      # the band-zone set saved last time
            bz = self.settings.get("band_zones")
            if bz:
                set_band_zones(bz.get("bands", []), bz.get("name", ""))
        except (ValueError, TypeError, AttributeError):
            pass
        self.band_win = None
        self.limit_file = None           # the limit set's file, once saved or loaded
        self.limit_desc = ""             # its description
        self.limit_dirty = False         # changed since saved / loaded
        self.var_show_limits = tk.BooleanVar(value=True)   # master switch for the plots

        self.project_file = None         # the configuration file in use
        self._project_saved = None       # its content when saved / opened (unsaved check)
        self._build_menu()
        self._build_inputs()
        self._build_outputs()
        self._toggle_ripple()
        self.calculate()
        self._startup_limits()
        self._project_defaults = self.get_config()     # File > New configuration
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ---------------------------------------------------------------- layout
    def _build_inputs(self):
        panel = ttk.Frame(self, padding=10)
        panel.pack(side=tk.LEFT, fill=tk.Y)

        design = ttk.LabelFrame(panel, text="Design", padding=8)
        design.pack(fill=tk.X)
        self.design_frame = design

        self.var_response = tk.StringVar(value="Butterworth")
        self.var_ripple = tk.StringVar(value="0.1")
        self.var_stop = tk.StringVar(value="40")
        self.var_cross = tk.StringVar(value="3 dB point")
        self.var_fc = tk.StringVar(value="145.0")
        self.var_r0 = tk.StringVar(value="50.0")
        self.var_order = tk.StringVar(value="3")
        self.var_f1 = tk.StringVar(value="90")
        self.var_f2 = tk.StringVar(value="110")

        # Design type: one tab per kind; only the frequency inputs differ, everything
        # below (response, order, Q, sweep, plots, exports, Monte Carlo) is shared
        self.kind_tabs = ttk.Notebook(panel)
        self.kind_tabs.pack(fill=tk.X, before=design, pady=(0, 6))
        self._kind_bodies = []
        for title in ("LP / HP", "BP / BS", "BP / BP"):
            page = ttk.Frame(self.kind_tabs)
            body = ttk.Frame(page, padding=(8, 6))
            body.pack(fill=tk.X)
            self.kind_tabs.add(page, text=title)
            self._kind_bodies.append(body)
        tab_d, tab_b, tab_p = self._kind_bodies
        self.var_split = tk.BooleanVar(value=False)
        self.var_flp = tk.StringVar(value="")
        self.var_fhp = tk.StringVar(value="")
        ttk.Label(tab_d, text="Crossover (MHz)").grid(row=0, column=0, sticky="w", pady=3)
        self.ent_fc = ttk.Entry(tab_d, textvariable=self.var_fc, width=14)
        self.ent_fc.grid(row=0, column=1, sticky="ew", pady=3, padx=(8, 0))
        ttk.Checkbutton(tab_d, text="LP / HP (MHz)", variable=self.var_split,
                        command=self._split_toggled).grid(row=1, column=0, sticky="w", pady=3)
        fs = ttk.Frame(tab_d)
        fs.grid(row=1, column=1, sticky="ew", pady=3, padx=(8, 0))
        self.ent_split = []
        for var in (self.var_flp, self.var_fhp):
            e = ttk.Entry(fs, textvariable=var, width=6)
            e.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0 if var is self.var_flp else 4, 0))
            self.ent_split.append(e)
        self.split_info = ttk.Label(tab_d, text="Port 2 low-pass, port 3 high-pass",
                                    foreground="#666")
        self.split_info.grid(row=2, column=0, columnspan=2, sticky="w")
        self._split_states()
        ttk.Label(tab_b, text="Band f1 / f2 (MHz)").grid(row=0, column=0, sticky="w", pady=3)
        fb = ttk.Frame(tab_b)
        fb.grid(row=0, column=1, sticky="ew", pady=3, padx=(8, 0))
        for var in (self.var_f1, self.var_f2):
            ttk.Entry(fb, textvariable=var, width=6).pack(side=tk.LEFT, fill=tk.X, expand=True,
                                                          padx=(0 if var is self.var_f1 else 4, 0))
        self.band_info = ttk.Label(tab_b, text="", foreground="#666")
        self.band_info.grid(row=1, column=0, columnspan=2, sticky="w")
        ttk.Label(tab_b, text="Port 2 band-pass, port 3 band-stop", foreground="#666").grid(
            row=2, column=0, columnspan=2, sticky="w")

        # BP / BP: two band-pass arms, each with its own band, response, order and ripple
        self.var_bp_f = [tk.StringVar(value=v) for v in ("88", "108", "118", "137")]
        self.var_bp_resp = [tk.StringVar(value="Chebyshev") for _ in range(2)]
        self.var_bp_order = [tk.StringVar(value="5") for _ in range(2)]
        self.var_bp_ripple = [tk.StringVar(value="0.1") for _ in range(2)]
        self.var_bp_comp = tk.BooleanVar(value=True)
        ttk.Label(tab_p, text="Port 2", font=("TkDefaultFont", 9, "bold")).grid(
            row=0, column=1, sticky="w", padx=(6, 0))
        ttk.Label(tab_p, text="Port 3", font=("TkDefaultFont", 9, "bold")).grid(
            row=0, column=2, sticky="w", padx=(6, 0))
        ttk.Label(tab_p, text="Band (MHz)").grid(row=1, column=0, sticky="w", pady=2)
        self.cb_bp_resp, self.ent_bp_ripple = [], []
        for k in range(2):
            fb2 = ttk.Frame(tab_p)
            fb2.grid(row=1, column=1 + k, sticky="ew", padx=(6, 0), pady=2)
            for j in range(2):
                ttk.Entry(fb2, textvariable=self.var_bp_f[2 * k + j], width=4).pack(
                    side=tk.LEFT, fill=tk.X, expand=True, padx=(0 if j == 0 else 2, 0))
            cbr = ttk.Combobox(tab_p, textvariable=self.var_bp_resp[k], state="readonly", width=9,
                               values=["Butterworth", "Chebyshev", "Bessel", "Gaussian"])
            cbr.grid(row=2, column=1 + k, sticky="ew", padx=(6, 0), pady=2)
            cbr.bind("<<ComboboxSelected>>", lambda e: (self._toggle_ripple(), self.calculate()))
            self.cb_bp_resp.append(cbr)
            ttk.Spinbox(tab_p, from_=1, to=12, textvariable=self.var_bp_order[k], width=4,
                        command=self.calculate).grid(row=3, column=1 + k, sticky="w",
                                                     padx=(6, 0), pady=2)
            er = ttk.Entry(tab_p, textvariable=self.var_bp_ripple[k], width=6)
            er.grid(row=4, column=1 + k, sticky="w", padx=(6, 0), pady=2)
            self.ent_bp_ripple.append(er)
        ttk.Label(tab_p, text="Response").grid(row=2, column=0, sticky="w", pady=2)
        ttk.Label(tab_p, text="Order").grid(row=3, column=0, sticky="w", pady=2)
        ttk.Label(tab_p, text="Ripple (dB)").grid(row=4, column=0, sticky="w", pady=2)
        ttk.Checkbutton(tab_p, text="Junction compensation", variable=self.var_bp_comp,
                        command=self.calculate).grid(row=5, column=0, columnspan=3, sticky="w",
                                                     pady=(2, 0))
        self.bpbp_info = ttk.Label(tab_p, text="", foreground="#666")
        self.bpbp_info.grid(row=6, column=0, columnspan=3, sticky="w")
        self._bpbp_cache = {}
        self._kind_now = "diplexer"
        self._sweep_store = {"diplexer": ("10", "400", "401"), "duplexer": ("40", "200", "801"),
                             "bpbp": ("60", "180", "1201")}
        self._cross_store = {"diplexer": "3 dB point", "duplexer": "3 dB point",
                             "bpbp": "Ripple edge"}
        self._show_kind_body()
        self.kind_tabs.bind("<<NotebookTabChanged>>", lambda e: self._kind_changed())

        row = 0
        ttk.Label(design, text="Response").grid(row=row, column=0, sticky="w", pady=3)
        cb = ttk.Combobox(design, textvariable=self.var_response, state="readonly",
                          values=["Butterworth", "Chebyshev", "Bessel", "Gaussian", "Elliptic"], width=12)
        self.cb_response = cb
        cb.grid(row=row, column=1, sticky="ew", pady=3)
        cb.bind("<<ComboboxSelected>>", lambda e: (self._toggle_ripple(), self.calculate()))

        row += 1
        ttk.Label(design, text="Ripple / stop (dB)").grid(row=row, column=0, sticky="w", pady=3)
        rs_row = ttk.Frame(design)
        rs_row.grid(row=row, column=1, sticky="ew", pady=3)
        self.ent_ripple = ttk.Entry(rs_row, textvariable=self.var_ripple, width=6)
        self.ent_ripple.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.ent_stop = ttk.Entry(rs_row, textvariable=self.var_stop, width=6)
        self.ent_stop.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 0))

        row += 1
        self.lbl_cross = ttk.Label(design, text="Crossover at")
        self.lbl_cross.grid(row=row, column=0, sticky="w", pady=3)
        self.cb_cross = ttk.Combobox(design, textvariable=self.var_cross, state="readonly",
                                     values=["3 dB point", "Ripple edge"], width=12)
        self.cb_cross.grid(row=row, column=1, sticky="ew", pady=3)
        self.cb_cross.bind("<<ComboboxSelected>>", lambda e: self.calculate())


        row += 1
        ttk.Label(design, text="Impedance (Ω)").grid(row=row, column=0, sticky="w", pady=3)
        ttk.Entry(design, textvariable=self.var_r0, width=14).grid(row=row, column=1, sticky="ew", pady=3)

        row += 1
        self._order_row = row
        ttk.Label(design, text="Order").grid(row=row, column=0, sticky="w", pady=3)
        ttk.Spinbox(design, from_=1, to=12, textvariable=self.var_order, width=12,
                    command=self.calculate).grid(row=row, column=1, sticky="ew", pady=3)

        # Component Q: used in the analysis only, never in the synthesis
        row += 1
        self.var_q_l = tk.StringVar(value="")
        self.var_q_c = tk.StringVar(value="")
        self.q_overrides = {}            # designator -> Q (math.inf = ideal)
        self.value_overrides = {}        # designator -> part value entered by the user (H / F)
        ttk.Label(design, text="Q   L / C").grid(row=row, column=0, sticky="w", pady=3)
        q_row = ttk.Frame(design)
        q_row.grid(row=row, column=1, sticky="ew", pady=3)
        for var in (self.var_q_l, self.var_q_c):
            ent = ttk.Entry(q_row, textvariable=var, width=6)
            ent.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0 if var is self.var_q_l else 4, 0))
            ent.bind("<FocusOut>", lambda e: self._q_changed())

        sweep = ttk.LabelFrame(panel, text="Frequency sweep", padding=8)
        sweep.pack(fill=tk.X, pady=(10, 0))
        self.var_fstart = tk.StringVar(value="10")
        self.var_fstop = tk.StringVar(value="400")
        self.var_npts = tk.StringVar(value="401")
        for r, (label, var) in enumerate((("Start (MHz)", self.var_fstart),
                                          ("Stop (MHz)", self.var_fstop),
                                          ("Points", self.var_npts))):
            ttk.Label(sweep, text=label).grid(row=r, column=0, sticky="w", pady=3)
            ttk.Entry(sweep, textvariable=var, width=14).grid(row=r, column=1, sticky="ew", pady=3)

        show = ttk.LabelFrame(panel, text="Plot", padding=8)
        show.pack(fill=tk.X, pady=(10, 0))
        self.var_s21 = tk.BooleanVar(value=True)
        self.var_s31 = tk.BooleanVar(value=True)
        self.var_s11 = tk.BooleanVar(value=True)
        self.var_s23 = tk.BooleanVar(value=False)
        boxes = ttk.Frame(show)
        boxes.pack(fill=tk.X)
        self.plot_checks = []
        for k, (text, var) in enumerate((("S21 LPF", self.var_s21), ("S31 HPF", self.var_s31),
                                         ("S11 match", self.var_s11),
                                         ("S23 isol.", self.var_s23))):
            cbx = ttk.Checkbutton(boxes, text=text, variable=var, command=self._plot)
            cbx.grid(row=k // 2, column=k % 2, sticky="w", padx=(0, 8))
            self.plot_checks.append(cbx)
        self.var_ham = tk.BooleanVar(value=False)
        bzr = ttk.Frame(show)
        bzr.pack(fill=tk.X)
        ttk.Checkbutton(bzr, text="Band zones", variable=self.var_ham,
                        command=self._plot).pack(side=tk.LEFT)
        ttk.Button(bzr, text="Edit bands…", width=11,
                   command=self.open_band_editor).pack(side=tk.RIGHT)
        self.var_show_exact = tk.BooleanVar(value=True)
        ttk.Checkbutton(show, text="Overlay exact response (E-series)",
                        variable=self.var_show_exact,
                        command=lambda: (self._plot(), self._plot_gd())).pack(anchor="w")
        self.var_floor = tk.StringVar(value="-60")
        f = ttk.Frame(show)
        f.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(f, text="Plot floor (dB)").pack(side=tk.LEFT)
        ttk.Entry(f, textvariable=self.var_floor, width=7).pack(side=tk.RIGHT)

        btns = ttk.Frame(panel)
        btns.pack(fill=tk.X, pady=(14, 0))
        calc_row = ttk.Frame(btns)
        calc_row.pack(fill=tk.X, pady=2)
        calc_row.columnconfigure(0, weight=1)
        calc_row.columnconfigure(1, weight=1)
        ttk.Button(calc_row, text="Calculate", command=self.calculate).grid(
            row=0, column=0, sticky="ew", padx=(0, 2))
        ttk.Button(calc_row, text="Monte Carlo…", command=self.open_mc_window).grid(
            row=0, column=1, sticky="ew", padx=(2, 0))
        ttk.Button(btns, text="Voltages & currents…", command=self.open_vi_window).pack(
            fill=tk.X, pady=2)
        ts_row = ttk.Frame(btns)
        ts_row.pack(fill=tk.X, pady=2)
        self.var_ts_format = tk.StringVar(value="MA")
        ttk.Combobox(ts_row, textvariable=self.var_ts_format, state="readonly",
                     values=list(TOUCHSTONE_FORMATS), width=4).pack(side=tk.RIGHT, padx=(4, 0))
        ttk.Button(ts_row, text="Save Touchstone (.s3p)…",
                   command=self.save_touchstone).pack(side=tk.LEFT, fill=tk.X, expand=True)
        sp_row = ttk.Frame(btns)
        sp_row.pack(fill=tk.X, pady=2)
        self.var_spice_fmt = tk.StringVar(value="cir")
        ttk.Combobox(sp_row, textvariable=self.var_spice_fmt, state="readonly",
                     values=list(SPICE_FORMATS), width=4).pack(side=tk.RIGHT, padx=(4, 0))
        ttk.Button(sp_row, text="Save SPICE file…",
                   command=self.save_spice).pack(side=tk.LEFT, fill=tk.X, expand=True)
        cp_row = ttk.Frame(btns)
        cp_row.pack(fill=tk.X, pady=2)
        cp_row.columnconfigure(0, weight=1)
        cp_row.columnconfigure(1, weight=1)
        ttk.Button(cp_row, text="Save schematic…", command=self.save_schematic).grid(
            row=0, column=0, sticky="ew", padx=(0, 2))
        ttk.Button(cp_row, text="Copy parts list", command=self.copy_components).grid(
            row=0, column=1, sticky="ew", padx=(2, 0))
        self.var_parts = tk.StringVar(value=PART_CHOICES[0])
        parts_row = ttk.Frame(btns)
        parts_row.pack(fill=tk.X, pady=(6, 0))
        ttk.Label(parts_row, text="Part values").pack(side=tk.LEFT)
        cb_parts = ttk.Combobox(parts_row, textvariable=self.var_parts, state="readonly",
                                values=PART_CHOICES, width=10)
        cb_parts.pack(side=tk.RIGHT)
        cb_parts.bind("<<ComboboxSelected>>", lambda e: self.calculate())

        self.status = StatusBox(panel)
        self.status.pack(fill=tk.BOTH, expand=True, pady=(12, 0))

        self.bind("<Return>", lambda e: self.calculate())

    def _build_outputs(self):
        right = ttk.Frame(self, padding=(0, 10, 10, 10))
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.tabs = ttk.Notebook(right)
        self.tabs.pack(fill=tk.BOTH, expand=True)

        # Response plot tab
        plot_frame = ttk.Frame(self.tabs)
        self.tabs.add(plot_frame, text="  Response  ")
        self.marker_vars = [tk.StringVar() for _ in range(MAX_MARKERS)]
        self._make_marker_strip(plot_frame)
        self._make_level_helper(plot_frame)
        self.resp_marker_tree = self._make_marker_table(
            plot_frame, ("Marker", "Set by", "Freq (MHz)", "S21 dB", "S31 dB", "S11 dB", "S23 dB"))
        self.fig = Figure(figsize=(7, 4.2), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.resp_toolbar = NavigationToolbar2Tk(self.canvas, plot_frame)
        self.resp_toolbar.update()
        self.resp_marker_tree._anchor = self.canvas.get_tk_widget()
        self._mdrag = None                   # marker being dragged: its slot index
        self._mdrag_job = None
        self.canvas.mpl_connect("button_press_event", self._marker_press)
        self.canvas.mpl_connect("motion_notify_event", self._marker_motion)
        self.canvas.mpl_connect("button_release_event", self._marker_release)

        # Group delay tab
        gd_frame = ttk.Frame(self.tabs)
        self.tabs.add(gd_frame, text="  Group delay  ")
        gd_bar = ttk.Frame(gd_frame, padding=(4, 4))
        gd_bar.pack(fill=tk.X)
        self.gd_vars = {}
        for name in GD_TRACES:
            var = tk.BooleanVar(value=name in ("S21", "S31"))
            self.gd_vars[name] = var
            ttk.Checkbutton(gd_bar, text=name, variable=var,
                            command=self._plot_gd).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(gd_bar, text="Save plot…", command=self.save_gd_plot).pack(side=tk.RIGHT)
        self._limit_menu_button(gd_bar).pack(side=tk.RIGHT, padx=(0, 6))
        ttk.Button(gd_bar, text="Limit lines…", command=lambda: self.open_limit_window("gd")
                   ).pack(side=tk.RIGHT)
        ttk.Checkbutton(gd_bar, text="Limits", variable=self.var_show_limits,
                        command=self._limits_display_changed).pack(side=tk.RIGHT, padx=(0, 6))
        self.var_gd_max = tk.StringVar(value="")
        self.var_gd_min = tk.StringVar(value="")
        for var, text in ((self.var_gd_max, "max"), (self.var_gd_min, "Y (ns): min")):
            ent = ttk.Entry(gd_bar, textvariable=var, width=7)
            ent.pack(side=tk.RIGHT, padx=(2, 8 if text == "max" else 2))
            ent.bind("<Return>", lambda e: (self._plot_gd(), "break"))
            ent.bind("<FocusOut>", lambda e: self._plot_gd())
            ttk.Label(gd_bar, text=text).pack(side=tk.RIGHT)
        ttk.Label(gd_frame, padding=(6, 0), foreground="#666",
                  text="Through paths S21, S31, S23; reflections S11, S22, S33 at each port. "
                       "Blank Y limits = automatic.").pack(fill=tk.X)
        self._make_marker_strip(gd_frame)
        self.gd_marker_tree = self._make_marker_table(
            gd_frame, ("Marker", "Set by", "Freq (MHz)") + tuple(f"τ {n} (ns)" for n in GD_TRACES))
        self.gd_fig = Figure(figsize=(7, 4.2), dpi=100)
        self.gd_ax = self.gd_fig.add_subplot(111)
        self.gd_canvas = FigureCanvasTkAgg(self.gd_fig, master=gd_frame)
        # toolbar packed ahead of the expanding plot, so a short window shrinks the plot instead
        gd_tools = NavigationToolbar2Tk(self.gd_canvas, gd_frame, pack_toolbar=False)
        gd_tools.update()
        gd_tools.pack(side=tk.BOTTOM, fill=tk.X)
        self.gd_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.gd_marker_tree._anchor = self.gd_canvas.get_tk_widget()

        # Smith chart tab
        smith_frame = ttk.Frame(self.tabs)
        self.tabs.add(smith_frame, text="  Smith chart  ")
        smith_bar = ttk.Frame(smith_frame, padding=(4, 4))
        smith_bar.pack(fill=tk.X)
        self.smith_vars = {}
        self.smith_checks = {}
        for name, text in (("S11", "S11  common port"), ("S22", "S22  LPF output"),
                           ("S33", "S33  HPF output")):
            var = tk.BooleanVar(value=True)
            self.smith_vars[name] = var
            cbx = ttk.Checkbutton(smith_bar, text=text, variable=var, command=self._draw_smith)
            cbx.pack(side=tk.LEFT, padx=(0, 12))
            self.smith_checks[name] = cbx
        ttk.Button(smith_bar, text="Save Smith chart…",
                   command=self.save_smith).pack(side=tk.RIGHT)
        self.smith_readout = ttk.Label(smith_frame, text="Hover over a trace to read "
                                       "frequency, impedance, return loss and VSWR.",
                                       padding=(6, 0), foreground="#444")
        self.smith_readout.pack(fill=tk.X)
        self._make_marker_strip(smith_frame)
        self.smith_marker_tree = self._make_marker_table(
            smith_frame, ("Marker", "Freq (MHz)", "Z at port 1 (Ω)", "VSWR 1",
                          "Z at port 2 (Ω)", "Z at port 3 (Ω)"))
        self.smith_fig = Figure(figsize=(7, 4.2), dpi=100)
        self.smith_ax = self.smith_fig.add_subplot(111)
        self.smith_canvas = FigureCanvasTkAgg(self.smith_fig, master=smith_frame)
        self.smith_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.smith_marker_tree._anchor = self.smith_canvas.get_tk_widget()
        self.smith_cursor = None
        self.smith_lines = {}
        self.smith_canvas.mpl_connect("motion_notify_event", self._smith_hover)

        # Data (table) tab
        data_frame = ttk.Frame(self.tabs)
        self.tabs.add(data_frame, text="  Data  ")
        self.data_tab = data_frame
        bar = ttk.Frame(data_frame, padding=(4, 4))
        bar.pack(fill=tk.X)
        ttk.Label(bar, text="Format:").pack(side=tk.LEFT)
        self.var_data_fmt = tk.StringVar(value=DATA_FORMATS[0])
        cb_fmt = ttk.Combobox(bar, textvariable=self.var_data_fmt, state="readonly",
                              values=DATA_FORMATS, width=11)
        cb_fmt.pack(side=tk.LEFT, padx=(4, 10))
        cb_fmt.bind("<<ComboboxSelected>>", lambda e: self._fill_data())
        self.data_vars = {}
        for name, _, _ in DATA_PARAMS:
            var = tk.BooleanVar(value=name in ("S11", "S21", "S31"))
            self.data_vars[name] = var
            ttk.Checkbutton(bar, text=name, variable=var,
                            command=self._fill_data).pack(side=tk.LEFT, padx=(0, 4))
        self.var_data_gd = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="+ group delay", variable=self.var_data_gd,
                        command=self._fill_data).pack(side=tk.LEFT, padx=(6, 4))
        ttk.Button(bar, text="Save CSV…", command=self.save_data_csv).pack(side=tk.RIGHT)
        ttk.Button(bar, text="Copy", command=self.copy_data).pack(side=tk.RIGHT, padx=(0, 4))
        self.btn_goto_fc = ttk.Button(bar, text="Go to fc", command=self._data_goto_fc)
        self.btn_goto_fc.pack(side=tk.RIGHT, padx=(0, 4))
        self.data_info = ttk.Label(data_frame, text="", padding=(6, 0), foreground="#444")
        self.data_info.pack(fill=tk.X)
        holder = ttk.Frame(data_frame, padding=(4, 2, 4, 4))
        holder.pack(fill=tk.BOTH, expand=True)
        self.data_tree = ttk.Treeview(holder, show="headings", selectmode="extended")
        vs = ttk.Scrollbar(holder, orient=tk.VERTICAL, command=self.data_tree.yview)
        hs = ttk.Scrollbar(holder, orient=tk.HORIZONTAL, command=self.data_tree.xview)
        self.data_tree.configure(yscrollcommand=vs.set, xscrollcommand=hs.set)
        self.data_tree.grid(row=0, column=0, sticky="nsew")
        vs.grid(row=0, column=1, sticky="ns")
        hs.grid(row=1, column=0, sticky="ew")
        holder.rowconfigure(0, weight=1)
        holder.columnconfigure(0, weight=1)
        self.data_tree.tag_configure("fc", background="#fff2b3")
        self.data_tree.tag_configure("odd", background="#f6f7f9")
        self._data_dirty = True
        self._data_fc_item = None
        self.tabs.bind("<<NotebookTabChanged>>", self._on_tab_changed)

        # Schematic tab
        sch_frame = ttk.Frame(self.tabs)
        self.tabs.add(sch_frame, text="  Schematic  ")
        sch_bar = ttk.Frame(sch_frame, padding=(4, 4))
        sch_bar.pack(fill=tk.X)
        ttk.Label(sch_bar, text="Part values:").pack(side=tk.LEFT)
        cb_sch = ttk.Combobox(sch_bar, textvariable=self.var_parts, state="readonly",
                              values=PART_CHOICES, width=10)
        cb_sch.pack(side=tk.LEFT, padx=(4, 0))
        cb_sch.bind("<<ComboboxSelected>>", lambda e: self.calculate())
        ttk.Button(sch_bar, text="Save schematic…",
                   command=self.save_schematic).pack(side=tk.RIGHT)
        self.sch_fig = Figure(figsize=(7, 4.2), dpi=100)
        self.sch_ax = self.sch_fig.add_subplot(111)
        self.sch_canvas = FigureCanvasTkAgg(self.sch_fig, master=sch_frame)
        self.sch_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # Component tables
        tables = ttk.Frame(right)
        # packed "before" the tabs so the tables keep their rows and the plot shrinks instead
        tables.pack(side=tk.BOTTOM, fill=tk.X, pady=(8, 0), before=self.tabs)
        q_strip = ttk.Frame(right)
        q_strip.pack(side=tk.BOTTOM, fill=tk.X, before=tables)
        self.q_info = ttk.Label(q_strip, foreground="#666", text="")
        self.q_info.pack(side=tk.LEFT)
        ttk.Button(q_strip, text="Clear Qs", command=self.clear_part_q).pack(side=tk.RIGHT)
        ttk.Button(q_strip, text="Clear values", command=self.clear_part_values).pack(
            side=tk.RIGHT, padx=(0, 4))
        self.tree_lpf = self._make_table(tables, "Low-pass arm (common → port 2)")
        self.tree_hpf = self._make_table(tables, "High-pass arm (common → port 3)")
        self.var_parts.trace_add("write", lambda *a: self._mark_parts_header())
        self._mark_parts_header()
        for tree in (self.tree_lpf, self.tree_hpf):
            tree.bind("<Double-1>", self._on_part_double_click)

    # ------------------------------------------------------------ markers
    def _make_marker_strip(self, parent):
        """Row of M1..M6 frequency entries. Both tabs share the same variables."""
        strip = ttk.Frame(parent, padding=(4, 2))
        strip.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(strip, text="Markers:").pack(side=tk.LEFT, padx=(0, 4))
        for k, var in enumerate(self.marker_vars):
            tk.Label(strip, text=f"M{k + 1}", fg=MARKER_COLORS[k],
                     font=("TkDefaultFont", 9, "bold")).pack(side=tk.LEFT)
            ent = ttk.Entry(strip, textvariable=var, width=9)
            ent.pack(side=tk.LEFT, padx=(1, 6))
            ent.bind("<FocusOut>", lambda e: self._update_markers())
            ent.bind("<Return>", lambda e: (self._update_markers(), "break"))
        ttk.Button(strip, text="Clear", width=6,
                   command=self._clear_markers).pack(side=tk.RIGHT)
        btn = ttk.Button(strip, text="M1 = fc", width=8, command=self._marker_at_fc)
        btn.pack(side=tk.RIGHT, padx=(0, 4))
        self.__dict__.setdefault("fc_buttons", []).append(btn)

    def _make_level_helper(self, parent):
        """'Add level markers' row: fills free marker slots with S-param=level specs."""
        row = ttk.Frame(parent, padding=(4, 0, 4, 2))
        row.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(row, text="Level markers:").pack(side=tk.LEFT)
        self.var_lvl_trace = tk.StringVar(value="S21")
        ttk.Combobox(row, textvariable=self.var_lvl_trace, state="readonly", width=5,
                     values=["S21", "S31", "S11", "S23", "S22", "S33"]).pack(side=tk.LEFT, padx=4)
        ttk.Label(row, text="at").pack(side=tk.LEFT)
        self.var_lvl_db = tk.StringVar(value="-20")
        ent = ttk.Entry(row, textvariable=self.var_lvl_db, width=7)
        ent.pack(side=tk.LEFT, padx=4)
        ent.bind("<Return>", lambda e: (self._add_level_markers(), "break"))
        ttk.Label(row, text="dB").pack(side=tk.LEFT)
        ttk.Button(row, text="Add", width=5,
                   command=self._add_level_markers).pack(side=tk.LEFT, padx=(6, 10))
        self._limit_menu_button(row).pack(side=tk.RIGHT)
        ttk.Button(row, text="Limit lines…", command=lambda: self.open_limit_window("response")
                   ).pack(side=tk.RIGHT)
        ttk.Checkbutton(row, text="Limits", variable=self.var_show_limits,
                        command=self._limits_display_changed).pack(side=tk.RIGHT, padx=(0, 6))
        ttk.Label(row, foreground="#666",
                  text="Boxes take MHz or a level: S21=-20, S11=-20:2 (2nd crossing)"
                  ).pack(side=tk.LEFT)

    def _add_level_markers(self):
        """Puts a marker on every crossing of the chosen level, in the free slots."""
        if self.params is None:
            return
        name = self.var_lvl_trace.get()
        try:
            level = float(self.var_lvl_db.get())
        except ValueError:
            self.status.config(text="Error: the level must be a number in dB.", foreground="#b00020")
            return
        ij = (int(name[1]) - 1, int(name[2]) - 1)
        hits = level_crossings(self.lpf_els, self.hpf_els, self.params["r0"], ij, level,
                               self.freqs, self.s)
        if not hits:
            self.status.config(text=f"{name} does not cross {level:g} dB within the sweep.",
                               foreground="#b00020")
            return
        free = [k for k, v in enumerate(self.marker_vars) if not v.get().strip()]
        if not free:
            self.status.config(text="All six markers are in use; clear one first.",
                               foreground="#b00020")
            return
        added = []
        for n, k in enumerate(free[:len(hits)], 1):
            self.marker_vars[k].set(f"{name}={level:g}" + (f":{n}" if len(hits) > 1 else ""))
            added.append(f"M{k + 1}")
        times = {1: "once", 2: "twice"}.get(len(hits), f"{len(hits)} times")
        msg = f"Added {', '.join(added)}: {name} crosses {level:g} dB {times}"
        if len(hits) > len(added):
            msg += f"; no free slot for the other {len(hits) - len(added)}"
        self.status.config(text=msg + ".", foreground="#1a7f37")
        self._update_markers()

    def _make_marker_table(self, parent, headings):
        """Readout table at the bottom of a tab; hidden while no markers are set."""
        tree = ttk.Treeview(parent, columns=[f"c{k}" for k in range(len(headings))],
                            show="headings", height=1)
        for k, h in enumerate(headings):
            tree.heading(f"c{k}", text=h)
            width = {"Marker": 60, "Set by": 130, "Freq (MHz)": 140}.get(
                h, 88 if h.startswith("τ") else 110)
            tree.column(f"c{k}", width=width, minwidth=width if k < 3 else 60,
                        anchor="center", stretch=k >= 2)
        for k, c in enumerate(MARKER_COLORS):
            tree.tag_configure(f"m{k}", foreground=c)
        tree._packed = False
        return tree

    def _show_marker_table(self, tree, rows):
        tree.delete(*tree.get_children())
        if not rows:
            if tree._packed:
                tree.pack_forget()
                tree._packed = False
            return
        for vals, k in rows:
            tree.insert("", tk.END, values=vals, tags=(f"m{k}",))
        tree.configure(height=len(rows))
        if not tree._packed:
            # pack ahead of the (expanding) plot canvas so the table always gets its rows
            tree.pack(side=tk.BOTTOM, fill=tk.X, padx=4, pady=(2, 4), before=tree._anchor)
            tree._packed = True

    def _resolve_markers(self):
        """Resolves every marker slot (frequency or level) for the analyzed design."""
        self._marker_items = []
        if self.params is None:
            return []
        try:
            items = resolve_marker_specs([v.get() for v in self.marker_vars], self.lpf_els,
                                         self.hpf_els, self.params["r0"], self.freqs, self.s)
        except ValueError as exc:
            self.status.config(text=f"Error: {exc}", foreground="#b00020")
            return []
        self._marker_items = [it for it in items if it is not None]
        return items

    def _current_markers(self):
        """[(label, color, f_mhz, S)] for the markers that resolve to a frequency."""
        items = self._resolve_markers()
        freqs = [it["f"] if it else None for it in items]
        return marker_s_params(self.lpf_els, self.hpf_els, self.params["r0"], freqs) if items else []

    def _update_markers(self):
        if self.params is None:
            return
        self._plot()
        self._plot_gd()
        self._draw_smith()
        if getattr(self, "mc_win", None) is not None and getattr(self, "mc_data", None) \
                and not getattr(self, "mc_running", False):
            self._mc_redraw()                    # the Monte Carlo plot shows the same markers

    # ---------------------------------------------- dragging markers on the Response plot
    MARKER_GRAB_PX = 7                       # how close (pixels) to a marker line grabs it

    def _marker_at(self, event):
        """Slot index of the marker line under the mouse on the Response plot, or None."""
        if self.params is None or event.inaxes is not self.ax or event.x is None:
            return None
        mode = getattr(self.resp_toolbar, "mode", "")
        if getattr(mode, "value", mode):            # zoom or pan active
            return None
        best, best_d = None, self.MARKER_GRAB_PX + 1
        for it in getattr(self, "_marker_items", []):
            if it.get("f") is None or not self.freqs[0] <= it["f"] <= self.freqs[-1]:
                continue
            d = abs(self.ax.transData.transform((it["f"], 0))[0] - event.x)
            if d < best_d:
                best, best_d = int(it["label"][1:]) - 1, d
        return best

    def _marker_press(self, event):
        if event.button != 1 or getattr(event, "dblclick", False):
            return
        k = self._marker_at(event)
        if k is not None:
            self._mdrag = k
            self.canvas.get_tk_widget().configure(cursor="sb_h_double_arrow")

    @staticmethod
    def _drag_freq(ax, event, lo, hi):
        """The frequency under the mouse on ax (any panel: x is shared), kept inside lo..hi
        and rounded to 1/5000 of the span (so the marker box shows a tidy number).
        Returns (f, decimals)."""
        x = event.x if event.x is not None else 0
        f = ax.transData.inverted().transform((x, 0))[0]
        f = min(max(f, lo), hi)
        step = (hi - lo) / 5000 if hi > lo else 1e-4
        dec = max(0, -math.floor(math.log10(step)))
        return round(f, dec), dec

    @staticmethod
    def _marker_near(ax, event, marks, lo, hi, grab_px):
        """Slot index (M1 = 0) of the marker line in marks [(label, f MHz)] nearest the mouse
        on ax, within grab_px pixels, or None."""
        best, best_d = None, grab_px + 1
        for label, f in marks:
            if f is None or not lo <= f <= hi:
                continue
            d = abs(ax.transData.transform((f, 0))[0] - event.x)
            if d < best_d:
                best, best_d = int(label[1:]) - 1, d
        return best

    def _marker_drag_freq(self, event):
        return self._drag_freq(self.ax, event, float(self.freqs[0]), float(self.freqs[-1]))

    def _marker_motion(self, event):
        if self._mdrag is None:                      # hover: show that a marker can be grabbed
            if self.params is not None:
                near = self._marker_at(event) is not None
                self.canvas.get_tk_widget().configure(cursor="sb_h_double_arrow" if near else "")
            return
        f, dec = self._marker_drag_freq(event)
        self.marker_vars[self._mdrag].set(f"{f:.{dec}f}")
        if self._mdrag_job is None:                  # redraw at most every 40 ms
            self._mdrag_job = self.after(40, self._marker_drag_redraw)

    def _marker_drag_redraw(self):
        self._mdrag_job = None
        if self.params is not None:
            self._plot()                             # line, dots on the traces, readout table

    def _marker_release(self, event):
        if self._mdrag is None:
            return
        f, dec = self._marker_drag_freq(event)
        self.marker_vars[self._mdrag].set(f"{f:.{dec}f}")
        self._mdrag = None
        if self._mdrag_job is not None:
            self.after_cancel(self._mdrag_job)
            self._mdrag_job = None
        self.canvas.get_tk_widget().configure(cursor="")
        self._update_markers()                       # every plot that shows the markers

    def _clear_markers(self):
        for var in self.marker_vars:
            var.set("")
        self._update_markers()

    def _marker_at_fc(self):
        """M1 at the crossover (or f0); with separate cutoffs M1 at LP and M2 at HP."""
        if self.params is not None:
            split = self.params.get("split")
            if split:
                self.marker_vars[0].set(f"{split[0]:g}")
                self.marker_vars[1].set(f"{split[1]:g}")
            else:
                self.marker_vars[0].set(f"{self.params['fc_mhz']:g}")
            self._update_markers()

    def _make_table(self, parent, title):
        frame = ttk.LabelFrame(parent, text=title, padding=4)
        frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))
        cols = ("pos", "type", "value", "e24", "e48", "e96", "g", "q")
        tree = ttk.Treeview(frame, columns=cols, show="headings", height=6)
        for c, text, w in (("pos", "Ref", 28), ("type", "Element", 58), ("value", "Exact", 78),
                           ("e24", "E24 5%", 59), ("e48", "E48 2%", 59), ("e96", "E96 1%", 59),
                           ("g", "g", 50), ("q", "Q", 34)):
            tree.heading(c, text=text)
            tree.column(c, width=w, anchor="center")
        # a click on a value-column header selects those part values (as Part values does)
        for c, choice in TABLE_PART_COLUMNS.items():
            tree.heading(c, command=lambda ch=choice: self._set_parts_from_header(ch))
        scroll = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        return tree

    def _set_parts_from_header(self, choice):
        """Header click in a component table: use those part values everywhere."""
        if self.var_parts.get() != choice:
            self.var_parts.set(choice)
            self.calculate()

    def _mark_parts_header(self):
        """Marks the value column in use (▸ before its header) in both component tables."""
        use = self.var_parts.get()
        for tree in (getattr(self, "tree_lpf", None), getattr(self, "tree_hpf", None)):
            if tree is None:
                continue
            for c, choice in TABLE_PART_COLUMNS.items():
                tree.heading(c, text=("▸" if choice == use else "") + TABLE_PART_HEADINGS[c])

    # ------------------------------------------------------------ component Q
    @staticmethod
    def parse_q(text, what="Q"):
        """'' / 'inf' / '0' / 'ideal' -> None (ideal); otherwise a positive number."""
        txt = str(text).strip().lower()
        if txt in ("", "inf", "∞", "ideal", "0"):
            return None
        try:
            q = float(txt)
        except ValueError:
            q = -1
        if q <= 0:
            raise ValueError(f"{what} must be a positive number (or blank for ideal).")
        return q

    def _global_q(self, kind):
        try:
            return self.parse_q(self.var_q_l.get() if kind == "L" else self.var_q_c.get())
        except ValueError:
            return None

    def _q_text(self, ref):
        """Q column text: the Q used in the analysis, '∞' for ideal, '*' if individual."""
        q = self.q_overrides.get(ref, self._global_q(ref[0]))
        txt = "∞" if q is None or q == math.inf else f"{q:g}"
        return txt + " *" if ref in self.q_overrides else txt

    def _q_changed(self):
        if self.params is not None:
            self.calculate()

    def _update_q_info(self):
        n = len(self.q_overrides)
        nv = len(self.value_overrides)
        self.q_info.config(text="Double-click a part to enter its own value or Q (Q: analysis "
                                "only, blank = ideal)"
                                + (f"; {n} own Q (*)" if n else "")
                                + (f"; {nv} entered value{'s' if nv != 1 else ''} (✎)"
                                   if nv else "") + ".")

    def _on_part_double_click(self, event):
        """Edit one part: its value (blank = the designed value) and its Q (blank = the
        global Q, 'inf' = ideal)."""
        tree = event.widget
        row = tree.identify_row(event.y)
        if not row or self.params is None:
            return
        ref, ptype = tree.item(row, "values")[:2]
        kind = ref[0]
        design = self._design_value(ref)
        dlg = tk.Toplevel(self)
        dlg.title(f"Part {ref}")
        dlg.transient(self)
        dlg.resizable(False, False)
        frm = ttk.Frame(dlg, padding=10)
        frm.pack(fill=tk.BOTH, expand=True)
        unit = "nH" if kind == "L" else "pF"
        ttk.Label(frm, text=f"{ref} ({ptype})", font=("TkDefaultFont", 10, "bold")).grid(
            row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(frm, text="Value").grid(row=1, column=0, sticky="w", pady=(8, 0))
        cur = self.value_overrides.get(ref)
        v_var = tk.StringVar(value="" if cur is None else
                             format_component("x_" + kind, cur).replace(" ", ""))
        v_ent = ttk.Entry(frm, textvariable=v_var, width=16)
        v_ent.grid(row=1, column=1, sticky="w", padx=6, pady=(8, 0))
        ttk.Button(frm, text="Design value", command=lambda: v_var.set("")).grid(
            row=1, column=2, sticky="w", pady=(8, 0))
        ttk.Label(frm, text=f"Blank = the designed value, "
                            f"{format_component('x_' + kind, design, precise=True) if design else '—'}. "
                            f"Examples: 1.25uH, 330pF, 0.33nF; a bare number is {unit}. An entered "
                            f"value is used as entered, even with E-series part values.",
                  foreground="gray", wraplength=330, justify=tk.LEFT).grid(
            row=2, column=0, columnspan=3, sticky="w")
        ttk.Label(frm, text="Q").grid(row=3, column=0, sticky="w", pady=(10, 0))
        qc = self.q_overrides.get(ref)
        q_var = tk.StringVar(value="" if qc is None else ("inf" if qc == math.inf else f"{qc:g}"))
        ttk.Entry(frm, textvariable=q_var, width=16).grid(row=3, column=1, sticky="w", padx=6,
                                                          pady=(10, 0))
        ttk.Label(frm, text=f"Blank = the global {'inductor' if kind == 'L' else 'capacitor'} Q, "
                            "inf = ideal (lossless). Q is used in the analysis only.",
                  foreground="gray", wraplength=330, justify=tk.LEFT).grid(
            row=4, column=0, columnspan=3, sticky="w")
        msg = ttk.Label(frm, text="", foreground="#B00000", wraplength=330)
        msg.grid(row=5, column=0, columnspan=3, sticky="w", pady=(6, 0))

        def ok(event=None):
            txt = v_var.get().strip()
            try:
                val = None if txt == "" else parse_part_value(txt, kind)
            except ValueError as exc:
                msg.config(text=f"⚠ Value: {exc}")
                return
            qt = q_var.get().strip().lower()
            try:
                if qt == "":
                    q = None
                elif qt in ("inf", "∞", "ideal", "0"):
                    q = math.inf
                else:
                    q = float(qt)
                    if not q > 0:
                        raise ValueError
            except ValueError:
                msg.config(text="⚠ Q must be a positive number, 'inf', or blank.")
                return
            if val is None:
                self.value_overrides.pop(ref, None)
            else:
                self.value_overrides[ref] = val
            if q is None:
                self.q_overrides.pop(ref, None)
            else:
                self.q_overrides[ref] = q
            dlg.destroy()
            self.calculate()

        br = ttk.Frame(frm)
        br.grid(row=6, column=0, columnspan=3, sticky="e", pady=(10, 0))
        ttk.Button(br, text="OK", width=8, command=ok).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(br, text="Cancel", width=8, command=dlg.destroy).pack(side=tk.LEFT)
        dlg.bind("<Return>", ok)
        dlg.bind("<Escape>", lambda e: dlg.destroy())
        v_ent.focus_set()
        self.part_dlg = dlg

    def _design_value(self, ref):
        """The designed (not user-entered) value of a part, H or F, or None."""
        lpf, hpf = getattr(self, "lpf_design", None), getattr(self, "hpf_design", None)
        if lpf is None:
            return None
        lpf_refs, hpf_refs = part_refs(lpf, hpf)
        for elements, refs in ((lpf, lpf_refs), (hpf, hpf_refs)):
            for (el, val), ref_list in zip(elements, refs):
                for r, (_k, v) in zip(ref_list, element_parts(el, val)):
                    if r == ref:
                        return float(v)
        return None

    def clear_part_values(self):
        """Removes every entered part value: back to the designed values."""
        self.value_overrides.clear()
        if self.params is not None:
            self.calculate()
        else:
            self._update_q_info()

    def clear_part_q(self):
        """Removes every individual Q setting."""
        self.q_overrides.clear()
        if self.params is not None:
            self.calculate()
        else:
            self._update_q_info()

    def _parts(self):
        """Part values used for the analysis and every output: "exact", "E24", "E48" or "E96"."""
        return PART_MODE_OF[self.var_parts.get()]

    def _parts_suffix(self):
        parts = self._parts()
        out = "" if parts == "exact" else f", {parts} parts"
        if self.params is not None and has_losses(self.lpf_els, self.hpf_els):
            ql, qc = self.params.get("q_l"), self.params.get("q_c")
            out += (f", Q L {'∞' if ql is None else f'{ql:g}'} / C {'∞' if qc is None else f'{qc:g}'}"
                    + (" + individual" if self.q_overrides else ""))
        return out

    def _toggle_ripple(self):
        if getattr(self, "_kind_now", "diplexer") == "bpbp":
            cheb = [v.get() == "Chebyshev" for v in self.var_bp_resp]
            for e, on in zip(self.ent_bp_ripple, cheb):
                e.state(["!disabled"] if on else ["disabled"])
            self.cb_cross.state(["!disabled", "readonly"] if any(cheb) else ["disabled"])
            return
        resp = self.var_response.get()
        rippled = resp in ("Chebyshev", "Elliptic")
        self.ent_ripple.state(["!disabled"] if rippled else ["disabled"])
        self.ent_stop.state(["!disabled"] if resp == "Elliptic" else ["disabled"])
        self.cb_cross.state(["!disabled", "readonly"] if rippled else ["disabled"])

    # ------------------------------------------------------------ design type
    def _kind(self):
        """'diplexer' (LP / HP tab), 'duplexer' (BP / BS tab) or 'bpbp' (BP / BP tab)."""
        try:
            return DESIGN_KINDS[self.kind_tabs.index(self.kind_tabs.select())]
        except (tk.TclError, AttributeError):
            return "diplexer"

    def _names(self):
        return ARM_NAMES[self._kind()]

    def _split_states(self):
        """Crossover entry, or the separate LP / HP cutoff entries."""
        on = self.var_split.get()
        self.ent_fc.configure(state="disabled" if on else "normal")
        for e in self.ent_split:
            e.configure(state="normal" if on else "disabled")

    def _split_toggled(self):
        """Separate cutoffs on / off; the first time both start at the crossover."""
        if self.var_split.get() and not (self.var_flp.get().strip() and self.var_fhp.get().strip()):
            self.var_flp.set(self.var_fc.get())
            self.var_fhp.set(self.var_fc.get())
        self._split_states()
        self.calculate()

    def _update_split_info(self):
        p = self.params or {}
        split = p.get("split")
        if not split:
            self.split_info.config(text="Port 2 low-pass, port 3 high-pass")
            return
        f_lp, f_hp = split
        if f_lp < f_hp:
            self.split_info.config(text=f"Guard band {f_hp - f_lp:.4g} MHz between the cutoffs")
        else:
            self.split_info.config(text=f"Arms overlap by {f_lp - f_hp:.4g} MHz")

    def _fc_arg(self):
        """The diplexer frequency setting for the exports: fc, or (f_lp, f_hp)."""
        p = self.params
        return p["split"] if p.get("split") else p["fc_mhz"]

    def _kind_changed(self):
        """Switching between the LP/HP and BP/BS tabs: each keeps its own sweep."""
        new = self._kind()
        old = self._kind_now
        if new == old:
            return
        self._sweep_store[old] = (self.var_fstart.get(), self.var_fstop.get(),
                                  self.var_npts.get())
        self.var_fstart.set(self._sweep_store[new][0])
        self.var_fstop.set(self._sweep_store[new][1])
        self.var_npts.set(self._sweep_store[new][2])
        self._cross_store[old] = self.var_cross.get()
        self.var_cross.set(self._cross_store[new])
        self._kind_now = new
        self._show_kind_body()
        values = ["Butterworth", "Chebyshev", "Bessel", "Gaussian"]
        if new == "diplexer":
            values.append("Elliptic")
        elif self.var_response.get() == "Elliptic":
            self.var_response.set("Chebyshev")      # no elliptic BP / BS duplexer
        self.cb_response.configure(values=values)
        self._toggle_ripple()
        self._apply_kind_labels()
        self.calculate()

    def _show_kind_body(self):
        """Only the selected design-type tab's inputs are packed, so the tab strip is as tall
        as the tab shown; the response, ripple and order rows of the Design box are hidden for
        a BP / BP duplexer, whose arms have their own."""
        kind = self._kind()
        for k, body in enumerate(self._kind_bodies):
            if DESIGN_KINDS[k] == kind:
                body.pack(fill=tk.X)
            else:
                body.pack_forget()
                body.master.configure(height=1, width=1)   # Tk keeps an emptied size
        design = getattr(self, "design_frame", None)
        if design is None:
            return
        if kind == "bpbp":
            if not getattr(self, "_bpbp_hidden", None):
                self._bpbp_hidden = [w for r in (0, 1, getattr(self, "_order_row", 4))
                                     for w in design.grid_slaves(row=r)]
                for w in self._bpbp_hidden:
                    w.grid_remove()
        else:
            for w in getattr(self, "_bpbp_hidden", None) or []:
                w.grid()
            self._bpbp_hidden = []

    def _apply_kind_labels(self):
        """Arm names on the controls: LPF / HPF, BPF / BSF or BPF1 / BPF2."""
        n = self._names()
        dup = self._kind() != "diplexer"
        for cbx, text in zip(self.plot_checks, (f"S21 {n['s2']}", f"S31 {n['s3']}",
                                                "S11 match", "S23 isol.")):
            cbx.config(text=text)
        self.smith_checks["S22"].config(text=f"S22  {n['s2']} output")
        self.smith_checks["S33"].config(text=f"S33  {n['s3']} output")
        self.tree_lpf.master.config(text=f"{n['p2']} arm (common → port 2)")
        self.tree_hpf.master.config(text=f"{n['p3']} arm (common → port 3)")
        self.lbl_cross.config(text="Band edges at" if dup else "Crossover at")
        self.btn_goto_fc.config(text="Go to f0" if dup else "Go to fc")
        for btn in getattr(self, "fc_buttons", []):
            btn.config(text="M1 = f0" if dup else "M1 = fc")
        views = mc_sens_views(self._mc_mode())
        cur = self.mc_sens_view_var.get()
        if cur not in [v[1] for v in views]:
            idx = 0
            for other in (False, True, "bpbp"):
                labels = [v[1] for v in mc_sens_views(other)]
                if cur in labels:
                    idx = labels.index(cur)
            self.mc_sens_view_var.set(views[idx][1])
        if getattr(self, "mc_win", None) is not None:
            self.mc_view_boxes[0].configure(values=[v[1] for v in views])

    def _mc_mode(self):
        """The Monte Carlo result set: False (LP / HP), True (BP / BS) or "bpbp"."""
        kind = self._kind()
        return "bpbp" if kind == "bpbp" else kind == "duplexer"

    def _update_bpbp_info(self, note=None):
        try:
            f = [float(v.get()) for v in self.var_bp_f]
            lo, hi = sorted([(f[0], f[1]), (f[2], f[3])])
            gap = hi[0] - lo[1]
            txt = (f"f0 {math.sqrt(f[0] * f[1]):.4g} / {math.sqrt(f[2] * f[3]):.4g} MHz, "
                   + (f"gap {gap:.4g} MHz" if gap > 0 else "bands overlap"))
        except ValueError:
            txt = "Enter each band as lower / upper edge"
        self.bpbp_info.config(text=txt)

    def _update_band_info(self):
        try:
            f1, f2 = float(self.var_f1.get()), float(self.var_f2.get())
            if 0 < f1 < f2:
                f0 = math.sqrt(f1 * f2)
                self.band_info.config(text=f"f0 = {f0:.5g} MHz, BW = {f2 - f1:.4g} MHz "
                                           f"({100 * (f2 - f1) / f0:.3g} %)")
                return
        except ValueError:
            pass
        self.band_info.config(text="f0 = √(f1·f2); enter f1 < f2")

    def _file_stem(self, suffix=""):
        """diplexer_chebyshev_5_145MHz or duplexer_chebyshev_5_90-110MHz (+ suffix)."""
        p = self.params
        if p.get("kind") == "bpbp":
            f1, f2, f3, f4 = p["band"]
            (o1, r1, _), (o2, r2, _) = p["specs"]
            return f"bpbp_{r1}{o1}_{f1:g}-{f2:g}_{r2}{o2}_{f3:g}-{f4:g}MHz{suffix}"
        if p.get("band"):
            f1, f2 = p["band"]
            return f"duplexer_{p['response']}_{p['order']}_{f1:g}-{f2:g}MHz{suffix}"
        if p.get("split"):
            f_lp, f_hp = p["split"]
            return f"diplexer_{p['response']}_{p['order']}_LP{f_lp:g}_HP{f_hp:g}MHz{suffix}"
        return f"diplexer_{p['response']}_{p['order']}_{p['fc_mhz']:g}MHz{suffix}"

    def _band_lines(self):
        """Frequencies marked by dashed lines: fc, or f1 and f2."""
        p = self.params
        if p.get("band"):
            return list(p["band"])
        return list(p["split"]) if p.get("split") else [p["fc_mhz"]]

    # ------------------------------------------------------------ calculation
    def _read_params(self):
        try:
            p = dict(
                response=self.var_response.get().lower(),
                ripple=float(self.var_ripple.get()),
                stop=float(self.var_stop.get()),
                cross="ripple_edge" if self.var_cross.get() == "Ripple edge" else "3db",
                fc_mhz=float(self.var_fc.get()),
                r0=float(self.var_r0.get()),
                order=int(self.var_order.get()),
                fstart=float(self.var_fstart.get()),
                fstop=float(self.var_fstop.get()),
                npts=int(self.var_npts.get()),
            )
        except ValueError:
            raise ValueError("All fields must be numbers (order and points must be whole numbers).")
        p["q_l"] = self.parse_q(self.var_q_l.get(), "Inductor Q")
        p["q_c"] = self.parse_q(self.var_q_c.get(), "Capacitor Q")
        p["kind"] = self._kind()
        p["band"] = None
        p["split"] = None
        p["specs"] = None
        if p["kind"] == "bpbp":
            try:
                f = [float(v.get()) for v in self.var_bp_f]
                specs = []
                for k in range(2):
                    resp = self.var_bp_resp[k].get().lower()
                    ripple = float(self.var_bp_ripple[k].get()) if resp == "chebyshev" else 0.0
                    specs.append((int(self.var_bp_order[k].get()), resp, ripple))
            except ValueError:
                raise ValueError("The band edges, orders and ripples of both arms must be numbers.")
            for k in range(2):
                if not 0 < f[2 * k] < f[2 * k + 1]:
                    raise ValueError(f"Port {k + 2} band: enter the lower edge, then the upper edge.")
                order, resp, ripple = specs[k]
                if not 1 <= order <= 12:
                    raise ValueError(f"Port {k + 2} order must be between 1 and 12.")
                if resp == "chebyshev" and not 0 < ripple < 3:
                    raise ValueError(f"Port {k + 2} ripple must be between 0 and 3 dB.")
                if resp == "chebyshev" and order % 2 == 0:
                    raise ValueError(f"Port {k + 2}: a Chebyshev band-pass arm needs an odd order.")
                if resp in ("bessel", "gaussian") and order > 8:
                    raise ValueError(f"Port {k + 2}: Bessel and Gaussian arms go up to order 8.")
            if f[0] < f[3] and f[2] < f[1]:
                raise ValueError("The two bands overlap; leave a gap between them.")
            p["band"] = tuple(f)
            p["specs"] = tuple(specs)
            p["comp"] = self.var_bp_comp.get()
            p["fc_mhz"] = math.sqrt(f[0] * f[1])          # band 1 center (Smith, data row)
            p["response"], p["order"] = "bpbp", max(specs[0][0], specs[1][0])
            p["ripple"] = max(specs[0][2], specs[1][2]) or 0.1
        if p["kind"] == "diplexer" and self.var_split.get():
            try:
                f_lp, f_hp = float(self.var_flp.get()), float(self.var_fhp.get())
            except ValueError:
                raise ValueError("The LP and HP cutoffs must be numbers (MHz).")
            if f_lp <= 0 or f_hp <= 0:
                raise ValueError("The LP and HP cutoffs must be positive.")
            p["fc_mhz"], p["split"] = split_fc((f_lp, f_hp))
        elif p["kind"] == "duplexer":
            try:
                f1, f2 = float(self.var_f1.get()), float(self.var_f2.get())
            except ValueError:
                raise ValueError("The band edges f1 and f2 must be numbers (MHz).")
            if not 0 < f1 < f2:
                raise ValueError("The band edges need 0 < f1 < f2.")
            if p["response"] == "elliptic":
                raise ValueError("Elliptic band-pass / band-stop duplexers are not supported.")
            p["band"] = (f1, f2)
            p["fc_mhz"] = math.sqrt(f1 * f2)       # f0: center of the band (geometric mean)
        if p["fc_mhz"] <= 0 or p["r0"] <= 0:
            raise ValueError("Crossover frequency and impedance must be positive.")
        if not 1 <= p["order"] <= 12:
            raise ValueError("Order must be between 1 and 12.")
        if p["response"] in ("chebyshev", "elliptic") and p["ripple"] <= 0:
            raise ValueError("Ripple must be greater than 0 dB.")
        if p["response"] == "elliptic":
            if p["order"] % 2 == 0:
                raise ValueError("Elliptic diplexers need an odd order (1, 3, 5, 7, 9 or 11).")
            if p["order"] > 11:
                raise ValueError("Elliptic order is limited to 11.")
            if not p["ripple"] + 3 <= p["stop"] <= 120:
                raise ValueError("Elliptic stopband attenuation must be between "
                                 "ripple + 3 dB and 120 dB.")
        if p["fstart"] < 0 or p["fstop"] <= p["fstart"]:
            raise ValueError("Sweep stop must be greater than start (start ≥ 0).")
        if not 2 <= p["npts"] <= 20001:
            raise ValueError("Points must be between 2 and 20001.")
        return p

    def calculate(self):
        try:
            p = self._read_params()
            band = p["band"]
            split = p["split"]
            if p["kind"] == "bpbp":
                key = (band, p["specs"], p["cross"], p["r0"], p["comp"])
                if key not in self._bpbp_cache:
                    info = []
                    els = design_elements("bpbp", p["r0"], 0, crossover=p["cross"],
                                          bands_hz=((band[0] * 1e6, band[1] * 1e6),
                                                    (band[2] * 1e6, band[3] * 1e6)),
                                          specs=p["specs"], compensate=p["comp"], info=info)
                    g2 = tuple(doubly_terminated_g_values(o, r, rp, p["cross"])
                               for o, r, rp in p["specs"])
                    self._bpbp_cache = {key: (els, g2, info[0] if info else "")}
                (self.lpf_exact, self.hpf_exact), self.g_arms, self.bpbp_note = \
                    self._bpbp_cache[key]
                raise _BpbpDone
            self.lpf_exact, self.hpf_exact = design_elements(
                p["kind"], p["r0"], p["order"], p["response"], p["ripple"], p["cross"], p["stop"],
                fc_hz=(split[0] if split else p["fc_mhz"]) * 1e6,
                f1_hz=band[0] * 1e6 if band else None, f2_hz=band[1] * 1e6 if band else None,
                fc_hp_hz=split[1] * 1e6 if split else None)
            self.g_vals = get_prototype_g_values(p["order"], p["response"], p["ripple"],
                                                 p["cross"], p["stop"])
            self.g_arms = (self.g_vals, self.g_vals)
        except _BpbpDone:
            pass
        except Exception as exc:
            self.status.config(text=f"Error: {exc}", foreground="#b00020")
            return

        self.params = p
        parts = self._parts()
        # Part values entered by the user replace the designed ones everywhere (tables,
        # schematic, analysis, exports); they are never rounded to an E-series.
        self.lpf_design, self.hpf_design = self.lpf_exact, self.hpf_exact
        self.lpf_exact, self.hpf_exact = apply_value_overrides(self.lpf_design, self.hpf_design,
                                                               self.value_overrides)
        # Analysis uses the selected part values; the tables always show exact values.
        # Q affects only the analysis: the exact values keep no Q (tables, schematic),
        # the analyzed and exported values carry it.
        self.lpf_exact_q, self.hpf_exact_q = apply_component_q(
            self.lpf_exact, self.hpf_exact, p["q_l"], p["q_c"], self.q_overrides)
        self.lpf_els = standardize_elements(self.lpf_exact_q, parts)
        self.hpf_els = standardize_elements(self.hpf_exact_q, parts)
        self.freqs = np.linspace(p["fstart"], p["fstop"], p["npts"])
        self.freqs = np.where(self.freqs == 0, 1e-4, self.freqs)

        def sweep(lp, hp):
            s, tau = sweep_group_delay(lp, hp, self.freqs * 1e6, p["r0"])
            return s, tau * 1e9                       # group delay in ns

        self.s, self.gd = sweep(self.lpf_els, self.hpf_els)
        self.s_exact, self.gd_exact = ((self.s, self.gd) if parts == "exact"
                                       else sweep(self.lpf_exact_q, self.hpf_exact_q))

        lpf_refs, hpf_refs = part_refs(self.lpf_exact, self.hpf_exact)
        self._fill_table(self.tree_lpf, self.lpf_exact, lpf_refs, self.g_arms[0])
        self._fill_table(self.tree_hpf, self.hpf_exact, hpf_refs, self.g_arms[1])
        self._plot()
        self._plot_gd()
        self._draw_schematic()
        self._draw_smith()
        self._data_dirty = True
        if self._data_tab_visible():
            self._fill_data()

        def worst_txt(s):
            worst = 20 * np.log10(np.max(np.abs(s[:, 0, 0])) + 1e-15)
            return "< −100 dB (ideal)" if worst < -100 else f"{worst:.1f} dB"

        if p["kind"] == "bpbp":
            self.status.config(text=self._bpbp_status(), foreground="#444")
            self._update_bpbp_info()
            self._update_q_info()
            self._lim_show_results()
            self._mc_design_changed()
            self.vi_update()
            return
        if p["band"]:
            f1, f2 = p["band"]
            se = sweep_s_params(self.lpf_els, self.hpf_els, np.array([f1, f2]) * 1e6, p["r0"])
            db = lambda z: 20 * np.log10(max(abs(z), 1e-30))
            msg = (f"At {f1:g} MHz: S21 {db(se[0, 1, 0]):.2f}, S31 {db(se[0, 2, 0]):.2f} dB\n"
                   f"At {f2:g} MHz: S21 {db(se[1, 1, 0]):.2f}, S31 {db(se[1, 2, 0]):.2f} dB\n")
        elif p["split"]:
            f_lp, f_hp = p["split"]
            se = sweep_s_params(self.lpf_els, self.hpf_els, np.array([f_lp, f_hp]) * 1e6, p["r0"])
            db = lambda z: 20 * np.log10(max(abs(z), 1e-30))
            msg = (f"LP {f_lp:g} MHz: S21 {db(se[0, 1, 0]):.2f} dB; "
                   f"HP {f_hp:g} MHz: S31 {db(se[1, 2, 0]):.2f} dB\n")
            cross = arm_crossing(self.freqs, self.s)
            if cross:
                msg += f"S21 = S31 = {cross[1]:.2f} dB at {cross[0]:.5g} MHz\n"
        else:
            s_fc = compute_full_3port_s_matrix(self.lpf_els, self.hpf_els, p["fc_mhz"] * 1e6,
                                               p["r0"])
            msg = (f"At {p['fc_mhz']:g} MHz: S21 {20*np.log10(abs(s_fc[1,0])):.2f}, "
                   f"S31 {20*np.log10(abs(s_fc[2,0])):.2f} dB\n")
        if parts == "exact":
            msg += f"Worst S11 (common port): {worst_txt(self.s)}"
        else:
            msg += (f"Worst S11, {parts} parts: {worst_txt(self.s)}\n"
                    f"Worst S11, exact values: {worst_txt(self.s_exact)}")
        if p["response"] == "elliptic":
            for arm, els in (("LPF", self.lpf_els), ("HPF", self.hpf_els)):
                notches = [trap_notch_hz(v) / 1e6 for t, v in els if t == "shunt_LC"]
                if notches:
                    msg += (f"\n{arm} notches: " + ", ".join(f"{x:.4g}" for x in sorted(notches))
                            + " MHz")
        lossy = has_losses(self.lpf_els, self.hpf_els)
        if p["response"] in ("chebyshev", "elliptic") and p["cross"] == "ripple_edge":
            msg += ("\nRipple edges at f1, f2: poor match." if p["band"] else
                    "\nRipple edge at fc: poor match. Use '3 dB point'.")
        elif p.get("split"):
            msg += "\nSeparate cutoffs: arms not complementary, so the match suffers."
        elif lossy:
            pass                             # the loss line below takes the place of the tip
        elif p["response"] == "chebyshev" and parts == "exact":
            msg += "\nChebyshev: less ripple gives a better match."
        elif p["response"] == "bessel" and parts == "exact":
            msg += "\nBessel: gentle skirts, tolerant of part errors."
        elif p["response"] == "gaussian" and parts == "exact":
            msg += "\nGaussian: gentlest skirts, no overshoot."
        if lossy and p["band"]:
            sp = sweep_s_params(self.lpf_els, self.hpf_els,
                                np.array([1.0, 0.5]) * p["fc_mhz"] * 1e6, p["r0"])
            msg += (f"\nQ loss: S21 {20 * np.log10(abs(sp[0, 1, 0])):.2f} dB at f0, "
                    f"S31 {20 * np.log10(abs(sp[1, 2, 0])):.2f} dB at f0/2")
        elif lossy:
            sp = sweep_s_params(self.lpf_els, self.hpf_els,
                                np.array([0.5, 2.0]) * p["fc_mhz"] * 1e6, p["r0"])
            msg += (f"\nQ loss: S21 {20 * np.log10(abs(sp[0, 1, 0])):.2f} dB at fc/2, "
                    f"S31 {20 * np.log10(abs(sp[1, 2, 0])):.2f} dB at 2fc")
        self.status.config(text=msg, foreground="#444")
        self._update_band_info()
        self._update_split_info()
        self._update_q_info()
        self._lim_show_results()
        self._mc_design_changed()
        self.vi_update()

    def _bpbp_status(self):
        """Status text of a BP / BP duplexer: loss, match and isolation in each band."""
        p = self.params
        f1, f2, f3, f4 = p["band"]
        db = lambda z: 20 * np.log10(np.maximum(np.abs(z), 1e-30))
        lines = []
        for k, (a, b) in enumerate(((f1, f2), (f3, f4))):
            ff = np.linspace(a, b, 201) * 1e6
            sp = sweep_s_params(self.lpf_els, self.hpf_els, ff, p["r0"])
            thru, other = (1, 2) if k == 0 else (2, 1)
            lines.append(f"Port {k + 2} {a:g}–{b:g}: S{thru + 1}1 ≥ {db(sp[:, thru, 0]).min():.2f}, "
                         f"S11 ≤ {db(sp[:, 0, 0]).max():.1f}, "
                         f"S{other + 1}1 ≤ {db(sp[:, other, 0]).max():.1f} dB")
        if self._parts() != "exact":
            worst = max(db(sweep_s_params(self.lpf_exact_q, self.hpf_exact_q,
                                          np.linspace(a, b, 201) * 1e6, p["r0"])[:, 0, 0]).max()
                        for a, b in ((f1, f2), (f3, f4)))
            lines.append(f"Worst S11 in the bands, exact values: {worst:.1f} dB")
        if p["comp"]:
            lines.append(f"Junction compensation: {self.bpbp_note}")
        else:
            lines.append("Junction compensation off.")
        return "\n".join(lines)

    # ------------------------------------------------------------ limit lines
    def _valid_limits(self):
        """The limit lines that are complete enough to draw (at least 2 good points)."""
        out = []
        for line in self.limit_lines:
            try:
                out.append(normalize_limit_line(line))
            except (ValueError, TypeError):
                pass
        return out

    def _plot_limits(self):
        """The limit lines the plots draw and test: none while the Limits box is off."""
        return self._valid_limits() if self.var_show_limits.get() else []

    def _limits_display_changed(self):
        """The Limits box: draw (and test) all limit lines on the plots, or none. Each
        line's own Show setting is kept."""
        if self.params is not None:
            self._plot()
            self._plot_gd()
        self._lim_show_results()
        n = len(self.limit_lines)
        if n:
            self.status.config(text=f"Limit lines {'shown' if self.var_show_limits.get() else 'hidden'}"
                                    " on the plots.", foreground="#444")

    def _lim_set_all_shown(self, show):
        """Show (and test) every limit line, or hide every one."""
        if not self.limit_lines:
            return
        changed = any(bool(l.get("show", True)) != show for l in self.limit_lines)
        for line in self.limit_lines:
            line["show"] = show
        if show and not self.var_show_limits.get():
            self.var_show_limits.set(True)        # showing all should actually show them
        if self.lim_win is not None:
            self._lim_refresh_lines(select=self._lim_sel())
        self._limits_changed(dirty=changed or self.limit_dirty)

    def _lim_tree_click(self, event):
        """A click in the Show column toggles that line."""
        tree = self.lim_tree
        if tree.identify_region(event.x, event.y) != "cell" or tree.identify_column(event.x) != "#7":
            return None
        row = tree.identify_row(event.y)
        if not row:
            return None
        line = self.limit_lines[int(row)]
        line["show"] = not line.get("show", True)
        self._lim_refresh_lines(select=int(row))
        self._limits_changed()
        return "break"

    def _limits_changed(self, dirty=True):
        if dirty:
            self.limit_dirty = True
        self._lim_show_file()
        self._mc_limits_label()
        if self.params is not None:
            self._plot()
            self._plot_gd()
        self._lim_show_results()

    def open_limit_window(self, plot="response"):
        """Limit-line editor: lines with their properties, the points of the selected line,
        and the pass / fail result of every line."""
        if self.lim_win is not None:
            self.lim_win.lift()
            self._lim_plot_default = plot
            return
        self._lim_plot_default = plot
        win = tk.Toplevel(self)
        win.title("Limit lines")
        win.geometry("700x820+80+10")
        win.protocol("WM_DELETE_WINDOW", self.close_limit_window)
        self.lim_win = win
        win.columnconfigure(0, weight=1)

        # ---- the limit set's file
        ff = ttk.Frame(win, padding=(8, 8, 8, 0))
        ff.grid(row=0, column=0, sticky="ew")
        ff.columnconfigure(1, weight=1)
        ttk.Label(ff, text="Limit set:").grid(row=0, column=0, sticky="w")
        self.lim_file_label = ttk.Label(ff, text="", foreground="#1040a0")
        self.lim_file_label.grid(row=0, column=1, sticky="w", padx=4)
        ttk.Label(ff, text="Description:").grid(row=1, column=0, sticky="w", pady=(4, 0))
        self.lim_desc_var = tk.StringVar(value=self.limit_desc)
        de = ttk.Entry(ff, textvariable=self.lim_desc_var)
        de.grid(row=1, column=1, sticky="ew", padx=4, pady=(4, 0))
        de.bind("<KeyRelease>", lambda e: self._lim_desc_changed())
        self.lim_startup_var = tk.BooleanVar(value=self._is_startup_set(self.limit_file))
        ttk.Checkbutton(ff, text="Load this set when the program starts",
                        variable=self.lim_startup_var, command=self._lim_toggle_startup).grid(
            row=2, column=1, sticky="w", padx=4, pady=(4, 0))

        # ---- lines
        lf = ttk.LabelFrame(win, text="Limit lines", padding=6)
        lf.grid(row=1, column=0, sticky="nsew", padx=8, pady=(8, 4))
        lf.columnconfigure(0, weight=1)
        cols = ("no", "name", "plot", "target", "type", "color", "show")
        tree = ttk.Treeview(lf, columns=cols, show="headings", height=5, selectmode="browse")
        for c, t, w in zip(cols, ("No", "Name", "Plot", "Target", "Type", "Color", "Show"),
                           (30, 128, 88, 50, 40, 62, 40)):
            tree.heading(c, text=t)
            tree.column(c, width=w, anchor="center" if c != "name" else "w")
        tree.grid(row=0, column=0, sticky="nsew")
        tree.bind("<<TreeviewSelect>>", lambda e: self._lim_select_line())
        tree.bind("<Button-1>", self._lim_tree_click)
        self.lim_tree = tree
        bf = ttk.Frame(lf)
        bf.grid(row=0, column=1, sticky="n", padx=(6, 0))
        for r, pair in enumerate(((("Add", self._lim_add_line), ("Duplicate", self._lim_dup_line)),
                                  (("Delete", self._lim_del_line), None),
                                  (("Show all", lambda: self._lim_set_all_shown(True)),
                                   ("Hide all", lambda: self._lim_set_all_shown(False))),
                                  (("Open set…", self._lim_load),
                                   ("Add from…", lambda: self._lim_load(False))),
                                  (("Save", self._lim_save), ("Save as…", lambda: self._lim_save(True))))):
            for c, item in enumerate(pair):
                if item:
                    ttk.Button(bf, text=item[0], width=9, command=item[1]).grid(
                        row=r, column=c, sticky="ew", padx=1, pady=(6 if r in (2, 3) else 1, 1))

        # ---- properties of the selected line
        pf = ttk.LabelFrame(win, text="Selected line", padding=6)
        pf.grid(row=2, column=0, sticky="ew", padx=8, pady=4)
        self.lim_name = tk.StringVar()
        self.lim_plot = tk.StringVar()
        self.lim_target = tk.StringVar()
        self.lim_type = tk.StringVar()
        self.lim_color = tk.StringVar()
        self.lim_show = tk.BooleanVar(value=True)
        self.lim_offset = tk.StringVar(value="0")
        ttk.Label(pf, text="Name").grid(row=0, column=0, sticky="w")
        ent = ttk.Entry(pf, textvariable=self.lim_name, width=22)
        ent.grid(row=0, column=1, columnspan=3, sticky="ew", padx=4)
        ent.bind("<KeyRelease>", lambda e: self._lim_props_changed())
        ttk.Checkbutton(pf, text="Show (and test)", variable=self.lim_show,
                        command=self._lim_props_changed).grid(row=0, column=4, columnspan=2,
                                                              sticky="w", padx=(10, 0))
        widgets = (("Plot", self.lim_plot, [t for _, t in LIMIT_PLOTS], 15),
                   ("Target", self.lim_target, list(LIMIT_TARGETS), 6),
                   ("Type", self.lim_type, ["Max", "Min"], 5))
        for k, (lab, var, vals, w) in enumerate(widgets):
            ttk.Label(pf, text=lab).grid(row=1, column=2 * k, sticky="w", pady=(6, 0),
                                         padx=(0 if k == 0 else 10, 0))
            cb = ttk.Combobox(pf, textvariable=var, values=vals, state="readonly", width=w)
            cb.grid(row=1, column=2 * k + 1, sticky="w", padx=4, pady=(6, 0))
            cb.bind("<<ComboboxSelected>>", lambda e: self._lim_props_changed())
        ttk.Label(pf, text="Color").grid(row=2, column=0, sticky="w", pady=(6, 0))
        cb = ttk.Combobox(pf, textvariable=self.lim_color, values=[n for n, _ in LIMIT_COLORS],
                          state="readonly", width=9)
        cb.grid(row=2, column=1, sticky="w", padx=4, pady=(6, 0))
        cb.bind("<<ComboboxSelected>>", lambda e: self._lim_props_changed())
        ttk.Label(pf, text="Offset").grid(row=2, column=2, sticky="w", pady=(6, 0), padx=(10, 0))
        of = ttk.Frame(pf)
        of.grid(row=2, column=3, columnspan=3, sticky="w", pady=(6, 0))
        ttk.Entry(of, textvariable=self.lim_offset, width=7).pack(side=tk.LEFT, padx=4)
        ttk.Button(of, text="Shift levels", command=self._lim_offset_apply).pack(side=tk.LEFT)
        ttk.Label(of, text="(dB or ns, all points)", foreground="#666").pack(
            side=tk.LEFT, padx=6)

        # ---- points
        ptf = ttk.LabelFrame(win, text="Points", padding=6)
        ptf.grid(row=3, column=0, sticky="nsew", padx=8, pady=4)
        ptf.columnconfigure(0, weight=1)
        win.rowconfigure(3, weight=1)
        ptree = ttk.Treeview(ptf, columns=("no", "f", "y"), show="headings", height=6,
                             selectmode="browse")
        for c, t, w in (("no", "No", 40), ("f", "Frequency (MHz)", 140), ("y", "Level", 120)):
            ptree.heading(c, text=t)
            ptree.column(c, width=w, anchor="center")
        ptree.grid(row=0, column=0, rowspan=4, sticky="nsew")
        ptree.bind("<<TreeviewSelect>>", lambda e: self._lim_select_point())
        self.lim_ptree = ptree
        self.lim_pf = tk.StringVar()
        self.lim_py = tk.StringVar()
        ef = ttk.Frame(ptf)
        ef.grid(row=0, column=1, sticky="nw", padx=(8, 0))
        ttk.Label(ef, text="MHz").grid(row=0, column=0, sticky="w")
        e1 = ttk.Entry(ef, textvariable=self.lim_pf, width=10)
        e1.grid(row=0, column=1, padx=4)
        self.lim_py_label = ttk.Label(ef, text="Level")
        self.lim_py_label.grid(row=1, column=0, sticky="w", pady=(4, 0))
        e2 = ttk.Entry(ef, textvariable=self.lim_py, width=10)
        e2.grid(row=1, column=1, padx=4, pady=(4, 0))
        for e in (e1, e2):
            e.bind("<Return>", lambda ev: (self._lim_point_add_or_update(), "break"))
        pb = ttk.Frame(ptf)
        pb.grid(row=1, column=1, sticky="nw", padx=(8, 0), pady=(6, 0))
        for txt, cmd in (("Add point", lambda: self._lim_point_add_or_update(add=True)),
                         ("Update point", lambda: self._lim_point_add_or_update(add=False)),
                         ("Delete point", self._lim_point_del),
                         ("Import CSV…", self._lim_import_csv),
                         ("Export CSV…", self._lim_export_csv)):
            n = len(pb.grid_slaves())
            ttk.Button(pb, text=txt, width=12, command=cmd).grid(row=n // 2, column=n % 2,
                                                                 padx=1, pady=1, sticky="ew")
        ttk.Label(ptf, foreground="#666", justify=tk.LEFT, wraplength=200,
                  text="Two points at one frequency make a vertical step.").grid(row=2, column=1, sticky="nw", padx=(8, 0),
                                                     pady=(6, 0))

        # ---- results
        rf = ttk.LabelFrame(win, text="Results (at the sweep points)", padding=6)
        rf.grid(row=4, column=0, sticky="ew", padx=8, pady=4)
        rf.columnconfigure(0, weight=1)
        self.lim_result = tk.Text(rf, height=5, wrap="word", font=(self._mono_family(), 9),
                                  relief="flat", background=win.cget("background"))
        self.lim_result.grid(row=0, column=0, sticky="ew")
        self.lim_result.tag_configure("pass", foreground="#008a00")
        self.lim_result.tag_configure("fail", foreground="#d00000")
        self.lim_result.tag_configure("note", foreground="#666")
        bot = ttk.Frame(win)
        bot.grid(row=5, column=0, sticky="ew", padx=8, pady=(4, 8))
        ttk.Button(bot, text="Copy results", command=self._lim_copy).pack(side=tk.LEFT)
        ttk.Button(bot, text="Close", command=self.close_limit_window).pack(side=tk.RIGHT)
        self._lim_refresh_lines(select=0 if self.limit_lines else None)
        self._lim_show_results()
        self._lim_show_file()

    def close_limit_window(self):
        if self.lim_win is not None:
            self.lim_win.destroy()
        self.lim_win = None

    def _lim_sel(self):
        if self.lim_win is None:
            return None
        sel = self.lim_tree.selection()
        return int(sel[0]) if sel else None

    def _lim_refresh_lines(self, select=None):
        tree = self.lim_tree
        tree.delete(*tree.get_children())
        names = {v: n for n, v in LIMIT_COLORS}
        for k, line in enumerate(self.limit_lines):
            tree.insert("", tk.END, iid=str(k), values=(
                k + 1, line.get("name", ""), {"response": "Response", "gd": "Group delay"}.get(
                    line["plot"], line["plot"]),
                line["target"], line["type"].title(), names.get(line["color"], line["color"]),
                "yes" if line.get("show", True) else "no"))
        if select is not None and 0 <= select < len(self.limit_lines):
            tree.selection_set(str(select))
            tree.see(str(select))
        self._lim_select_line()

    def _lim_select_line(self):
        k = self._lim_sel()
        line = self.limit_lines[k] if k is not None else None
        self._lim_loading = True
        if line:
            names = {v: n for n, v in LIMIT_COLORS}
            self.lim_name.set(line.get("name", ""))
            self.lim_plot.set(dict(LIMIT_PLOTS)[line["plot"]])
            self.lim_target.set(line["target"])
            self.lim_type.set(line["type"].title())
            self.lim_color.set(names.get(line["color"], "Red"))
            self.lim_show.set(line.get("show", True))
        self._lim_loading = False
        self._lim_refresh_points()

    def _lim_props_changed(self):
        if getattr(self, "_lim_loading", False):
            return
        k = self._lim_sel()
        if k is None:
            return
        line = self.limit_lines[k]
        line["name"] = self.lim_name.get()
        line["plot"] = {t: p for p, t in LIMIT_PLOTS}.get(self.lim_plot.get(), line["plot"])
        line["target"] = self.lim_target.get() or line["target"]
        line["type"] = (self.lim_type.get() or line["type"]).lower()
        line["color"] = dict(LIMIT_COLORS).get(self.lim_color.get(), line["color"])
        line["show"] = bool(self.lim_show.get())
        self._lim_refresh_lines(select=k)
        self._limits_changed()

    def _lim_new_line(self):
        """A starting line for the plot the editor was opened from."""
        p = self.params or {"fc_mhz": 145.0, "fstop": 400.0, "fstart": 10.0}
        fc, f1 = p["fc_mhz"], p["fstop"]
        n = len(self.limit_lines) + 1
        band = p.get("band")
        if band:                    # duplexer: pass-band delay ceiling / upper-skirt rejection
            bw = band[1] - band[0]
            if getattr(self, "_lim_plot_default", "response") == "gd":
                return {"name": f"Limit {n}", "plot": "gd", "target": "S21", "type": "max",
                        "color": "#d00000", "show": True,
                        "points": [(band[0], 50.0), (band[1], 50.0)]}
            return {"name": f"Limit {n}", "plot": "response", "target": "S21", "type": "max",
                    "color": "#d00000", "show": True,
                    "points": [(round(band[1] + bw, 3), -20.0), (f1, -40.0)]}
        if getattr(self, "_lim_plot_default", "response") == "gd":
            return {"name": f"Limit {n}", "plot": "gd", "target": "S21", "type": "max",
                    "color": "#d00000", "show": True,
                    "points": [(p["fstart"], 10.0), (0.7 * fc, 10.0)]}
        return {"name": f"Limit {n}", "plot": "response", "target": "S21", "type": "max",
                "color": "#d00000", "show": True,
                "points": [(round(1.5 * fc, 3), -20.0), (f1, -40.0)]}

    def _lim_add_line(self):
        self.limit_lines.append(self._lim_new_line())
        self._lim_refresh_lines(select=len(self.limit_lines) - 1)
        self._limits_changed()

    def _lim_dup_line(self):
        k = self._lim_sel()
        if k is None:
            return
        import copy
        line = copy.deepcopy(self.limit_lines[k])
        line["name"] = line.get("name", "Limit") + " copy"
        self.limit_lines.append(line)
        self._lim_refresh_lines(select=len(self.limit_lines) - 1)
        self._limits_changed()

    def _lim_del_line(self):
        k = self._lim_sel()
        if k is None:
            return
        del self.limit_lines[k]
        self._lim_refresh_lines(select=min(k, len(self.limit_lines) - 1)
                                if self.limit_lines else None)
        self._limits_changed()

    def _lim_refresh_points(self):
        if self.lim_win is None:
            return
        tree = self.lim_ptree
        tree.delete(*tree.get_children())
        k = self._lim_sel()
        if k is None:
            return
        line = self.limit_lines[k]
        unit = "ns" if line["plot"] == "gd" else "dB"
        tree.heading("y", text=f"Level ({unit})")
        self.lim_py_label.config(text=f"Level ({unit})")
        for i, (f, y) in enumerate(line["points"]):
            tree.insert("", tk.END, iid=str(i), values=(i + 1, f"{f:g}", f"{y:g}"))

    def _lim_select_point(self):
        sel = self.lim_ptree.selection()
        k = self._lim_sel()
        if not sel or k is None:
            return
        f, y = self.limit_lines[k]["points"][int(sel[0])]
        self.lim_pf.set(f"{f:g}")
        self.lim_py.set(f"{y:g}")

    def _lim_point_add_or_update(self, add=None):
        k = self._lim_sel()
        if k is None:
            if not self.limit_lines:
                self._lim_add_line()
                k = 0
            else:
                return
        try:
            f, y = float(self.lim_pf.get()), float(self.lim_py.get())
            if f < 0 or not (math.isfinite(f) and math.isfinite(y)):
                raise ValueError
        except ValueError:
            messagebox.showerror("Limit lines", "Enter a frequency (MHz, ≥ 0) and a level.",
                                 parent=self.lim_win)
            return
        pts = self.limit_lines[k]["points"]
        sel = self.lim_ptree.selection()
        if add is None:
            add = not sel
        if add or not sel:
            pts.append((f, y))
        else:
            pts[int(sel[0])] = (f, y)
        order = sorted(range(len(pts)), key=lambda i: pts[i][0])
        new_index = order.index(len(pts) - 1 if (add or not sel) else int(sel[0]))
        pts[:] = [pts[i] for i in order]
        self._lim_refresh_points()
        self.lim_ptree.selection_set(str(new_index))
        self._limits_changed()

    def _lim_point_del(self):
        k = self._lim_sel()
        sel = self.lim_ptree.selection()
        if k is None or not sel:
            return
        del self.limit_lines[k]["points"][int(sel[0])]
        self._lim_refresh_points()
        self._limits_changed()

    def _lim_offset_apply(self):
        k = self._lim_sel()
        if k is None:
            return
        try:
            dy = float(self.lim_offset.get())
        except ValueError:
            messagebox.showerror("Limit lines", "The offset must be a number.", parent=self.lim_win)
            return
        pts = self.limit_lines[k]["points"]
        pts[:] = [(f, y + dy) for f, y in pts]
        self._lim_refresh_points()
        self._limits_changed()

    def _lim_results(self):
        """[(raw line, text, tag)] for every line, in the order of the list."""
        out = []
        if self.params is None:
            return out
        for line in self.limit_lines:
            try:
                ln = normalize_limit_line(line)
            except (ValueError, TypeError) as exc:
                out.append((line, f"{line.get('name', 'Limit')}: {exc}", "note"))
                continue
            if not ln["show"]:
                out.append((line, f"{ln['name']}: hidden (not tested)", "note"))
                continue
            res = check_limit_line(ln, self.freqs, limit_trace(ln["plot"], ln["target"],
                                                                self.s, self.gd))
            tag = "note" if res["passed"] is None else ("pass" if res["passed"] else "fail")
            where = "GD " if ln["plot"] == "gd" else ""
            out.append((line, where + limit_result_text(ln, res), tag))
        return out

    def _lim_show_results(self):
        if self.lim_win is None:
            return
        res = self._lim_results()
        box = self.lim_result
        box.configure(state="normal")
        box.delete("1.0", tk.END)
        tested = [t for _, _, t in res if t in ("pass", "fail")]
        if tested:
            overall = "FAIL" if "fail" in tested else "PASS"
            box.insert(tk.END, f"Overall: {overall} ({tested.count('pass')} of {len(tested)} "
                               f"lines pass)\n", "fail" if overall == "FAIL" else "pass")
        elif not res:
            box.insert(tk.END, "No limit lines. Click Add to create one.", "note")
        for _, txt, tag in res:
            box.insert(tk.END, txt + "\n", tag)
        if res and not self.var_show_limits.get():
            box.insert(tk.END, "The Limits box on the Response and Group delay tabs is off, so "
                               "the plots show no limit lines.\n", "note")
        box.configure(state="disabled")

    def _lim_copy(self):
        txt = self.lim_result.get("1.0", tk.END).strip()
        if txt:
            self.clipboard_clear()
            self.clipboard_append(txt)

    # ---- limit-set files
    def _limit_menu_button(self, parent):
        """'▾' menu next to a Limit lines… button: open / save the limit set, recent sets."""
        mb = ttk.Menubutton(parent, text="▾")
        menu = tk.Menu(mb, tearoff=False, postcommand=lambda: self._fill_limit_menu(menu))
        mb["menu"] = menu
        return mb

    def _fill_limit_menu(self, menu):
        menu.delete(0, tk.END)
        menu.add_command(label="Open limit set…", command=self._lim_load)
        menu.add_command(label="Add lines from a set…", command=lambda: self._lim_load(False))
        menu.add_command(label="Save limit set", command=self._lim_save,
                         state="normal" if self.limit_lines else "disabled")
        menu.add_command(label="Save limit set as…", command=lambda: self._lim_save(True),
                         state="normal" if self.limit_lines else "disabled")
        recent = [p for p in self.settings.get("recent_limit_files", []) if os.path.isfile(p)]
        if recent:
            menu.add_separator()
            menu.add_command(label="Recent limit sets:", state="disabled")
            for path in recent:
                menu.add_command(label="   " + self._short_path(path),
                                 command=lambda p=path: self._lim_open_file(p))
        menu.add_separator()
        self._startup_menu_var = tk.BooleanVar(value=bool(self.limit_file) and
                                               self._is_startup_set(self.limit_file))
        menu.add_checkbutton(label="Load the current set at start-up",
                             variable=self._startup_menu_var,
                             command=lambda: self._set_startup(self._startup_menu_var.get()),
                             state="normal" if self.limit_file else "disabled")
        state = "normal" if self.limit_lines else "disabled"
        menu.add_checkbutton(label="Draw limit lines on the plots", variable=self.var_show_limits,
                             command=self._limits_display_changed)
        menu.add_command(label="Show all limit lines", state=state,
                         command=lambda: self._lim_set_all_shown(True))
        menu.add_command(label="Hide all limit lines", state=state,
                         command=lambda: self._lim_set_all_shown(False))
        menu.add_separator()
        menu.add_command(label="Clear all limit lines", command=self._lim_clear_all,
                         state="normal" if self.limit_lines else "disabled")

    @staticmethod
    def _short_path(path, keep=48):
        return path if len(path) <= keep else "…" + path[-(keep - 1):]

    def _is_startup_set(self, path):
        return bool(path) and os.path.abspath(path) == self.settings.get("startup_limit_file")

    def _set_startup(self, on):
        """Makes the current limit set load when the program starts (or stops that)."""
        if on and self.limit_file:
            if self.limit_dirty and messagebox.askyesno(
                    "Limit lines", "Save the current changes first, so the start-up set "
                                   "includes them?", parent=self.lim_win or self):
                self._lim_save()
            self.settings["startup_limit_file"] = os.path.abspath(self.limit_file)
        elif self._is_startup_set(self.limit_file):
            self.settings.pop("startup_limit_file", None)
        save_settings(self.settings)
        if self.lim_win is not None:
            self.lim_startup_var.set(self._is_startup_set(self.limit_file))
        self._lim_show_file()

    def _lim_toggle_startup(self):
        if not self.limit_file:
            self.lim_startup_var.set(False)
            messagebox.showinfo("Limit lines", "Save the limit set to a file first.",
                                parent=self.lim_win)
            return
        self._set_startup(self.lim_startup_var.get())

    def _remember_limit_file(self, path):
        path = os.path.abspath(path)
        recent = [p for p in self.settings.get("recent_limit_files", []) if p != path]
        self.settings["recent_limit_files"] = [path] + recent[:MAX_RECENT_LIMIT_FILES - 1]
        self.settings["limit_dir"] = os.path.dirname(path)
        save_settings(self.settings)

    def _lim_show_file(self):
        """Window title of the editor and its 'Limit set' line."""
        if self.lim_win is None:
            return
        name = os.path.basename(self.limit_file) if self.limit_file else "(not saved)"
        star = " *" if self.limit_dirty and self.limit_lines else ""
        extra = "  — loads at start-up" if self._is_startup_set(self.limit_file) else ""
        self.lim_file_label.config(text=name + star + extra)
        self.lim_win.title(f"Limit lines — {name}{star}")
        self.lim_startup_var.set(self._is_startup_set(self.limit_file))

    def _lim_desc_changed(self):
        if self.lim_desc_var.get() != self.limit_desc:
            self.limit_desc = self.lim_desc_var.get()
            self.limit_dirty = True
            self._lim_show_file()

    # ------------------------------------------------------------- configuration files
    def _build_menu(self):
        bar = tk.Menu(self)
        fm = tk.Menu(bar, tearoff=0)
        fm.add_command(label="New configuration", command=self.project_new)
        fm.add_command(label="Open configuration…", accelerator="Ctrl+O",
                       command=self.project_open)
        self.recent_menu = tk.Menu(fm, tearoff=0)
        fm.add_cascade(label="Recent configurations", menu=self.recent_menu)
        fm.add_separator()
        fm.add_command(label="Save configuration", accelerator="Ctrl+S",
                       command=self.project_save, state="disabled")
        self.file_menu = fm
        self._save_item = fm.index(tk.END)      # active only once a file name is chosen
        fm.add_command(label="Save configuration as…", accelerator="Ctrl+Shift+S",
                       command=lambda: self.project_save(save_as=True))
        fm.add_separator()
        fm.add_command(label="Folder for extracted files…", command=self._choose_extract_folder)
        fm.add_separator()
        fm.add_command(label="Exit", command=self._on_close)
        bar.add_cascade(label="File", menu=fm)
        self.config(menu=bar)
        self._fill_recent_menu()
        self.bind("<Control-o>", lambda e: self.project_open())
        self.bind("<Control-s>", lambda e: self.project_save(save_as=self.project_file is None))
        self.bind("<Control-S>", lambda e: self.project_save(save_as=True))

    def _extract_folder(self):
        """Where Touchstone files embedded in a configuration are written when opened: the
        folder chosen by the user (a preference), else the folder of diplexer.py."""
        folder = self.settings.get("extract_dir")
        return folder if isinstance(folder, str) and folder else PROGRAM_DIR

    def _choose_extract_folder(self):
        """Lets the user pick the folder for files extracted from configurations."""
        cur = self._extract_folder()
        dlg = tk.Toplevel(self)
        dlg.title("Folder for extracted files")
        dlg.transient(self)
        dlg.resizable(False, False)
        frm = ttk.Frame(dlg, padding=10)
        frm.pack(fill=tk.BOTH, expand=True)
        ttk.Label(frm, text="When a configuration brings a Touchstone load file that is not on "
                            "this computer, the file is written to this folder:",
                  wraplength=460, justify=tk.LEFT).grid(row=0, column=0, columnspan=3,
                                                       sticky="w")
        var = tk.StringVar(value=cur)
        ttk.Entry(frm, textvariable=var, width=60).grid(row=1, column=0, columnspan=2,
                                                        sticky="ew", pady=6)

        def browse():
            d = filedialog.askdirectory(parent=dlg, initialdir=var.get() or PROGRAM_DIR,
                                        title="Folder for extracted files")
            if d:
                var.set(d)

        ttk.Button(frm, text="Browse…", command=browse).grid(row=1, column=2, padx=(6, 0))
        ttk.Label(frm, text=f"Default: the program folder, {PROGRAM_DIR}",
                  foreground="gray", wraplength=460, justify=tk.LEFT).grid(
            row=2, column=0, columnspan=3, sticky="w")
        msg = ttk.Label(frm, text="", foreground="#B00000", wraplength=460)
        msg.grid(row=3, column=0, columnspan=3, sticky="w")

        def ok():
            d = os.path.abspath(os.path.expanduser(var.get().strip())) if var.get().strip() \
                else PROGRAM_DIR
            if not _folder_writable(d):
                msg.config(text=f"⚠ {d} cannot be created or written.")
                return
            if os.path.normcase(d) == os.path.normcase(PROGRAM_DIR):
                self.settings.pop("extract_dir", None)
            else:
                self.settings["extract_dir"] = d
            save_settings(self.settings)
            dlg.destroy()

        br = ttk.Frame(frm)
        br.grid(row=4, column=0, columnspan=3, sticky="e", pady=(8, 0))
        ttk.Button(br, text="Program folder", command=lambda: var.set(PROGRAM_DIR)).pack(
            side=tk.LEFT, padx=(0, 12))
        ttk.Button(br, text="OK", width=8, command=ok).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(br, text="Cancel", width=8, command=dlg.destroy).pack(side=tk.LEFT)
        self.extract_dlg = dlg

    def _fill_recent_menu(self):
        m = self.recent_menu
        m.delete(0, tk.END)
        recent = [p for p in self.settings.get("recent_projects", []) if isinstance(p, str)]
        if not recent:
            m.add_command(label="(none)", state="disabled")
            return
        for k, path in enumerate(recent, start=1):
            m.add_command(label=f"{k}  {os.path.basename(path)}   ({os.path.dirname(path)})",
                          command=lambda p=path: self.project_open(p))
        m.add_separator()
        m.add_command(label="Clear list", command=self._clear_recent_projects)

    def _clear_recent_projects(self):
        self.settings["recent_projects"] = []
        save_settings(self.settings)
        self._fill_recent_menu()

    def _remember_project(self, path):
        path = os.path.abspath(path)
        recent = [p for p in self.settings.get("recent_projects", []) if p != path]
        self.settings["recent_projects"] = [path] + recent[:MAX_RECENT_PROJECTS - 1]
        self.settings["project_dir"] = os.path.dirname(path)
        save_settings(self.settings)
        self._fill_recent_menu()

    def _update_save_item(self):
        """Save configuration is active only when a configuration file is in use (after Save
        configuration as…, Open configuration… or a recent configuration), so a file name
        and folder are always chosen knowingly."""
        self.file_menu.entryconfigure(self._save_item,
                                      state="normal" if self.project_file else "disabled")

    def _set_title(self):
        self._update_save_item()
        name = (f" — {os.path.basename(self.project_file)}" if self.project_file else "")
        self.title(f"{PROGRAM_NAME} {__version__} ({REVISION_DATE}){name}")

    def _config_vars(self):
        """Every plain setting of the configuration: 'section.key' -> Tk variable. One list
        serves both saving and restoring, so nothing can be saved and not restored."""
        v = {
            "design.response": self.var_response, "design.ripple_db": self.var_ripple,
            "design.stop_db": self.var_stop, "design.r0_ohm": self.var_r0,
            "design.order": self.var_order,
            "design.lp_hp.crossover_mhz": self.var_fc,
            "design.lp_hp.separate_cutoffs": self.var_split,
            "design.lp_hp.lp_cutoff_mhz": self.var_flp, "design.lp_hp.hp_cutoff_mhz": self.var_fhp,
            "design.bp_bs.f1_mhz": self.var_f1, "design.bp_bs.f2_mhz": self.var_f2,
            "design.bp_bp.junction_compensation": self.var_bp_comp,
            "parts.series": self.var_parts,
            "parts.q_inductor": self.var_q_l, "parts.q_capacitor": self.var_q_c,
            "plot.s21": self.var_s21, "plot.s31": self.var_s31, "plot.s11": self.var_s11,
            "plot.s23": self.var_s23, "plot.floor_db": self.var_floor,
            "plot.exact_overlay": self.var_show_exact, "plot.band_zones": self.var_ham,
            "plot.limit_lines_shown": self.var_show_limits,
            "plot.group_delay_min_ns": self.var_gd_min, "plot.group_delay_max_ns": self.var_gd_max,
            "plot.data_format": self.var_data_fmt, "plot.data_group_delay": self.var_data_gd,
            "plot.level_trace": self.var_lvl_trace, "plot.level_db": self.var_lvl_db,
            "exports.touchstone_format": self.var_ts_format,
            "exports.spice_format": self.var_spice_fmt,
            "monte_carlo.iterations": self.mc_iter_var, "monte_carlo.seed": self.mc_seed_var,
            "monte_carlo.distribution": self.mc_dist_var,
            "monte_carlo.nominal_series": self.mc_series_var,
            "monte_carlo.display": self.mc_display_var,
            "monte_carlo.yield_spec_db": self.mc_spec_var,
            "monte_carlo.band_zones": self.mc_ham_var,
            "monte_carlo.test_limit_lines": self.mc_use_limits,
            "monte_carlo.sensitivity_view": self.mc_sens_view_var,
            "monte_carlo.sensitivity_value": self.mc_sens_value_var,
            "voltages_currents.drive_port": self.vi_drive_var,
            "voltages_currents.power": self.vi_power_var,
            "voltages_currents.power_unit": self.vi_unit_var,
            "voltages_currents.range1_from_mhz": self.vi_flo_var,
            "voltages_currents.range1_to_mhz": self.vi_fhi_var,
            "voltages_currents.range2_from_mhz": self.vi_flo2_var,
            "voltages_currents.range2_to_mhz": self.vi_fhi2_var,
            "voltages_currents.view": self.vi_show_var,
            "voltages_currents.log_axis": self.vi_log_var,
            "voltages_currents.band_zones": self.vi_ham_var,
        }
        for k in range(2):
            arm = f"design.bp_bp.arm{k + 1}"
            v[f"{arm}.from_mhz"] = self.var_bp_f[2 * k]
            v[f"{arm}.to_mhz"] = self.var_bp_f[2 * k + 1]
            v[f"{arm}.response"] = self.var_bp_resp[k]
            v[f"{arm}.order"] = self.var_bp_order[k]
            v[f"{arm}.ripple_db"] = self.var_bp_ripple[k]
        for key, var in self.mc_show.items():
            v[f"monte_carlo.panels.{key}"] = var
        for port in (1, 2, 3):
            st = self.vi_load[port]
            for key in ("mode", "r", "x"):
                v[f"voltages_currents.loads.port{port}.{key}"] = st[key]
        return v

    def get_config(self, embed=True):
        """The complete configuration as a JSON-ready dict (results are not included: they
        are recalculated from it)."""
        kind = self._kind()
        sweeps = dict(self._sweep_store)
        sweeps[kind] = (self.var_fstart.get(), self.var_fstop.get(), self.var_npts.get())
        cross = dict(self._cross_store)
        cross[kind] = self.var_cross.get()
        data = {"diplexer_config": PROJECT_FORMAT, "program": PROGRAM_NAME,
                "version": __version__, "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
        project_set(data, "design.type", kind)
        for key, var in self._config_vars().items():
            project_set(data, key, var.get())
        project_set(data, "sweep", {k: {"start_mhz": a, "stop_mhz": b, "points": n}
                                    for k, (a, b, n) in sweeps.items()})
        project_set(data, "design.crossover_at", cross)
        project_set(data, "parts.q_parts",
                    {r: ("inf" if q == math.inf else q) for r, q in sorted(self.q_overrides.items())})
        project_set(data, "parts.entered_values", dict(sorted(self.value_overrides.items())))
        project_set(data, "markers", [v.get() for v in self.marker_vars])
        project_set(data, "view.output_tab", self.tabs.index(self.tabs.select()))
        project_set(data, "limit_lines", {
            "description": self.limit_desc, "source_file": self.limit_file or "",
            "lines": [dict(l, points=[list(p) for p in l["points"]]) for l in self.limit_lines]})
        project_set(data, "band_zones", {"name": band_set_name, "bands": [
            {"name": n, "start_mhz": a, "stop_mhz": z} for n, a, z in band_zones]})
        project_set(data, "monte_carlo.common_tolerance_pct", self.mc_default_tol)
        project_set(data, "monte_carlo.part_tolerances_pct", dict(sorted(self.mc_tol.items())))
        project_set(data, "voltages_currents.markers", [v.get() for v in self.vi_marker_vars])
        project_set(data, "voltages_currents.points_mhz", list(self.vi_points))
        for port in (1, 2, 3):
            f = self.vi_load[port]["file"].get().strip()
            project_set(data, f"voltages_currents.loads.port{port}.file",
                        (embed_text_file(f) if embed else {"name": os.path.basename(f),
                                                           "path": f}) if f else None)
        return data

    def _comparable(self, data):
        """A configuration without the fields that change on every save."""
        d = dict(data)
        for k in ("saved", "version"):
            d.pop(k, None)
        return d

    def _project_check_saved(self, action):
        """When a configuration file is in use and the settings have changed since it was
        saved or opened, offers to save. False = cancel the action."""
        if self.project_file is None or self._project_saved is None:
            return True
        try:
            now = self._comparable(self.get_config(embed=False))
        except Exception:
            return True
        if now == self._project_saved:
            return True
        ans = messagebox.askyesnocancel(
            "Configuration", f"Save the changes to {os.path.basename(self.project_file)} "
                             f"before {action}?", parent=self)
        if ans is None:
            return False
        return self.project_save() if ans else True

    def project_save(self, save_as=False):
        """Writes the configuration to its file (asking for one the first time)."""
        path = self.project_file
        if save_as or not path:
            init = os.path.basename(path) if path else "diplexer" + PROJECT_EXT
            path = filedialog.asksaveasfilename(
                parent=self, title="Save configuration", defaultextension=PROJECT_EXT,
                initialfile=init, initialdir=self.settings.get("project_dir") or None,
                filetypes=[("Configuration", "*.json"), ("All files", "*.*")])
            if not path:
                return False
        try:
            data = self.get_config()
            write_project(path, data)
        except (OSError, TypeError, ValueError) as exc:
            messagebox.showerror("Save configuration", f"Could not save {path}:\n{exc}",
                                 parent=self)
            return False
        self.project_file = os.path.abspath(path)
        self._project_saved = self._comparable(self.get_config(embed=False))
        self._remember_project(self.project_file)
        self._set_title()
        self.status.config(text=f"Configuration saved to {os.path.basename(path)}.",
                           foreground="#1a7f37")
        return True

    def project_open(self, path=None):
        """Restores the program from a configuration file."""
        if not self._project_check_saved("opening another configuration"):
            return False
        if path is None:
            path = filedialog.askopenfilename(
                parent=self, title="Open configuration",
                initialdir=self.settings.get("project_dir") or None,
                filetypes=[("Configuration", "*.json"), ("All files", "*.*")])
            if not path:
                return False
        try:
            data = read_project(path)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Open configuration", f"{os.path.basename(path)}: {exc}",
                                 parent=self)
            if isinstance(exc, OSError):        # gone: drop it from the recent list
                self.settings["recent_projects"] = [
                    p for p in self.settings.get("recent_projects", []) if p != path]
                save_settings(self.settings)
                self._fill_recent_menu()
            return False
        notes = self.set_config(data)
        self.project_file = os.path.abspath(path)
        self._project_saved = self._comparable(self.get_config(embed=False))
        self._remember_project(self.project_file)
        self._set_title()
        msg = f"Configuration {os.path.basename(path)} opened."
        self.status.config(text=msg if not notes else msg + " " + f"{len(notes)} note(s).",
                           foreground="#1a7f37" if not notes else "#9a6700")
        if notes:
            messagebox.showwarning("Open configuration",
                                   f"{os.path.basename(path)} was opened. Notes:\n\n• "
                                   + "\n• ".join(notes), parent=self)
        return True

    def project_new(self):
        """Back to the settings the program starts with."""
        if not self._project_check_saved("starting a new configuration"):
            return
        self.set_config(self._project_defaults)
        self.project_file = None
        self._project_saved = None
        self._set_title()
        self.status.config(text="New configuration: the start-up settings.", foreground="black")

    def set_config(self, data):
        """Restores a configuration (see get_config). Missing items keep their defaults,
        unknown ones are ignored, bad values are skipped with a note. Returns the notes."""
        notes = []
        fmt = data.get("diplexer_config", PROJECT_FORMAT)
        if isinstance(fmt, (int, float)) and fmt > PROJECT_FORMAT:
            notes.append(f"the file was written by a newer version ({data.get('version', '?')});"
                         " settings this version does not know were ignored")
        # open windows are closed during the restore and opened again afterwards
        reopen_mc, reopen_vi = self.mc_win is not None, self.vi_win is not None
        self.close_mc_window()
        self.close_vi_window()
        self.close_limit_window()
        self._band_close()
        # 1. the design type tab (it swaps in that tab's sweep and band-edge setting)
        kind = project_get(data, "design.type", "diplexer")
        if kind in DESIGN_KINDS:
            self.kind_tabs.select(DESIGN_KINDS.index(kind))
            self._kind_changed_silent()
        elif kind is not None:
            notes.append(f"unknown design type '{kind}'")
        kind = self._kind()
        # 2. plain settings
        allowed = {str(v): ok for v, ok in (            # Tk variable name -> allowed values
            (self.var_response, ["Butterworth", "Chebyshev", "Bessel", "Gaussian"]
             + (["Elliptic"] if kind == "diplexer" else [])),
            (self.var_parts, PART_CHOICES), (self.mc_series_var, PART_CHOICES),
            (self.var_cross, ["3 dB point", "Ripple edge"]),
            (self.var_ts_format, list(TOUCHSTONE_FORMATS)),
            (self.var_spice_fmt, list(SPICE_FORMATS)),
            (self.vi_show_var, [k for k, _ in VI_VIEWS]), (self.vi_drive_var, ["1", "2", "3"]))}
        for k in range(2):
            allowed[str(self.var_bp_resp[k])] = ["Butterworth", "Chebyshev", "Bessel", "Gaussian"]
        for port in (1, 2, 3):
            allowed[str(self.vi_load[port]["mode"])] = [t for _, t in self.VI_LOAD_MODES]
        for key, var in self._config_vars().items():
            val = project_get(data, key)
            if val is None:
                continue
            try:
                if isinstance(var, tk.BooleanVar):
                    if not isinstance(val, bool):
                        raise ValueError
                    var.set(val)
                else:
                    val = str(val)
                    if str(var) in allowed and val not in allowed[str(var)]:
                        raise ValueError
                    var.set(val)
            except (ValueError, tk.TclError):
                notes.append(f"{key}: '{val}' is not a valid setting; kept {var.get()!r}")
        # 3. each tab's sweep and band-edge setting
        for k_, sw in (project_get(data, "sweep", {}) or {}).items():
            if k_ in self._sweep_store and isinstance(sw, dict):
                self._sweep_store[k_] = (str(sw.get("start_mhz", self._sweep_store[k_][0])),
                                         str(sw.get("stop_mhz", self._sweep_store[k_][1])),
                                         str(sw.get("points", self._sweep_store[k_][2])))
        for k_, c in (project_get(data, "design.crossover_at", {}) or {}).items():
            if k_ in self._cross_store and c in ("3 dB point", "Ripple edge"):
                self._cross_store[k_] = c
        self.var_fstart.set(self._sweep_store[kind][0])
        self.var_fstop.set(self._sweep_store[kind][1])
        self.var_npts.set(self._sweep_store[kind][2])
        self.var_cross.set(self._cross_store[kind])
        # 4. per-part settings
        self.q_overrides, self.value_overrides = {}, {}
        for ref, q in (project_get(data, "parts.q_parts", {}) or {}).items():
            try:
                q = math.inf if str(q).lower() in ("inf", "infinity") else float(q)
                if not q > 0:
                    raise ValueError
                self.q_overrides[str(ref).upper()] = q
            except (TypeError, ValueError):
                notes.append(f"Q of {ref}: '{q}' is not valid")
        for ref, val in (project_get(data, "parts.entered_values", {}) or {}).items():
            try:
                ref = str(ref).upper()
                v = float(val) if isinstance(val, (int, float)) else parse_part_value(val, ref[0])
                if not (math.isfinite(v) and v > 0) or ref[0] not in "LC":
                    raise ValueError
                self.value_overrides[ref] = v
            except (TypeError, ValueError, IndexError):
                notes.append(f"value of {ref}: '{val}' is not valid")
        # 5. markers
        for var, txt in zip(self.marker_vars, (project_get(data, "markers", []) or [])
                            + [""] * MAX_MARKERS):
            var.set(str(txt or ""))
        # 6. limit lines (the file's lines; not read from their original file)
        lim = project_get(data, "limit_lines")
        if isinstance(lim, dict):
            good = []
            for k_, line in enumerate(lim.get("lines", []) or [], start=1):
                try:
                    nl = normalize_limit_line(line)
                    good.append(dict(nl, points=[list(p) for p in nl["points"]]))
                except (ValueError, TypeError, AttributeError, IndexError) as exc:
                    notes.append(f"limit line {k_} skipped: {exc}")
            self.limit_lines = good
            self.limit_file = None
            self.limit_desc = str(lim.get("description", "") or "")
            self.limit_dirty = False
            self._limits_changed(dirty=False)
        # 7. band zones
        bz = project_get(data, "band_zones")
        if isinstance(bz, dict):
            try:
                set_band_zones(bz.get("bands", []), str(bz.get("name", "") or ""))
            except (ValueError, TypeError) as exc:
                notes.append(f"band zones kept: {exc}")
        # 8. Monte Carlo
        try:
            tol = float(project_get(data, "monte_carlo.common_tolerance_pct", self.mc_default_tol))
            if not 0 <= tol <= 100:
                raise ValueError
            self.mc_default_tol = tol
        except (TypeError, ValueError):
            notes.append("Monte Carlo common tolerance is not valid")
        self.mc_tol = {}
        for ref, t in (project_get(data, "monte_carlo.part_tolerances_pct", {}) or {}).items():
            try:
                t = float(t)
                if not 0 <= t <= 100:
                    raise ValueError
                self.mc_tol[str(ref).upper()] = t
            except (TypeError, ValueError):
                notes.append(f"Monte Carlo tolerance of {ref}: '{t}' is not valid")
        self._mc_series_keep = project_get(data, "monte_carlo.nominal_series") is not None
        # 9. voltages and currents
        for var, txt in zip(self.vi_marker_vars,
                            (project_get(data, "voltages_currents.markers", []) or [])
                            + [""] * MAX_MARKERS):
            var.set(str(txt or ""))
        for port in (1, 2, 3):
            st = self.vi_load[port]
            st["ts"] = None
            entry = project_get(data, f"voltages_currents.loads.port{port}.file")
            if isinstance(entry, dict):
                path, note = restore_text_file(entry, self._extract_folder())
                st["file"].set(path or "")
                if note:
                    notes.append(f"port {port} load {note}")
            elif entry is None and project_get(data, "voltages_currents") is not None:
                st["file"].set("")
        # 10. recalculate, then what depends on the result
        self._split_states()
        self._toggle_ripple()
        self.calculate()
        tab = project_get(data, "view.output_tab")
        if isinstance(tab, int) and 0 <= tab < self.tabs.index("end"):
            self.tabs.select(tab)
        pts = []
        for f in project_get(data, "voltages_currents.points_mhz", []) or []:
            try:
                if float(f) > 0:
                    pts.append(float(f))
            except (TypeError, ValueError):
                pass
        self.vi_points = pts[:VI_MAX_POINTS]     # shown when the V / I window opens
        if reopen_mc and self.params is not None:
            self.open_mc_window()
        if reopen_vi and self.params is not None:
            self.open_vi_window()
        return notes

    def _kind_changed_silent(self):
        """_kind_changed() without its recalculation (a restore recalculates once at the end)."""
        calc = self.calculate
        self.calculate = lambda *a, **k: None
        try:
            self._kind_changed()
        finally:
            del self.calculate

    # ------------------------------------------------------------------ band zone editor
    def open_band_editor(self):
        """Edits the band-zone set shown on the Response, Monte Carlo and V / I plots."""
        if self.band_win is not None:
            self.band_win.lift()
            return
        win = tk.Toplevel(self)
        win.title("Band zones")
        win.geometry("+120+80")
        win.protocol("WM_DELETE_WINDOW", self._band_close)
        self.band_win = win
        frm = ttk.Frame(win, padding=8)
        frm.pack(fill=tk.BOTH, expand=True)
        frm.columnconfigure(0, weight=1)
        frm.rowconfigure(1, weight=1)
        nr = ttk.Frame(frm)
        nr.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        ttk.Label(nr, text="Set name").pack(side=tk.LEFT)
        self.band_name_var = tk.StringVar(value=band_set_name)
        ttk.Entry(nr, textvariable=self.band_name_var, width=34).pack(side=tk.LEFT, padx=6,
                                                                     fill=tk.X, expand=True)
        cols = ("name", "start", "stop")
        tree = ttk.Treeview(frm, columns=cols, show="headings", height=14, selectmode="extended")
        for c, w, t in zip(cols, (120, 110, 110), ("Band", "Start (MHz)", "Stop (MHz)")):
            tree.heading(c, text=t)
            tree.column(c, width=w, anchor="center")
        sb = ttk.Scrollbar(frm, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        tree.grid(row=1, column=0, sticky="nsew")
        sb.grid(row=1, column=1, sticky="ns")
        tree.bind("<<TreeviewSelect>>", self._band_on_select)
        self.band_tree = tree
        er = ttk.Frame(frm)
        er.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        self.band_e = {}
        for k, (key, txt, w) in enumerate((("name", "Band", 10), ("start", "Start", 10),
                                           ("stop", "Stop (MHz)", 10))):
            ttk.Label(er, text=txt).grid(row=0, column=2 * k, sticky="e", padx=(0 if k == 0 else 6, 2))
            var = tk.StringVar()
            ent = ttk.Entry(er, textvariable=var, width=w)
            ent.grid(row=0, column=2 * k + 1, sticky="w")
            ent.bind("<Return>", lambda e: self._band_add(update=True))
            self.band_e[key] = var
        br = ttk.Frame(frm)
        br.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        for txt, cmd in (("Add", lambda: self._band_add(update=False)),
                         ("Update", lambda: self._band_add(update=True)),
                         ("Delete", self._band_delete), ("Clear all", self._band_clear)):
            ttk.Button(br, text=txt, command=cmd).pack(side=tk.LEFT, padx=(0, 4))
        fr = ttk.Frame(frm)
        fr.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        for txt, cmd in (("Load…", self._band_load), ("Save as…", self._band_save),
                         ("US default", self._band_default)):
            ttk.Button(fr, text=txt, command=cmd).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Label(frm, text="Select a band to edit it, or type a new one and Add. Load reads a "
                            "band set (.json) or a text / CSV file of: name, start MHz, stop MHz. "
                            "Apply saves the set for next time and redraws every plot.",
                  foreground="gray", wraplength=380, justify=tk.LEFT).grid(
            row=5, column=0, columnspan=2, sticky="w", pady=(8, 0))
        self.band_msg = ttk.Label(frm, text="", foreground="#B00000")
        self.band_msg.grid(row=6, column=0, columnspan=2, sticky="w")
        ok = ttk.Frame(frm)
        ok.grid(row=7, column=0, columnspan=2, sticky="e", pady=(8, 0))
        for txt, cmd in (("OK", lambda: self._band_apply(close=True)),
                         ("Apply", self._band_apply), ("Cancel", self._band_close)):
            ttk.Button(ok, text=txt, width=8, command=cmd).pack(side=tk.LEFT, padx=(4, 0))
        self._band_fill(band_zones)

    def _band_fill(self, bands, select=None):
        tree = self.band_tree
        tree.delete(*tree.get_children())
        for k, (n, a, z) in enumerate(normalize_bands(bands)):
            iid = tree.insert("", tk.END, values=(n, f"{a:.6g}", f"{z:.6g}"))
            if select is not None and (n, a, z) == select:
                tree.selection_set(iid)
                tree.see(iid)

    def _band_rows(self):
        t = self.band_tree
        return [tuple(t.item(i, "values")) for i in t.get_children()]

    def _band_on_select(self, event=None):
        sel = self.band_tree.selection()
        if len(sel) == 1:
            n, a, z = self.band_tree.item(sel[0], "values")
            for key, v in zip(("name", "start", "stop"), (n, a, z)):
                self.band_e[key].set(v)

    def _band_add(self, update=False):
        try:
            new = normalize_bands([(self.band_e["name"].get(), self.band_e["start"].get(),
                                    self.band_e["stop"].get())])[0]
        except ValueError as exc:
            self.band_msg.config(text=f"⚠ {str(exc).replace('band 1', 'This band')}")
            return
        rows = self._band_rows()
        sel = self.band_tree.selection()
        if update and len(sel) == 1:
            rows.pop(self.band_tree.index(sel[0]))
        elif update:
            self.band_msg.config(text="⚠ Select one band to update (or use Add).")
            return
        self.band_msg.config(text="")
        self._band_fill(rows + [new], select=new)

    def _band_delete(self):
        sel = set(self.band_tree.selection())
        rows = [self.band_tree.item(i, "values") for i in self.band_tree.get_children()
                if i not in sel]
        self._band_fill(rows)

    def _band_clear(self):
        self._band_fill([])

    def _band_default(self):
        self.band_name_var.set(DEFAULT_BAND_SET_NAME)
        self._band_fill(HAM_BANDS)

    def _band_load(self):
        path = filedialog.askopenfilename(
            parent=self.band_win, title="Load band set",
            filetypes=[("Band set (JSON)", "*.json"), ("Text / CSV", "*.csv *.txt"),
                       ("All files", "*.*")])
        if not path:
            return
        try:
            name, bands = load_band_set(path)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Band zones", f"Could not load {os.path.basename(path)}:\n{exc}",
                                 parent=self.band_win)
            return
        self.band_name_var.set(name)
        self._band_fill(bands)
        self.band_msg.config(text="")

    def _band_save(self):
        path = filedialog.asksaveasfilename(
            parent=self.band_win, title="Save band set", defaultextension=".json",
            initialfile=(re.sub(r"[^\w.-]+", "_", self.band_name_var.get().strip()) or "bands")
            + ".json", filetypes=[("Band set (JSON)", "*.json"), ("All files", "*.*")])
        if not path:
            return
        try:
            save_band_set(path, self._band_rows(), self.band_name_var.get().strip())
        except (OSError, ValueError) as exc:
            messagebox.showerror("Band zones", str(exc), parent=self.band_win)

    def _band_apply(self, close=False):
        try:
            set_band_zones(self._band_rows(), self.band_name_var.get().strip())
        except ValueError as exc:
            self.band_msg.config(text=f"⚠ {exc}")
            return
        self.settings["band_zones"] = {"name": band_set_name, "bands": [
            {"name": n, "start_mhz": a, "stop_mhz": z} for n, a, z in band_zones]}
        save_settings(self.settings)
        self._plot()
        if getattr(self, "mc_win", None) is not None and getattr(self, "mc_data", None) \
                and not getattr(self, "mc_running", False):
            self._mc_redraw()
        if getattr(self, "vi_win", None) is not None and getattr(self, "vi_data", None) is not None:
            self.vi_plot()
        if close:
            self._band_close()

    def _band_close(self):
        if self.band_win is not None:
            self.band_win.destroy()
        self.band_win = None

    def _lim_parent(self):
        return self.lim_win if self.lim_win is not None else self

    def _lim_save(self, ask=False):
        """Saves the limit set: to its own file, or (Save as / first save) to a new one."""
        if not self.limit_lines:
            return False
        path = self.limit_file
        if ask or not path:
            path = filedialog.asksaveasfilename(
                parent=self._lim_parent(), title="Save limit set", defaultextension=".json",
                initialdir=self.settings.get("limit_dir") or None,
                initialfile=os.path.basename(path) if path else "diplexer_limits.json",
                filetypes=[("Limit set (JSON)", "*.json"), ("All files", "*.*")])
            if not path:
                return False
        valid = self._valid_limits()
        bad = len(self.limit_lines) - len(valid)
        if bad and not messagebox.askyesno(
                "Save limit set", f"{bad} line{'s are' if bad > 1 else ' is'} incomplete (fewer "
                                  "than two points at different frequencies) and will be left out "
                                  "of the file. Save the others?", parent=self._lim_parent()):
            return False
        try:
            save_limit_lines(path, valid, self.limit_desc)
        except Exception as exc:
            messagebox.showerror("Save failed", str(exc), parent=self._lim_parent())
            return False
        self.limit_file = path
        self.limit_dirty = bool(bad)
        self._remember_limit_file(path)
        self._lim_show_file()
        self.status.config(text=f"Saved limit set {os.path.basename(path)} ({len(valid)} "
                                f"line{'s' if len(valid) != 1 else ''})", foreground="#1a7f37")
        return True

    def _lim_load(self, replace=True):
        """Open a limit set (replace=True) or add its lines to the current ones."""
        path = filedialog.askopenfilename(
            parent=self._lim_parent(), title="Open limit set" if replace else "Add lines from a set",
            initialdir=self.settings.get("limit_dir") or None,
            filetypes=[("Limit set (JSON)", "*.json"), ("All files", "*.*")])
        if path:
            self._lim_open_file(path, replace)

    def _lim_open_file(self, path, replace=True, quiet=False):
        if replace and self.limit_dirty and self.limit_lines and not quiet:
            ans = messagebox.askyesnocancel(
                "Limit lines", "The current limit lines have unsaved changes. Save them first?",
                parent=self._lim_parent())
            if ans is None or (ans and not self._lim_save()):
                return False
        try:
            lines, info = load_limit_lines(path, strict=False, with_info=True)
        except Exception as exc:
            if not quiet:
                messagebox.showerror("Open failed", f"{os.path.basename(path)}: {exc}",
                                     parent=self._lim_parent())
            return False
        lines = [dict(l, points=list(l["points"])) for l in lines]
        if replace:
            self.limit_lines = lines
            self.limit_file = path
            self.limit_desc = info.get("description", "")
            self.limit_dirty = False
        else:
            self.limit_lines = self.limit_lines + lines
            self.limit_dirty = True
        self._remember_limit_file(path)
        if self.lim_win is not None:
            self.lim_desc_var.set(self.limit_desc)
            self._lim_refresh_lines(select=0 if self.limit_lines else None)
        self._limits_changed(dirty=not replace)
        msg = (f"{'Opened' if replace else 'Added'} {len(lines)} limit line"
               f"{'s' if len(lines) != 1 else ''} from {os.path.basename(path)}")
        if info["skipped"]:
            msg += f"; skipped {len(info['skipped'])} unusable"
        self.status.config(text=msg + ".", foreground="#1a7f37")
        if info["skipped"] and not quiet:
            messagebox.showwarning("Limit lines", "Skipped:\n" + "\n".join(info["skipped"]),
                                   parent=self._lim_parent())
        return True

    def _lim_clear_all(self):
        if not self.limit_lines:
            return
        if not messagebox.askyesno("Limit lines", f"Remove all {len(self.limit_lines)} limit "
                                   "lines?" + (" They have unsaved changes." if self.limit_dirty
                                               else ""), parent=self._lim_parent()):
            return
        self.limit_lines = []
        self.limit_file = None
        self.limit_desc = ""
        if self.lim_win is not None:
            self.lim_desc_var.set("")
            self._lim_refresh_lines()
        self._limits_changed(dirty=False)

    def _lim_import_csv(self):
        """Replaces the selected line's points with those in a CSV / text file
        (a new line if none is selected)."""
        path = filedialog.askopenfilename(
            parent=self.lim_win, title="Import points",
            initialdir=self.settings.get("limit_dir") or None,
            filetypes=[("CSV or text", "*.csv *.txt *.dat"), ("All files", "*.*")])
        if not path:
            return
        try:
            pts = import_limit_points_csv(path)
        except Exception as exc:
            messagebox.showerror("Import failed", str(exc), parent=self.lim_win)
            return
        k = self._lim_sel()
        if k is None:
            line = self._lim_new_line()
            line["name"] = os.path.splitext(os.path.basename(path))[0]
            self.limit_lines.append(line)
            k = len(self.limit_lines) - 1
        self.limit_lines[k]["points"] = sorted(pts, key=lambda p: p[0])
        self._lim_refresh_lines(select=k)
        self._limits_changed()

    def _lim_export_csv(self):
        k = self._lim_sel()
        if k is None or not self.limit_lines[k]["points"]:
            return
        line = self.limit_lines[k]
        safe = re.sub(r"[^\w.-]+", "_", line.get("name", "limit")).strip("_") or "limit"
        path = filedialog.asksaveasfilename(
            parent=self.lim_win, title="Export points", defaultextension=".csv",
            initialdir=self.settings.get("limit_dir") or None, initialfile=safe + ".csv",
            filetypes=[("CSV", "*.csv"), ("All files", "*.*")])
        if not path:
            return
        try:
            export_limit_points_csv(path, line)
        except Exception as exc:
            messagebox.showerror("Export failed", str(exc), parent=self.lim_win)
            return
        self.status.config(text=f"Exported {len(line['points'])} points to "
                                f"{os.path.basename(path)}", foreground="#1a7f37")

    def _startup_limits(self):
        """Loads the start-up limit set, if one is set and still exists."""
        path = self.settings.get("startup_limit_file")
        if path and os.path.isfile(path):
            self._lim_open_file(path, quiet=True)

    def _on_close(self):
        """Offers to save an unsaved configuration and unsaved limit lines before the
        program closes."""
        if not self._project_check_saved("closing"):
            return
        if self.limit_dirty and self.limit_lines and self.project_file is None:
            ans = messagebox.askyesnocancel(
                "Limit lines", "Save the limit lines before closing?", parent=self)
            if ans is None or (ans and not self._lim_save()):
                return
        self.close_vi_window()
        self.destroy()

    # ------------------------------------------------- voltages and currents
    VI_COLS = (("Part", 44), ("Type", 104), ("Value", 82), ("Vpk", 70), ("Vrms", 70),
               ("fV", 64), ("Ipk", 74), ("Irms", 74), ("fI", 64), ("Ploss", 70), ("fP", 64))
    VI_HEAD = {"Part": "Part", "Type": "Type", "Value": "Value", "Vpk": "V peak",
               "Vrms": "V rms", "fV": "at (MHz)", "Ipk": "I peak", "Irms": "I rms",
               "fI": "at (MHz)", "Ploss": "Loss (W)", "fP": "at (MHz)"}
    VI_LOAD_MODES = (("design", "R0 (design)"), ("impedance", "R + jX"), ("open", "Open"),
                     ("short", "Short"), ("file", "Touchstone file"))

    def _init_vi_state(self):
        self.vi_win = None
        self.vi_drive_var = tk.StringVar(value="1")
        self.vi_power_var = tk.StringVar(value="10")
        self.vi_unit_var = tk.StringVar(value="W")
        self.vi_flo_var = tk.StringVar(value="")       # range 1 (blank = whole sweep)
        self.vi_fhi_var = tk.StringVar(value="")
        self.vi_flo2_var = tk.StringVar(value="")      # range 2 (optional)
        self.vi_fhi2_var = tk.StringVar(value="")
        self.vi_show_var = tk.StringVar(value="both")  # a VI_VIEWS key
        self.vi_views = {}
        self.vi_marker_vars = [tk.StringVar() for _ in range(MAX_MARKERS)]
        self.vi_marker_items = []
        self.vi_marker_values = {}
        self.vi_points = []                  # frequencies (MHz) clicked on the V / I plot
        self.vi_point_values = None          # element_vi() at those frequencies
        self.vi_active_points = []           # [(label, MHz, index)] in the active region
        self.vi_plot_data = None
        self.vi_inactive = []
        self.vi_log_var = tk.BooleanVar(value=False)
        self.vi_ham_var = tk.BooleanVar(value=False)
        self.vi_load = {}
        for port in (1, 2, 3):
            self.vi_load[port] = {"mode": tk.StringVar(value="R0 (design)"),
                                  "r": tk.StringVar(value="50"), "x": tk.StringVar(value="0"),
                                  "file": tk.StringVar(value=""), "ts": None}
        self.vi_rows = []
        self.vi_data = None
        self.vi_info = None

    def _vi_port_label(self, port):
        if port == 1:
            return "Port 1 (common)"
        n = self._names()
        return f"Port {port} ({n['s2'] if port == 2 else n['s3']})"

    def open_vi_window(self):
        """Window for the voltages across and currents through the parts."""
        if self.params is None:
            messagebox.showinfo("Voltages & currents", "Calculate a design first.")
            return
        if self.vi_win is not None:
            self.vi_win.lift()
            return
        win = tk.Toplevel(self)
        win.title("Element voltages and currents")
        win.geometry("1300x820+50+30")
        win.protocol("WM_DELETE_WINDOW", self.close_vi_window)
        self.vi_win = win
        win.columnconfigure(1, weight=1)
        win.rowconfigure(0, weight=1)
        left = ttk.Frame(win, padding=8)
        left.grid(row=0, column=0, sticky="nsw")
        right = ttk.Frame(win, padding=(0, 8, 8, 8))
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)

        # ---- drive
        df = ttk.LabelFrame(left, text="Drive (available power)", padding=6)
        df.grid(row=0, column=0, sticky="ew")
        ttk.Label(df, text="Driven port:").grid(row=0, column=0, sticky="w")
        self.vi_drive_box = ttk.Combobox(df, state="readonly", width=17)
        self.vi_drive_box.grid(row=0, column=1, columnspan=2, sticky="w", padx=4)
        self.vi_drive_box.bind("<<ComboboxSelected>>", lambda e: self._vi_drive_changed())
        ttk.Label(df, text="Power:").grid(row=1, column=0, sticky="w", pady=(4, 0))
        pe = ttk.Entry(df, textvariable=self.vi_power_var, width=9)
        pe.grid(row=1, column=1, sticky="w", padx=4, pady=(4, 0))
        pe.bind("<Return>", lambda e: self.vi_update())
        uc = ttk.Combobox(df, textvariable=self.vi_unit_var, values=["W", "dBm"],
                          state="readonly", width=5)
        uc.grid(row=1, column=2, sticky="w", pady=(4, 0))
        uc.bind("<<ComboboxSelected>>", lambda e: self._vi_unit_changed())
        self.vi_drive_lbl = ttk.Label(df, text="", foreground="#1F4E79", justify=tk.LEFT,
                                      wraplength=320)
        self.vi_drive_lbl.grid(row=2, column=0, columnspan=3, sticky="w", pady=(4, 0))

        # ---- terminations of the three ports
        lf = ttk.LabelFrame(left, text="Port loads", padding=6)
        lf.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        self.vi_port_w = {}
        for k, port in enumerate((1, 2, 3)):
            st = self.vi_load[port]
            box = ttk.Frame(lf)
            box.grid(row=k, column=0, sticky="ew", pady=(0 if k == 0 else 8, 0))
            name = ttk.Label(box, text="", width=16, font=("TkDefaultFont", 9, "bold"))
            name.grid(row=0, column=0, sticky="w")
            mode = ttk.Combobox(box, textvariable=st["mode"], state="readonly", width=15,
                                values=[t for _, t in self.VI_LOAD_MODES])
            mode.grid(row=0, column=1, sticky="w")
            mode.bind("<<ComboboxSelected>>", lambda e: (self._vi_widget_states(), self.vi_update()))
            zr = ttk.Frame(box)
            zr.grid(row=1, column=0, columnspan=2, sticky="w", pady=(3, 0))
            ttk.Label(zr, text="R").pack(side=tk.LEFT, padx=(12, 0))
            ents = []
            for var, txt in ((st["r"], "Ω  + jX"), (st["x"], "Ω")):
                e = ttk.Entry(zr, textvariable=var, width=7)
                e.pack(side=tk.LEFT, padx=2)
                e.bind("<Return>", lambda ev: self.vi_update())
                ttk.Label(zr, text=txt).pack(side=tk.LEFT)
                ents.append(e)
            fr = ttk.Frame(box)
            fr.grid(row=2, column=0, columnspan=2, sticky="w", pady=(3, 0))
            fe = ttk.Entry(fr, textvariable=st["file"], width=27)
            fe.pack(side=tk.LEFT, padx=(12, 4))
            fe.bind("<Return>", lambda ev, p=port: self._vi_file_entered(p))
            fb = ttk.Button(fr, text="Browse…", width=8,
                            command=lambda p=port: self._vi_browse(p))
            fb.pack(side=tk.LEFT)
            info = ttk.Label(box, text="", foreground="gray", justify=tk.LEFT, wraplength=300)
            info.grid(row=3, column=0, columnspan=2, sticky="w")
            self.vi_port_w[port] = {"name": name, "mode": mode, "ents": ents, "file": (fe, fb),
                                    "info": info, "zrow": zr, "frow": fr}

        # ---- frequency range
        rf = ttk.LabelFrame(left, text="Frequency ranges (MHz)", padding=6)
        rf.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        for r, (name, lo, hi) in enumerate((("Range 1", self.vi_flo_var, self.vi_fhi_var),
                                            ("Range 2", self.vi_flo2_var, self.vi_fhi2_var))):
            ttk.Label(rf, text=name).grid(row=r, column=0, sticky="w", pady=1)
            for col, var in ((1, lo), (3, hi)):
                e = ttk.Entry(rf, textvariable=var, width=8)
                e.grid(row=r, column=col, padx=3, pady=1)
                e.bind("<Return>", lambda ev: self.vi_update())
            ttk.Label(rf, text="to").grid(row=r, column=2)
        sf = ttk.Frame(rf)                     # which part of the sweep is active
        sf.grid(row=2, column=0, columnspan=4, sticky="w", pady=(4, 0))
        self.vi_show_rbs = {}
        for k, (key, txt) in enumerate(VI_VIEWS):
            rb = ttk.Radiobutton(sf, text=txt, value=key, variable=self.vi_show_var,
                                 command=self._vi_fill)
            rb.grid(row=k // 2, column=k % 2, sticky="w", padx=(0, 12))
            self.vi_show_rbs[key] = rb
        lgf = ttk.Frame(rf)
        lgf.grid(row=3, column=0, columnspan=4, sticky="w", pady=(4, 0))
        ttk.Checkbutton(lgf, text="Log frequency axis", variable=self.vi_log_var,
                        command=self.vi_plot).pack(side=tk.LEFT)
        ttk.Checkbutton(lgf, text="Band zones", variable=self.vi_ham_var,
                        command=self.vi_plot).pack(side=tk.LEFT, padx=(12, 0))
        ttk.Button(lgf, text="…", width=2, command=self.open_band_editor).pack(
            side=tk.LEFT, padx=(2, 0))
        self.vi_range_lbl = ttk.Label(rf, text="", foreground="gray", justify=tk.LEFT,
                                      wraplength=300)
        self.vi_range_lbl.grid(row=4, column=0, columnspan=4, sticky="w", pady=(4, 0))

        # ---- actions
        af = ttk.Frame(left)
        af.grid(row=3, column=0, sticky="w", pady=(10, 0))
        for i, (txt, cmd) in enumerate((("Calculate", self.vi_update),
                                        ("Copy table", self.vi_copy),
                                        ("Export CSV…", self.vi_export),
                                        ("Clear points", self._vi_clear_points),
                                        ("Close", self.close_vi_window))):
            ttk.Button(af, text=txt, width=10, command=cmd).grid(
                row=i // 3, column=i % 3, padx=2, pady=2, sticky="ew")
        ttk.Label(left, text="Worst case = largest value in the active region\n"
                             "(CW, steady state); the sweep runs from range 1's\n"
                             "low end to range 2's high end (both blank = main\n"
                             "sweep). Peak = √2 × rms; generator resistance R0.\n"
                             "Select rows to plot them (Ctrl/Shift-click).\n"
                             "Losses need a finite Q. Markers: MHz, or a level:\n"
                             "C4=100V, L4=2.5A (peak); :2 = 2nd crossing.\n"
                             "Click the plot to add a point P1, P2 … (yellow\n"
                             "rows); right-click removes the nearest one.",
                  foreground="gray", justify=tk.LEFT).grid(row=4, column=0, sticky="w",
                                                           pady=(10, 0))

        # ---- table
        self.vi_title = ttk.Label(right, text="", font=("TkDefaultFont", 10, "bold"),
                                  wraplength=940, justify=tk.LEFT)
        self.vi_title.grid(row=0, column=0, sticky="w")
        tf = ttk.Frame(right)
        tf.grid(row=1, column=0, sticky="ew", pady=(4, 6))
        tf.columnconfigure(0, weight=1)
        cols = [c for c, _ in self.VI_COLS]
        tree = ttk.Treeview(tf, columns=cols, show="headings", height=9, selectmode="extended")
        for c, w in self.VI_COLS:
            tree.heading(c, text=self.VI_HEAD[c])
            tree.column(c, width=w, anchor="center", stretch=True)
        tree.tag_configure("odd", background="#E8F5E9")
        tree.tag_configure("top", foreground="#B00000")
        tree.tag_configure("pt", background=VI_POINT_FILL, foreground=VI_POINT_COLOR)
        sb = ttk.Scrollbar(tf, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        tree.grid(row=0, column=0, sticky="ew")
        sb.grid(row=0, column=1, sticky="ns")
        tree.bind("<<TreeviewSelect>>", lambda e: self.vi_plot())
        self.vi_tree = tree
        self.vi_sum_lbl = ttk.Label(tf, text="", justify=tk.LEFT, foreground="#1F4E79")
        self.vi_sum_lbl.grid(row=1, column=0, columnspan=2, sticky="w", pady=(4, 0))

        # ---- markers (as on the Response tab)
        ms = ttk.Frame(right)
        ms.grid(row=2, column=0, sticky="ew", pady=(0, 2))
        ttk.Label(ms, text="Markers:").pack(side=tk.LEFT, padx=(0, 4))
        for k, var in enumerate(self.vi_marker_vars):
            tk.Label(ms, text=f"M{k + 1}", fg=MARKER_COLORS[k],
                     font=("TkDefaultFont", 9, "bold")).pack(side=tk.LEFT)
            ent = ttk.Entry(ms, textvariable=var, width=9)
            ent.pack(side=tk.LEFT, padx=(1, 5))
            ent.bind("<FocusOut>", lambda e: self.vi_plot())
            ent.bind("<Return>", lambda e: (self.vi_plot(), "break"))
        ttk.Button(ms, text="Clear", width=6, command=self._vi_clear_markers).pack(side=tk.RIGHT)
        ttk.Button(ms, text="From main", width=10, command=self._vi_markers_from_main).pack(
            side=tk.RIGHT, padx=(0, 4))

        # ---- plot
        right.rowconfigure(2, weight=0)
        right.rowconfigure(5, weight=1)
        pf = ttk.Frame(right)
        pf.grid(row=5, column=0, sticky="nsew")
        pf.columnconfigure(0, weight=1)
        pf.rowconfigure(0, weight=1)
        mt = ttk.Frame(right)
        self.vi_mtable_frame = mt
        mt.columnconfigure(0, weight=1)
        self.vi_mtable = ttk.Treeview(mt, show="headings", height=1)
        mxs = ttk.Scrollbar(mt, orient=tk.HORIZONTAL, command=self.vi_mtable.xview)
        mys = ttk.Scrollbar(mt, orient=tk.VERTICAL, command=self.vi_mtable.yview)
        self.vi_mtable.configure(xscrollcommand=mxs.set, yscrollcommand=mys.set)
        self.vi_mtable.grid(row=0, column=0, sticky="ew")
        mys.grid(row=0, column=1, sticky="ns")
        mxs.grid(row=1, column=0, sticky="ew")
        for k, c in enumerate(MARKER_COLORS):
            self.vi_mtable.tag_configure(f"m{k}", foreground=c)
        self.vi_fig = Figure(figsize=(7, 4), dpi=100)
        self.vi_canvas = FigureCanvasTkAgg(self.vi_fig, master=pf)
        self.vi_canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        tb = ttk.Frame(pf)
        tb.grid(row=1, column=0, sticky="ew")
        self.vi_toolbar = NavigationToolbar2Tk(self.vi_canvas, tb)
        self.vi_toolbar.update()
        self._vi_mdrag = None
        self._vi_mdrag_job = None
        self.vi_canvas.mpl_connect("button_press_event", self._vi_click)
        self.vi_canvas.mpl_connect("motion_notify_event", self._vi_marker_motion)
        self.vi_canvas.mpl_connect("button_release_event", self._vi_marker_release)
        self.vi_update()

    def close_vi_window(self):
        if self.vi_win is not None:
            self.vi_win.destroy()
        self.vi_win = None
        self.vi_data = None
        self.vi_views = {}
        self.vi_points = []
        self.vi_point_values = None
        self.vi_active_points = []

    def _vi_drive_port(self):
        try:
            return int(self.vi_drive_var.get())
        except ValueError:
            return 1

    def _vi_drive_changed(self):
        self.vi_drive_var.set(self.vi_drive_box.get().split()[1])
        self.vi_update()

    def _vi_mode(self, port):
        text = self.vi_load[port]["mode"].get()
        return next((k for k, t in self.VI_LOAD_MODES if t == text), "design")

    def _vi_widget_states(self):
        """Port names, the drive selector, and which load inputs are in use."""
        if self.vi_win is None:
            return
        labels = [self._vi_port_label(p) for p in (1, 2, 3)]
        self.vi_drive_box.configure(values=labels)
        self.vi_drive_box.set(labels[self._vi_drive_port() - 1])
        r0 = self.params["r0"] if self.params else 50.0
        for port, w in self.vi_port_w.items():
            w["name"].config(text=labels[port - 1])
            driven = port == self._vi_drive_port()
            mode = self._vi_mode(port)
            if driven:
                w["mode"].grid_remove()          # the driven port has the generator, no load
            else:
                w["mode"].grid()
            # only the inputs of the chosen kind of load are shown
            if mode == "impedance" and not driven:
                w["zrow"].grid()
            else:
                w["zrow"].grid_remove()
            if mode == "file" and not driven:
                w["frow"].grid()
            else:
                w["frow"].grid_remove()
            if driven:
                w["info"].config(text=f"Generator, {r0:g} Ω internal resistance")
            elif mode != "file":
                w["info"].config(text="")

    def _vi_unit_changed(self):
        """Convert the entered power to the new unit."""
        try:
            v = float(self.vi_power_var.get())
            if self.vi_unit_var.get() == "dBm":
                self.vi_power_var.set(f"{watts_to_dbm(v):.6g}")
            else:
                self.vi_power_var.set(f"{dbm_to_watts(v):.6g}")
        except ValueError:
            pass
        self.vi_update()

    def _vi_power_w(self):
        try:
            v = float(self.vi_power_var.get())
        except ValueError:
            raise ValueError("The drive power must be a number.")
        if self.vi_unit_var.get() == "dBm":
            return dbm_to_watts(v)
        if v <= 0:
            raise ValueError("The drive power must be greater than 0 W.")
        return v

    def _vi_browse(self, port):
        path = filedialog.askopenfilename(
            parent=self.vi_win, title=f"{self._vi_port_label(port)} load (Touchstone)",
            filetypes=[("Touchstone", "*.s1p *.s2p *.s3p *.s4p *.S1P *.S2P *.S3P *.S4P"),
                       ("All files", "*.*")])
        if path:
            self._vi_file_entered(port, path)

    def _vi_file_entered(self, port, path=None):
        st = self.vi_load[port]
        if path is not None:
            st["file"].set(path)
        st["ts"] = None
        st["mode"].set(dict(self.VI_LOAD_MODES)["file"])
        self._vi_widget_states()
        self.vi_update()

    def _vi_load_fn(self, port, r0):
        """(function f_hz -> Z array, text, Touchstone or None) of a port's load."""
        st = self.vi_load[port]
        mode = self._vi_mode(port)
        if mode == "design":
            return (lambda ff: np.full(len(ff), complex(r0))), f"{r0:g} Ω", None
        if mode == "open":
            return (lambda ff: np.full(len(ff), complex(np.inf, 0))), "open", None
        if mode == "short":
            return (lambda ff: np.zeros(len(ff), dtype=complex)), "short", None
        if mode == "impedance":
            try:
                zl = complex(float(st["r"].get()), float(st["x"].get()))
            except ValueError:
                raise ValueError(f"{self._vi_port_label(port)}: R and X must be numbers.")
            if zl.real < 0:
                raise ValueError(f"{self._vi_port_label(port)}: R must not be negative.")
            return (lambda ff: np.full(len(ff), zl)), load_text(zl), None
        path = st["file"].get().strip()
        if not path:
            raise ValueError(f"{self._vi_port_label(port)}: choose a Touchstone file.")
        if st["ts"] is None or st["ts"].path != path:
            try:
                st["ts"] = TouchstoneLoad(path)
            except (OSError, ValueError) as exc:
                raise ValueError(f"{self._vi_port_label(port)}: {exc}")
        ts = st["ts"]
        return ts, os.path.basename(path), ts

    def _vi_compute(self):
        """Runs the analysis for the window's settings; returns (rows, data, info)."""
        p = self.params
        r0 = p["r0"]
        drive = self._vi_drive_port()
        p_w = self._vi_power_w()
        f = np.asarray(self.freqs, dtype=float) * 1e6
        notes, fns, texts = [], {}, {}
        for port in (1, 2, 3):
            if port == drive:
                continue
            fn, txt, ts = self._vi_load_fn(port, r0)
            fns[port], texts[port] = fn, txt
            w = self.vi_port_w.get(port) if self.vi_win is not None else None
            if ts is not None:
                if w:
                    w["info"].config(text=ts.describe())
                inside = ts.covers(f)
                if not inside.any():
                    raise ValueError(f"{os.path.basename(ts.path)} does not cover the analysis "
                                     f"range ({f[0] / 1e6:g}–{f[-1] / 1e6:g} MHz).")
                if not inside.all():
                    notes.append(f"limited to {os.path.basename(ts.path)}'s range "
                                 f"{ts.freq[0] / 1e6:g}–{ts.freq[-1] / 1e6:g} MHz")
                f = f[inside]
        ranges = self._vi_ranges()
        if ranges:
            grids = []
            for a, b in ranges:
                g = vi_range_grid(a * 1e6, b * 1e6)
                for fn in fns.values():
                    if isinstance(fn, TouchstoneLoad):
                        g = g[fn.covers(g)]
                if g.size < 2:
                    raise ValueError(f"The load file does not cover {a:g}–{b:g} MHz.")
                grids.append(g)
        else:                                          # broadband: the main sweep
            if f.size < 2:
                raise ValueError("No analysis frequencies in the sweep.")
            grids = [f]
        full = vi_sweep_grid(grids)           # low end of range 1 to high end of range 2
        for fn in fns.values():
            if isinstance(fn, TouchstoneLoad):
                full = full[fn.covers(full)]
        views = vi_views(self.lpf_els, self.hpf_els, grids, r0, drive, p_w, fns, full)
        info = {"drive": drive, "p_w": p_w, "r0": r0, "loads": texts, "notes": notes, "fns": fns,
                "ranges": [(g[0], g[-1]) for g in grids], "n": [g.size for g in grids],
                "sweep": not ranges, "full": (float(full[0]), float(full[-1])),
                "n_full": full.size}
        return views, info

    def _vi_ranges(self):
        """[(lo, hi) MHz] from the range boxes; [] = the whole main sweep (broadband)."""
        out = []
        sweep = (float(self.freqs[0]), float(self.freqs[-1]))
        for k, (lo_var, hi_var) in enumerate(((self.vi_flo_var, self.vi_fhi_var),
                                              (self.vi_flo2_var, self.vi_fhi2_var))):
            lo, hi = lo_var.get().strip(), hi_var.get().strip()
            if not lo and not hi:
                continue
            try:
                a = float(lo) if lo else (sweep[0] if k == 0 else None)
                b = float(hi) if hi else (sweep[1] if k == 0 else None)
            except ValueError:
                raise ValueError(f"Range {k + 1} must be numbers (MHz), or blank.")
            if a is None or b is None:
                raise ValueError("Range 2 needs both a lower and an upper frequency.")
            if not 0 < a < b:
                raise ValueError(f"Range {k + 1}: enter 0 < from < to (MHz).")
            out.append((a, b))
        if len(out) == 2 and out[0][0] < out[1][1] and out[1][0] < out[0][1]:
            raise ValueError("The two ranges overlap; use one range instead.")
        return sorted(out)

    def vi_update(self):
        if self.vi_win is None or self.params is None:
            return
        self._vi_widget_states()
        try:
            views, info = self._vi_compute()
        except ValueError as exc:
            self.vi_title.config(text=f"⚠ {exc}", foreground="#B00000")
            return
        self.vi_views = views
        self.vi_info = info
        p_w, drive, r0 = info["p_w"], info["drive"], info["r0"]
        vg = views["sweep"]["data"]["vg"]
        self.vi_drive_lbl.config(text=(
            f"{p_w:.4g} W = {watts_to_dbm(p_w):.2f} dBm\nEMF {vg:.4g} V peak "
            f"({vg / math.sqrt(2):.4g} V rms) behind {r0:g} Ω"))
        rng = vi_range_text(info["ranges"])
        if info["sweep"]:
            txt = (f"Whole sweep, {rng}, {info['n'][0]} points (main window sweep"
                   + ("; " + "; ".join(info["notes"]) if info["notes"] else "") + ")")
        elif len(info["ranges"]) == 2:
            txt = (f"Sweep {vi_range_text([info['full']])}, {VI_RANGE_POINTS} points per range "
                   f"+ {VI_GAP_POINTS} between")
        else:
            txt = f"{rng}, {VI_RANGE_POINTS} points"
        self.vi_range_lbl.config(text=txt + "; maxima refined between points.")
        for key, rb in self.vi_show_rbs.items():
            rb.configure(state="normal" if key in views else "disabled")
        self._vi_fill()

    def _vi_fill(self):
        """Table, summary and plot for the range chosen under 'Table shows'."""
        if self.vi_win is None or not getattr(self, "vi_views", None):
            return
        info = self.vi_info
        key = self.vi_show_var.get()
        view = self.vi_views.get(key) or self.vi_views["sweep"]
        rows, data, shown = view["rows"], view["data"], view["spans"]
        self.vi_rows, self.vi_data, self.vi_shown = rows, data, shown
        self.vi_plot_data, self.vi_inactive = view["plot"], view["inactive"]
        off_txt = "".join(f" ({vi_range_text([g])} inactive)" for g in view["inactive"])
        p_w, drive = info["p_w"], info["drive"]
        loads_txt = ", ".join(f"port {k_} {t}" for k_, t in sorted(info["loads"].items()))
        self._vi_title_text = (
            f"{self._design_title()}{self._parts_suffix()}  —  {p_w:.4g} W "
            f"({watts_to_dbm(p_w):.2f} dBm) into port {drive}; loads: {loads_txt}; "
            f"worst case over {vi_range_text(shown)}{off_txt}")
        self.vi_title.config(foreground="black", text=self._vi_title_text)
        # table
        tree = self.vi_tree
        keep = tree.selection()
        tree.delete(*tree.get_children())
        v_top = max(r["v_pk"] for r in rows)
        i_top = max(r["i_pk"] for r in rows)
        n = self._names()
        arm_txt = (n["s2"], n["s3"])
        pts = list(self.vi_points)
        self.vi_point_values = self._vi_eval(np.array(pts) * 1e6) if pts else None
        spans = [(a / 1e6, b / 1e6) for a, b in shown]
        # clicked points in the active region only; the others are kept for other views
        self.vi_active_points = [(f"P{j + 1}", fm, j) for j, fm in enumerate(pts)
                                 if vi_in_spans(fm, spans)]
        for k, r in enumerate(rows):
            tags = ["odd"] if k % 2 else []
            if r["v_pk"] >= v_top * (1 - 1e-9) or r["i_pk"] >= i_top * (1 - 1e-9):
                tags.append("top")
            tree.insert("", tk.END, iid=r["ref"], tags=tags, values=(
                r["ref"], f"{arm_txt[r['arm']]} {r['role']}",
                format_component("x_" + r["kind"], r["value"]),
                eng_text(r["v_pk"], "V"), eng_text(r["v_pk"] / math.sqrt(2), "V"),
                f"{r['f_v'] / 1e6:.5g}",
                eng_text(r["i_pk"], "A"), eng_text(r["i_pk"] / math.sqrt(2), "A"),
                f"{r['f_i'] / 1e6:.5g}",
                eng_text(r["p_loss"], "W") if r["p_loss"] > 0 else "—",
                f"{r['f_p'] / 1e6:.5g}" if r["p_loss"] > 0 else ""))
            for lab, fm, j in self.vi_active_points:   # clicked points, flagged in yellow
                vv, ii = self.vi_point_values["parts"][r["ref"]]
                av, ai = abs(vv[j]), abs(ii[j])
                pl = max(0.5 * float(np.real(vv[j] * np.conj(ii[j]))), 0.0) \
                    if part_q(r["value"]) else 0.0
                ft = f"{fm:.5g}"
                tree.insert("", tk.END, iid=f"{r['ref']}#{lab}", tags=("pt",), values=(
                    f"↳ {r['ref']}", f"{lab} (clicked)", "",
                    eng_text(av, "V"), eng_text(av / math.sqrt(2), "V"), ft,
                    eng_text(ai, "A"), eng_text(ai / math.sqrt(2), "A"), ft,
                    eng_text(pl, "W") if pl > 0 else "—", ft if pl > 0 else ""))
        sel = [i for i in keep if tree.exists(i)]
        if sel:
            tree.selection_set(sel)
        self.vi_sum_lbl.config(text=self._vi_summary_text())
        self.vi_plot()

    def _vi_summary_text(self):
        """Power into each load, input power and the largest port voltages."""
        lines = vi_port_lines(self.vi_data, self.vi_info["drive"], self.vi_info["loads"],
                              self._names())
        lines.append("Red rows: the part(s) with the highest voltage or current.")
        if self.vi_points:
            hidden = len(self.vi_points) - len(getattr(self, "vi_active_points", []))
            lines[-1] += "  Yellow rows (↳): clicked points." + (
                f" ({hidden} outside the active region not shown.)" if hidden else "")
        return "\n".join(lines)

    def vi_plot(self):
        if self.vi_win is None or self.vi_data is None:
            return
        names = list(dict.fromkeys(i.split("#")[0] for i in self.vi_tree.selection())) \
            or [r["ref"] for r in self.vi_rows]
        spans = [(a / 1e6, b / 1e6) for a, b in self.vi_shown]
        draw_vi(self.vi_fig, self.vi_plot_data, names,
                f"Voltage across and current through each part, port "
                f"{self.vi_info['drive']} driven, {vi_range_text(self.vi_shown)} "
                f"(dots = maximum)", self.vi_log_var.get(), self._band_lines(), spans,
                [(a / 1e6, b / 1e6) for a, b in self.vi_inactive], self.vi_rows,
                self.vi_ham_var.get())
        self._vi_markers(names)
        if self.vi_active_points and self.vi_point_values is not None:
            draw_vi_points(self.vi_fig, self.vi_active_points, self.vi_point_values, names)
        try:
            self.vi_fig.tight_layout()
        except Exception:
            pass
        self.vi_canvas.draw_idle()

    def _vi_eval(self, freqs_hz):
        """element_vi() at exact frequencies for the window's drive and loads."""
        info = self.vi_info
        f = np.atleast_1d(np.asarray(freqs_hz, dtype=float))
        return element_vi(self.lpf_els, self.hpf_els, f, info["r0"], info["drive"], info["p_w"],
                          {p: fn(f) for p, fn in info["fns"].items()})

    def _vi_markers(self, names):
        """Resolves the marker entries, draws them and fills the readout table."""
        self.vi_marker_items, self.vi_marker_values = [], {}
        try:
            items = resolve_vi_markers([v.get() for v in self.vi_marker_vars], self.vi_data,
                                       self._vi_eval)
        except ValueError as exc:
            self.vi_title.config(text=f"⚠ Marker: {exc}", foreground="#B00000")
            items = []
        else:
            if getattr(self, "_vi_title_text", None):
                self.vi_title.config(text=self._vi_title_text, foreground="black")
        for it in items:
            if it["f"] is not None:
                self.vi_marker_values[it["label"]] = self._vi_eval([it["f"] * 1e6])
        self.vi_marker_items = items
        f = self.vi_plot_data["freq"] / 1e6
        f_range = (float(np.nanmin(f)), float(np.nanmax(f)))
        draw_vi_markers(self.vi_fig, items, self.vi_marker_values, names, f_range,
                        [(a / 1e6, b / 1e6) for a, b in self.vi_shown])
        # readout: one row per marker, one column per plotted part ("V / I", peak values)
        tree = self.vi_mtable
        if not items:
            self.vi_mtable_frame.grid_remove()
            return
        spans = [(a / 1e6, b / 1e6) for a, b in self.vi_shown]
        cols = ["Marker", "Set by", "Freq (MHz)"] + list(names)
        tree.configure(columns=[f"c{k}" for k in range(len(cols))])
        for k, h in enumerate(cols):
            tree.heading(f"c{k}", text=h if k < 3 else f"{h}  V / I")
            w = {0: 56, 1: 120, 2: 92}.get(k, 118)
            tree.column(f"c{k}", width=w, minwidth=w, anchor="center", stretch=False)
        tree.delete(*tree.get_children())
        for it in items:
            k = int(it["label"][1:]) - 1
            if it["f"] is None:
                vals = [it["label"], it["desc"], it["note"]] + [""] * len(names)
            else:
                res = self.vi_marker_values[it["label"]]
                if vi_in_spans(it["f"], spans):
                    vals = ([it["label"], it["desc"], f"{it['f']:.4f}"]
                            + [vi_marker_cell(res, n) for n in names])
                else:                                  # line only: no values when inactive
                    vals = ([it["label"], it["desc"], f"{it['f']:.4f}"]
                            + ["inactive"] * len(names))
            tree.insert("", tk.END, values=vals, tags=(f"m{k}",))
        tree.configure(height=min(len(items), 3))      # scrolls beyond three markers
        self.vi_mtable_frame.grid(row=4, column=0, sticky="ew", pady=(2, 2))

    def _vi_click(self, event):
        """Left click on the plot adds a frequency point; right click removes the nearest."""
        if self.vi_data is None or event.inaxes is None or event.xdata is None:
            return
        if event.inaxes not in self.vi_fig.axes[:2] or getattr(event, "dblclick", False):
            return
        mode = getattr(self.vi_toolbar, "mode", "")
        if getattr(mode, "value", mode):            # zoom or pan active: leave it alone
            return
        if event.button == 1:
            k = self._vi_marker_at(event)            # on a marker line: drag the marker
            if k is not None:
                self._vi_mdrag = k
                self.vi_canvas.get_tk_widget().configure(cursor="sb_h_double_arrow")
                return
            if len(self.vi_points) >= VI_MAX_POINTS:
                self.vi_title.config(text=f"⚠ At most {VI_MAX_POINTS} points; clear some first.",
                                     foreground="#B00000")
                return
            fm = float(f"{event.xdata:.6g}")
            if fm <= 0:
                return
            if not vi_in_spans(fm, [(a / 1e6, b / 1e6) for a, b in self.vi_shown]):
                self.vi_title.config(text=f"⚠ {fm:g} MHz is in the inactive region; no point "
                                          "added.", foreground="#B00000")
                return
            self.vi_points.append(fm)
        elif event.button == 3 and self.vi_active_points:
            ax = event.inaxes
            px = [ax.transData.transform((fm, 0))[0] for _l, fm, _j in self.vi_active_points]
            k = int(np.argmin([abs(x - event.x) for x in px]))
            if abs(px[k] - event.x) > 40:            # pixels: nothing near the click
                return
            self.vi_points.pop(self.vi_active_points[k][2])
        else:
            return
        self._vi_fill()

    def _vi_range(self):
        f = self.vi_plot_data["freq"] / 1e6
        return float(np.nanmin(f)), float(np.nanmax(f))

    def _vi_marker_at(self, event):
        if (self.vi_data is None or event.x is None or len(self.vi_fig.axes) < 2
                or event.inaxes not in self.vi_fig.axes[:2]):
            return None
        mode = getattr(self.vi_toolbar, "mode", "")
        if getattr(mode, "value", mode):
            return None
        marks = [(it["label"], it["f"]) for it in getattr(self, "vi_marker_items", [])]
        return self._marker_near(event.inaxes, event, marks, *self._vi_range(),
                                 self.MARKER_GRAB_PX)

    def _vi_marker_motion(self, event):
        if self._vi_mdrag is None:
            near = self._vi_marker_at(event) is not None
            self.vi_canvas.get_tk_widget().configure(cursor="sb_h_double_arrow" if near else "")
            return
        ax = self.vi_fig.axes[0]
        f, dec = self._drag_freq(ax, event, *self._vi_range())
        self.vi_marker_vars[self._vi_mdrag].set(f"{f:.{dec}f}")
        if self._vi_mdrag_job is None:               # redraw at most every 40 ms
            self._vi_mdrag_job = self.after(40, self._vi_drag_draw)

    def _vi_drag_draw(self):
        self._vi_mdrag_job = None
        if self.vi_win is not None:
            self.vi_plot()                           # line, dots and readout follow the mouse

    def _vi_marker_release(self, event):
        if self._vi_mdrag is None:
            return
        f, dec = self._drag_freq(self.vi_fig.axes[0], event, *self._vi_range())
        self.vi_marker_vars[self._vi_mdrag].set(f"{f:.{dec}f}")
        self._vi_mdrag = None
        if self._vi_mdrag_job is not None:
            self.after_cancel(self._vi_mdrag_job)
            self._vi_mdrag_job = None
        self.vi_canvas.get_tk_widget().configure(cursor="")
        self.vi_plot()

    def _vi_clear_points(self):
        self.vi_points = []
        self.vi_point_values = None
        self._vi_fill()

    def _vi_clear_markers(self):
        for var in self.vi_marker_vars:
            var.set("")
        self.vi_plot()

    def _vi_markers_from_main(self):
        """Copies the main window's marker frequencies (levels resolved there) to M1–M6."""
        items = self._resolve_markers() if self.params else []
        for var, it in zip(self.vi_marker_vars, list(items) + [None] * MAX_MARKERS):
            var.set(f"{it['f']:.6g}" if it and it.get("f") is not None else "")
        self.vi_plot()

    def vi_marker_text(self, sep="\t"):
        """The marker readout as text (copy / CSV), or '' with no markers."""
        if not self.vi_marker_items:
            return ""
        tree = self.vi_mtable
        cols = [tree.heading(c, "text") for c in tree["columns"]]
        lines = [sep.join(cols)]
        for iid in tree.get_children():
            lines.append(sep.join(str(v) for v in tree.item(iid, "values")))
        return "\n".join(lines)

    def vi_table_text(self, sep="\t"):
        head = [self.VI_HEAD[c] for c, _ in self.VI_COLS]
        lines = [sep.join(head)]
        for iid in self.vi_tree.get_children():
            lines.append(sep.join(str(v) for v in self.vi_tree.item(iid, "values")))
        return "\n".join(lines)

    def vi_copy(self):
        if not self.vi_rows:
            return
        parts = [self.vi_title.cget("text"), self.vi_drive_lbl.cget("text").replace("\n", "; "),
                 self.vi_table_text(), self.vi_sum_lbl.cget("text")]
        if self.vi_marker_items:
            parts += ["", "Markers (peak V / I at the marker frequency; none in the inactive "
                          "region)",
                      self.vi_marker_text()]
        txt = "\n".join(parts)
        self.clipboard_clear()
        self.clipboard_append(txt)

    def vi_export(self):
        if not self.vi_rows:
            return
        path = filedialog.asksaveasfilename(
            parent=self.vi_win, defaultextension=".csv", filetypes=[("CSV", "*.csv")],
            initialfile=self._file_stem(f"_VI_port{self.vi_info['drive']}.csv"))
        if not path:
            return
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("# " + self.vi_title.cget("text") + "\n")
            fh.write("# " + self.vi_drive_lbl.cget("text").replace("\n", "; ") + "\n")
            for line in self.vi_sum_lbl.cget("text").splitlines():
                if not line.startswith("Red rows"):
                    fh.write("# " + line + "\n")
            info, names = self.vi_info, self._names()
            if len(info["ranges"]) == 2:                # every view, with a range column
                fh.write(f"# ranges: sweep = {vi_range_text([info['full']])}, both = "
                         f"{vi_range_text(info['ranges'])}, 1 = "
                         f"{vi_range_text(info['ranges'][:1])}, 2 = "
                         f"{vi_range_text(info['ranges'][1:])}\n")
                lines = []
                for key, lab in (("sweep", "sweep"), ("both", "both"), ("r1", "1"), ("r2", "2")):
                    lines += vi_csv_lines(self.vi_views[key]["rows"], names, lab,
                                          header=not lines)
                fh.write("\n".join(lines) + "\n")
            else:
                fh.write(f"# range: {vi_range_text(info['ranges'])}\n")
                fh.write("\n".join(vi_csv_lines(self.vi_rows, names)) + "\n")
            if self.vi_marker_items:              # marker readout: one row per marker and part
                fh.write("\nmarker,set_by,f_MHz,part,v_peak_V,i_peak_A\n")
                spans = [(a / 1e6, b / 1e6) for a, b in self.vi_shown]
                for it in self.vi_marker_items:
                    if it["f"] is None:
                        fh.write(f"{it['label']},{it['desc']},,,,\n")
                        continue
                    if not vi_in_spans(it["f"], spans):
                        fh.write(f"{it['label']},{it['desc']},{it['f']:.6g},inactive,,\n")
                        continue
                    res = self.vi_marker_values[it["label"]]
                    for ref, (vv, ii) in res["parts"].items():
                        fh.write(f"{it['label']},{it['desc']},{it['f']:.6g},{ref},"
                                 f"{abs(vv[0]):.6g},{abs(ii[0]):.6g}\n")
            if self.vi_active_points and self.vi_point_values is not None:   # clicked points
                fh.write("\npoint,f_MHz,part,v_peak_V,v_rms_V,i_peak_A,i_rms_A,p_loss_W\n")
                q_of = {r["ref"]: part_q(r["value"]) for r in self.vi_rows}
                for _lab, fm, j in self.vi_active_points:
                    for ref, (vv, ii) in self.vi_point_values["parts"].items():
                        av, ai = abs(vv[j]), abs(ii[j])
                        pl = max(0.5 * float(np.real(vv[j] * np.conj(ii[j]))), 0.0) \
                            if q_of.get(ref) else 0.0
                        fh.write(f"P{j + 1},{fm:.6g},{ref},{av:.6g},{av / math.sqrt(2):.6g},"
                                 f"{ai:.6g},{ai / math.sqrt(2):.6g},{pl:.6g}\n")

    # ------------------------------------------------------------ Monte Carlo
    MC_HINT = "Set the tolerances, then click Run."

    def _init_mc_state(self):
        self.mc_win = None
        self.mc_tol = {}                 # part ref -> tolerance in % (individual setting)
        self.mc_default_tol = 5.0        # tolerance in % for parts without one
        self.mc_iter_var = tk.StringVar(value="500")
        self.mc_dist_var = tk.StringVar(value="uniform")
        self.mc_seed_var = tk.StringVar(value="")
        self.mc_display_var = tk.StringVar(value="all")
        self.mc_spec_var = tk.StringVar(value="-20")
        self.mc_show = {k: tk.BooleanVar(value=k in ("thru", "S11")) for k, _, _ in MC_PANELS}
        self.mc_ham_var = tk.BooleanVar(value=False)
        self.mc_series_var = tk.StringVar(value="Exact")   # nominal series (Exact on open)
        self._mc_series_keep = False     # True after a configuration set it: keep on next open
        self.mc_data = None              # MonteCarloRun
        self.mc_sens = None              # mc_sensitivity() of the finished run
        self.mc_use_limits = tk.BooleanVar(value=True)   # test the limit lines in every trial
        self.mc_sens_view_var = tk.StringVar(value=MC_SENS_VIEWS[0][1])
        self.mc_sens_value_var = tk.StringVar(value=MC_SENS_VALUES[0][1])
        self.mc_running = False
        self.mc_after_id = None
        self.mc_target = 0
        self.mc_stopped = False
        self.mc_budget = 0.08
        self.mc_axes = {}

    def _mc_parts_mode(self):
        """Nominal part values of the Monte Carlo run: "exact", "E24", "E48" or "E96" (the
        Nominal column header of the part list; Exact each time the window opens)."""
        var = getattr(self, "mc_series_var", None)
        return PART_MODE_OF.get(var.get(), "exact") if var is not None else "exact"

    def _mc_els(self):
        """The Monte Carlo nominal parts: the exact design values (with their Q) rounded to the
        series chosen in the Monte Carlo window."""
        mode = self._mc_parts_mode()
        return (standardize_elements(self.lpf_exact_q, mode),
                standardize_elements(self.hpf_exact_q, mode))

    def _mc_suffix(self):
        mode = self._mc_parts_mode()
        return "" if mode == "exact" else f", {mode} parts"

    def _mc_series_menu(self, event=None):
        """Drop-down under the Nominal header: the series of the Monte Carlo nominal values."""
        tree = self.mc_tree
        x0 = sum(int(tree.column(c, "width")) for c in ("ref", "part"))
        menu = tk.Menu(tree, tearoff=0)
        for label in PART_CHOICES:
            menu.add_radiobutton(label=label, value=label, variable=self.mc_series_var,
                                 command=self._mc_series_changed)
        menu.tk_popup(tree.winfo_rootx() + x0, tree.winfo_rooty() + 22)

    def _mc_series_changed(self):
        self.mc_tree.heading("value", text=f"{self.mc_series_var.get()} ▾")
        self._mc_follow_series()
        self._mc_design_changed()

    def _mc_follow_series(self, refresh=True):
        """The common Monte Carlo tolerance follows the nominal series (E24 5 %, E48 2 %,
        E96 1 %, Exact 5 %). Individual part settings are kept."""
        tol = SERIES_TOL_PCT.get(self._mc_parts_mode())
        if tol is None or tol == self.mc_default_tol:
            return
        self.mc_default_tol = tol
        self.mc_tol = {k: v for k, v in self.mc_tol.items() if v != tol}
        if refresh and self.mc_win is not None:
            self.mc_tol_entry_var.set(f"{tol:g}")
            self._mc_refresh_parts()

    def mc_tol_of(self, ref):
        return self.mc_tol.get(ref, self.mc_default_tol)

    def open_mc_window(self):
        """Monte Carlo window: part tolerances, run settings, its own plot and statistics."""
        if self.params is None:
            messagebox.showinfo("Monte Carlo", "Calculate a design first.")
            return
        if self.mc_win is not None:
            self.mc_win.lift()
            return
        win = tk.Toplevel(self)
        win.title("Monte Carlo tolerance analysis")
        win.geometry("1240x780+40+30")
        win.protocol("WM_DELETE_WINDOW", self.close_mc_window)
        self.mc_win = win
        win.columnconfigure(1, weight=1)
        win.rowconfigure(0, weight=1)
        left = ttk.Frame(win, padding=8)
        left.grid(row=0, column=0, sticky="nsew")
        left.rowconfigure(0, weight=1)
        right = ttk.Frame(win, padding=(0, 8, 8, 8))
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=1)

        # ---- part tolerances
        tf = ttk.LabelFrame(left, text="Part tolerances", padding=6)
        tf.grid(row=0, column=0, sticky="nsew")
        tf.rowconfigure(0, weight=1)
        cols = ("ref", "part", "value", "tol")
        tree = ttk.Treeview(tf, columns=cols, show="headings", height=10, selectmode="extended")
        if not self._mc_series_keep:             # Exact each time the window opens ...
            self.mc_series_var.set("Exact")
            self._mc_follow_series(refresh=False)
        self._mc_series_keep = False             # ... unless a configuration just set it
        for c, w, t in zip(cols, (44, 70, 100, 50),
                           ("Ref", "Part", f"{self.mc_series_var.get()} ▾", "± %")):
            tree.heading(c, text=t)
            tree.column(c, width=w, anchor="center")
        tree.heading("value", command=self._mc_series_menu)
        tree.tag_configure("own", foreground="#1040a0")
        sb = ttk.Scrollbar(tf, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        tree.grid(row=0, column=0, sticky="nsew")
        sb.grid(row=0, column=1, sticky="ns")
        tree.bind("<Double-1>", self._mc_on_tree_double)
        self.mc_tree = tree
        er = ttk.Frame(tf)
        er.grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 2))
        ttk.Label(er, text="Tolerance ± %:").pack(side=tk.LEFT)
        self.mc_tol_entry_var = tk.StringVar(value=f"{self.mc_default_tol:g}")
        self.mc_tol_entry = ttk.Entry(er, textvariable=self.mc_tol_entry_var, width=7)
        self.mc_tol_entry.pack(side=tk.LEFT, padx=4)
        self.mc_tol_entry.bind("<Return>", lambda e: self._mc_set_tol("selected"))
        br = ttk.Frame(tf)
        br.grid(row=2, column=0, columnspan=2, sticky="w")
        for i, (txt, which) in enumerate((("Apply to selected", "selected"),
                                          ("Apply to all parts", "all"),
                                          ("Apply to all L", "L"), ("Apply to all C", "C"))):
            ttk.Button(br, text=txt, command=lambda w=which: self._mc_set_tol(w)).grid(
                row=i // 2, column=i % 2, padx=2, pady=2, sticky="ew")
        ttk.Label(tf, text="Double-click a part to edit it; Ctrl/Shift-click\n"
                           "selects several. Blue = individual setting.",
                  foreground="gray", justify=tk.LEFT).grid(row=3, column=0, columnspan=2,
                                                           sticky="w", pady=(4, 0))

        # ---- run settings
        rf = ttk.LabelFrame(left, text="Run", padding=6)
        rf.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        ttk.Label(rf, text="Iterations:").grid(row=0, column=0, sticky="w")
        ttk.Entry(rf, textvariable=self.mc_iter_var, width=7).grid(row=0, column=1, sticky="w", padx=4)
        ttk.Label(rf, text="Seed:").grid(row=0, column=2, sticky="e")
        ttk.Entry(rf, textvariable=self.mc_seed_var, width=8).grid(row=0, column=3, sticky="w", padx=4)
        ttk.Label(rf, text="Distribution:").grid(row=1, column=0, sticky="w", pady=(4, 0))
        for i, (key, txt) in enumerate(MC_DISTRIBUTIONS):
            ttk.Radiobutton(rf, text=txt, variable=self.mc_dist_var, value=key).grid(
                row=1 + i, column=1, columnspan=3, sticky="w", pady=(4 if i == 0 else 0, 0))
        ttk.Label(rf, text="Show:").grid(row=3, column=0, sticky="w", pady=(4, 0))
        shf = ttk.Frame(rf)
        shf.grid(row=3, column=1, columnspan=3, sticky="w", pady=(4, 0))
        for key, txt in (("thru", "S21/S31"), ("S11", "S11"), ("S23", "S23")):
            ttk.Checkbutton(shf, text=txt, variable=self.mc_show[key],
                            command=self._mc_redraw).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Checkbutton(shf, text="Band zones", variable=self.mc_ham_var,
                        command=self._mc_redraw).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Button(shf, text="…", width=2, command=self.open_band_editor).pack(
            side=tk.LEFT, padx=(2, 0))
        ttk.Label(rf, text="Display:").grid(row=4, column=0, sticky="w", pady=(4, 0))
        dff = ttk.Frame(rf)
        dff.grid(row=4, column=1, columnspan=3, sticky="w", pady=(4, 0))
        for key, txt in (("all", "All curves"), ("extremes", "Extremes"),
                         ("sens", "Sensitivity")):
            ttk.Radiobutton(dff, text=txt, variable=self.mc_display_var, value=key,
                            command=self._mc_redraw).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Label(rf, text="Yield spec:").grid(row=5, column=0, sticky="w", pady=(4, 0))
        spf = ttk.Frame(rf)
        spf.grid(row=5, column=1, columnspan=3, sticky="w", pady=(4, 0))
        ttk.Label(spf, text="worst S11 ≤").pack(side=tk.LEFT)
        ent = ttk.Entry(spf, textvariable=self.mc_spec_var, width=6)
        ent.pack(side=tk.LEFT, padx=4)
        ent.bind("<Return>", lambda e: self._mc_show_stats())
        ttk.Label(spf, text="dB (blank = off)").pack(side=tk.LEFT)
        ttk.Label(rf, text="Sensitivity:").grid(row=6, column=0, sticky="w", pady=(4, 0))
        sef = ttk.Frame(rf)
        sef.grid(row=6, column=1, columnspan=3, sticky="w", pady=(4, 0))
        self.mc_view_boxes = []
        views = mc_sens_views(self._mc_mode())
        if self.mc_sens_view_var.get() not in [v[1] for v in views]:
            self.mc_sens_view_var.set(views[0][1])
        for var, choices, width in ((self.mc_sens_view_var, views, 19),
                                    (self.mc_sens_value_var, MC_SENS_VALUES, 15)):
            cb = ttk.Combobox(sef, textvariable=var, state="readonly", width=width,
                              values=[c[1] for c in choices])
            cb.pack(side=tk.LEFT, padx=(0, 4))
            cb.bind("<<ComboboxSelected>>", lambda e: self._mc_show_sensitivity_plot())
            self.mc_view_boxes.append(cb)
        ttk.Label(rf, text="Limit lines:").grid(row=7, column=0, sticky="w", pady=(4, 0))
        self.mc_lim_check = ttk.Checkbutton(rf, variable=self.mc_use_limits,
                                            command=self._mc_limits_label)
        self.mc_lim_check.grid(row=7, column=1, columnspan=3, sticky="w", pady=(4, 0))
        self._mc_limits_label()
        bf = ttk.Frame(rf)
        bf.grid(row=8, column=0, columnspan=4, sticky="w", pady=(8, 0))
        self.mc_run_btn = ttk.Button(bf, text="Run", command=self._mc_run)
        self.mc_run_btn.pack(side=tk.LEFT)
        self.mc_stop_btn = ttk.Button(bf, text="Stop", command=self._mc_stop, state="disabled")
        self.mc_stop_btn.pack(side=tk.LEFT, padx=4)
        ttk.Button(bf, text="Clear", command=self._mc_design_changed).pack(side=tk.LEFT)
        ttk.Button(bf, text="Close", command=self.close_mc_window).pack(side=tk.LEFT, padx=4)
        self.mc_status = ttk.Label(left, text="", foreground="#1040a0", wraplength=300,
                                   justify=tk.LEFT)
        self.mc_status.grid(row=2, column=0, sticky="w", pady=(6, 0))

        # ---- plot and statistics
        self.mc_fig = Figure(figsize=(8, 5), dpi=100)
        self.mc_canvas = FigureCanvasTkAgg(self.mc_fig, master=right)
        self.mc_canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        tbf = ttk.Frame(right)
        tbf.grid(row=1, column=0, sticky="w")
        self.mc_toolbar = NavigationToolbar2Tk(self.mc_canvas, tbf)
        self.mc_toolbar.update()
        self._mc_mdrag = None
        self._mc_mdrag_job = None
        self.mc_canvas.mpl_connect("button_press_event", self._mc_marker_press)
        self.mc_canvas.mpl_connect("motion_notify_event", self._mc_marker_motion)
        self.mc_canvas.mpl_connect("button_release_event", self._mc_marker_release)
        self.mc_text_tabs = ttk.Notebook(right)
        self.mc_text_tabs.grid(row=2, column=0, sticky="ew", pady=(4, 0))
        boxes = []
        for title in ("Statistics", "Component sensitivity"):
            stf = ttk.Frame(self.mc_text_tabs)
            stf.columnconfigure(0, weight=1)
            self.mc_text_tabs.add(stf, text=f"  {title}  ")
            txt = tk.Text(stf, height=11, wrap="none", font=(self._mono_family(), 9),
                          relief="solid", borderwidth=1)
            txt.grid(row=0, column=0, sticky="ew")
            ss = ttk.Scrollbar(stf, orient=tk.VERTICAL, command=txt.yview)
            ss.grid(row=0, column=1, sticky="ns")
            hs = ttk.Scrollbar(stf, orient=tk.HORIZONTAL, command=txt.xview)
            hs.grid(row=1, column=0, sticky="ew")
            txt.configure(yscrollcommand=ss.set, xscrollcommand=hs.set, state="disabled")
            boxes.append(txt)
        self.mc_stats, self.mc_sens_text = boxes
        ttk.Button(right, text="Copy table", command=self._mc_copy_stats).grid(
            row=3, column=0, sticky="w", pady=(4, 0))
        self.mc_canvas.mpl_connect("resize_event", lambda e: self._mc_layout())
        self._mc_design_changed()

    def _mono_family(self):
        """An installed fixed-width font, so the statistics table lines up."""
        from tkinter import font as tkfont
        have = set(tkfont.families(self))
        for fam in ("Consolas", "Menlo", "DejaVu Sans Mono", "Liberation Mono", "Courier New",
                    "Courier"):
            if fam in have:
                return fam
        return "TkFixedFont"

    def close_mc_window(self):
        self._mc_stop(finish=False)
        if self.mc_win is not None:
            self.mc_win.destroy()
        self.mc_win = None
        self.mc_data = None

    def _mc_refresh_parts(self):
        if self.mc_win is None:
            return
        tree = self.mc_tree
        keep = tree.selection()
        tree.delete(*tree.get_children())
        mode = self._mc_parts_mode()
        for ref, kind, desc, val in mc_parts(*self._mc_els()):
            tree.insert("", tk.END, iid=ref, values=(
                ref, desc, format_component("x_" + kind, val, series=mode),
                f"{self.mc_tol_of(ref):g}"),
                tags=("own",) if ref in self.mc_tol else ())
        keep = [k for k in keep if tree.exists(k)]
        if keep:
            tree.selection_set(keep)

    def _mc_on_tree_double(self, event):
        iid = self.mc_tree.identify_row(event.y)
        if not iid:
            return
        self.mc_tree.selection_set(iid)
        self.mc_tol_entry_var.set(f"{self.mc_tol_of(iid):g}")
        self.mc_tol_entry.focus_set()
        self.mc_tol_entry.select_range(0, tk.END)

    def _mc_set_tol(self, which):
        try:
            tol = float(self.mc_tol_entry_var.get())
            if not 0 <= tol < 100:
                raise ValueError
        except ValueError:
            messagebox.showerror("Monte Carlo", "Tolerance must be a number from 0 to 99 (%).",
                                 parent=self.mc_win)
            return
        if which == "all":
            self.mc_tol.clear()
            self.mc_default_tol = tol
        elif which == "selected":
            sel = self.mc_tree.selection()
            if not sel:
                self.mc_status.config(text="Select one or more parts first.")
                return
            for ref in sel:
                self.mc_tol[ref] = tol
        else:
            for ref, kind, _, _ in mc_parts(*self._mc_els()):
                if kind == which:
                    self.mc_tol[ref] = tol
        # drop individual settings equal to the default
        self.mc_tol = {k: v for k, v in self.mc_tol.items() if v != self.mc_default_tol}
        self._mc_refresh_parts()

    def _mc_new_run(self, seed=None):
        p = self.params
        lpf, hpf = self._mc_els()
        parts = mc_parts(lpf, hpf)
        markers = [it for it in self._marker_items if it.get("f") is not None]
        limits = self._valid_limits() if self.mc_use_limits.get() else []
        return MonteCarloRun(lpf, hpf, p["r0"], self.freqs,
                             [self.mc_tol_of(ref) for ref, _, _, _ in parts],
                             self.mc_dist_var.get(), seed, p["fc_mhz"],
                             [it["f"] for it in markers], [it["label"] for it in markers],
                             limits, band=p.get("band"))

    def _mc_design_changed(self):
        """After every analysis while the window is open: new nominal, old trials dropped."""
        if self.mc_win is None or self.params is None:
            return
        self._mc_stop(finish=False)
        self.mc_data = self._mc_new_run()
        self.mc_stopped = False
        self._mc_refresh_parts()
        parts = self._mc_parts_mode()
        self.mc_status.config(text=f"Nominal: {'exact' if parts == 'exact' else parts} part "
                                   f"values. {self.MC_HINT}")
        self._mc_set_stats("")
        self._mc_redraw()

    def _mc_stop(self, finish=True):
        if self.mc_after_id is not None:
            try:
                self.after_cancel(self.mc_after_id)
            except Exception:
                pass
            self.mc_after_id = None
        was_running = self.mc_running
        self.mc_running = False
        if self.mc_win is not None:
            self.mc_run_btn.config(state="normal")
            self.mc_stop_btn.config(state="disabled")
        if finish and was_running and self.mc_data is not None:
            self.mc_stopped = True
            self._mc_finish()

    def _mc_run(self):
        if self.mc_running or self.params is None:
            return
        try:
            n = int(float(self.mc_iter_var.get()))
            if not 1 <= n <= MC_MAX_ITERATIONS:
                raise ValueError
        except ValueError:
            messagebox.showerror("Monte Carlo", f"Iterations must be 1 to {MC_MAX_ITERATIONS}.",
                                 parent=self.mc_win)
            return
        if n * len(self.freqs) > MC_MAX_STORED:
            messagebox.showerror(
                "Monte Carlo", f"{n} iterations × {len(self.freqs)} sweep points is too much to "
                f"keep for plotting (limit {MC_MAX_STORED:,}). Use fewer points or iterations.",
                parent=self.mc_win)
            return
        seed_txt = self.mc_seed_var.get().strip()
        try:
            seed = int(seed_txt) if seed_txt else None
        except ValueError:
            messagebox.showerror("Monte Carlo", "Seed must be a whole number (or blank).",
                                 parent=self.mc_win)
            return
        try:
            self.mc_data = self._mc_new_run(seed)
        except ValueError as exc:
            messagebox.showerror("Monte Carlo", str(exc), parent=self.mc_win)
            return
        self.mc_target = n
        self.mc_stopped = False
        self.mc_running = True
        self.mc_budget = 0.08
        self.mc_run_btn.config(state="disabled")
        self.mc_stop_btn.config(state="normal")
        self._mc_set_stats("")
        self._mc_redraw()
        self.mc_after_id = self.after(1, self._mc_step)

    def _mc_step(self):
        """Runs a batch of trials, draws them, then yields to the GUI. The batch time follows
        the drawing time, so the run never stalls on redraws."""
        self.mc_after_id = None
        d = self.mc_data
        if not self.mc_running or d is None:
            return
        t_end = time.perf_counter() + self.mc_budget
        first = d.n
        while d.n < self.mc_target and time.perf_counter() < t_end:
            d.run(1)
        t_draw = time.perf_counter()
        self._mc_add_curves(first, d.n)
        self.mc_budget = min(1.0, max(0.08, 2.0 * (time.perf_counter() - t_draw)))
        self.mc_status.config(text=f"Running: {d.n} / {self.mc_target}")
        if d.n >= self.mc_target:
            self.mc_running = False
            self.mc_run_btn.config(state="normal")
            self.mc_stop_btn.config(state="disabled")
            self._mc_finish()
        else:
            self.mc_after_id = self.after(5, self._mc_step)

    def _mc_finish(self):
        d = self.mc_data
        dist = dict(MC_DISTRIBUTIONS)[d.dist]
        self.mc_status.config(text=(f"Stopped after {d.n} of {self.mc_target} iterations"
                                    if self.mc_stopped else f"Finished: {d.n} iterations")
                              + f", {dist}.")
        self._mc_show_stats()
        self._mc_redraw()

    def _mc_spec(self):
        txt = self.mc_spec_var.get().strip()
        if not txt:
            return None
        try:
            return float(txt)
        except ValueError:
            self.mc_status.config(text="The yield spec must be a level in dB, or blank.")
            return None

    def _mc_show_stats(self):
        if self.mc_data is not None and self.mc_data.n:
            d = self.mc_data
            self.mc_sens = mc_sensitivity(d)
            sens_text = (mc_sensitivity_text(self.mc_sens) if self.mc_sens else
                         f"Sensitivities need at least {len(d.parts) + MC_SENS_MIN_EXTRA} trials "
                         f"(the number of parts + {MC_SENS_MIN_EXTRA}); this run has {d.n}.")
            self._mc_set_stats(d.statistics(self._mc_spec()), sens_text)

    def _mc_set_stats(self, text, sens_text=None):
        """Fills the Statistics box; the sensitivity box gets sens_text (cleared if None)."""
        if self.mc_win is None:
            return
        if not text:
            self.mc_sens = None
        for box, t in ((self.mc_stats, text), (self.mc_sens_text, sens_text or "")):
            box.configure(state="normal")
            box.delete("1.0", tk.END)
            box.insert("1.0", t)
            box.configure(state="disabled")

    def _mc_copy_stats(self):
        sens_tab = self.mc_text_tabs.index(self.mc_text_tabs.select()) == 1
        box = self.mc_sens_text if sens_tab else self.mc_stats
        text = box.get("1.0", tk.END).strip()
        if text:
            self.clipboard_clear()
            self.clipboard_append(text)
            self.mc_status.config(text=("Sensitivity table" if sens_tab else "Statistics")
                                       + " copied to the clipboard.")

    def _mc_floor(self):
        try:
            return float(self.var_floor.get())
        except ValueError:
            return -60.0

    # ------------------------------------- dragging the (main window's) markers on the MC plot
    def _mc_marker_at(self, event):
        if (self.mc_data is None or self.mc_running or not self.mc_axes or event.x is None
                or event.inaxes not in self.mc_axes.values()):
            return None
        mode = getattr(self.mc_toolbar, "mode", "")
        if getattr(mode, "value", mode):
            return None
        marks = [(m["label"], m["f"]) for m in mc_marker_list(getattr(self, "_marker_items", []))]
        f = self.mc_data.f
        return self._marker_near(event.inaxes, event, marks, float(f[0]), float(f[-1]),
                                 self.MARKER_GRAB_PX)

    def _mc_marker_press(self, event):
        if event.button != 1 or getattr(event, "dblclick", False):
            return
        k = self._mc_marker_at(event)
        if k is not None:
            self._mc_mdrag = (k, event.inaxes)
            self.mc_canvas.get_tk_widget().configure(cursor="sb_h_double_arrow")

    def _mc_marker_motion(self, event):
        if self._mc_mdrag is None:
            near = self._mc_marker_at(event) is not None
            self.mc_canvas.get_tk_widget().configure(cursor="sb_h_double_arrow" if near else "")
            return
        k, ax = self._mc_mdrag
        f, dec = self._drag_freq(ax, event, float(self.mc_data.f[0]), float(self.mc_data.f[-1]))
        gid = f"marker:M{k + 1}"
        for a in self.mc_fig.axes:                    # move only the marker's line and label
            for art in list(a.lines) + list(a.texts):
                if art.get_gid() == gid:
                    if hasattr(art, "xy"):
                        art.xy = (f, art.xy[1])
                    else:
                        art.set_xdata([f, f])
        self._mc_drag_f = (f, dec)
        if self._mc_mdrag_job is None:
            self._mc_mdrag_job = self.after(40, self._mc_drag_draw)

    def _mc_drag_draw(self):
        self._mc_mdrag_job = None
        if self.mc_win is not None:
            self.mc_canvas.draw_idle()

    def _mc_marker_release(self, event):
        if self._mc_mdrag is None:
            return
        k, ax = self._mc_mdrag
        self._mc_mdrag = None
        if self._mc_mdrag_job is not None:
            self.after_cancel(self._mc_mdrag_job)
            self._mc_mdrag_job = None
        f, dec = self._drag_freq(ax, event, float(self.mc_data.f[0]), float(self.mc_data.f[-1]))
        self.mc_canvas.get_tk_widget().configure(cursor="")
        self.marker_vars[k].set(f"{f:.{dec}f}")       # the main window's marker
        self._update_markers()                        # Response, Group delay, Smith, MC

    def _mc_redraw(self):
        if self.mc_win is None or self.mc_data is None:
            return
        panels = [k for k, _, _ in MC_PANELS if self.mc_show[k].get()] or ["thru"]
        extremes = (self.mc_display_var.get() == "extremes" and not self.mc_running
                    and self.mc_data.n > 0)
        title = f"{self._design_title()}{self._mc_suffix()} — Monte Carlo"
        if self.mc_display_var.get() == "sens" and not self.mc_running:
            views = mc_sens_views("bpbp" if getattr(self.mc_data, "kind", "") == "bpbp"
                                  else bool(getattr(self.mc_data, "band", None)))
            keys = next((c[2] for c in views if c[1] == self.mc_sens_view_var.get()),
                        views[0][2])
            value = next(c[0] for c in MC_SENS_VALUES if c[1] == self.mc_sens_value_var.get())
            mc_draw_sensitivity(self.mc_fig, getattr(self, "mc_sens", None),
                                f"{self._design_title()}{self._mc_suffix()}", keys, value)
            self.mc_axes = {}
            if getattr(self, "mc_sens", None):
                self.mc_text_tabs.select(1)
            self._mc_layout()
            return
        self._resolve_markers()                  # the main window's current markers
        self.mc_axes = mc_draw(self.mc_fig, self.mc_data, panels, extremes, self._mc_floor(),
                               MC_MAX_DRAWN, title, mc_marker_list(self._marker_items),
                               self.mc_ham_var.get())
        self._mc_layout()

    def _mc_limits_label(self):
        """Checkbox text: how many limit lines a run would test."""
        if self.mc_win is None:
            return
        n = sum(1 for l in self._valid_limits() if l.get("show", True))
        self.mc_lim_check.config(
            text=(f"test the {n} shown limit line{'s' if n != 1 else ''} in every trial" if n
                  else "none defined (Limit lines… on the Response tab)"),
            state="normal" if n else "disabled")

    def _mc_show_sensitivity_plot(self):
        """Choosing what the sensitivity bars show also switches the plot to them."""
        self.mc_display_var.set("sens")
        self._mc_redraw()

    def _mc_add_curves(self, first, last):
        """Adds trials first..last-1 to the plot while running."""
        last = min(last, MC_MAX_DRAWN)
        if self.mc_win is None or last <= first:
            return
        d = self.mc_data
        for key, ax in self.mc_axes.items():
            for tr in next(p for p in MC_PANELS if p[0] == key)[2]:
                mc_add_collection(ax, d.f, d.runs[tr][first:last], MC_TRACES[tr][2])
        self.mc_canvas.draw()

    def _mc_layout(self):
        if self.mc_win is None:
            return
        try:
            self.mc_fig.tight_layout(rect=(0, 0.03, 1, 1) if self.mc_display_var.get() == "sens"
                                     else None)
        except Exception:
            pass
        self.mc_canvas.draw_idle()

    def _fill_table(self, tree, elements, refs, g_vals=None):
        tree.delete(*tree.get_children())
        rows = []
        for (el, val), g, ref_list in zip(elements, g_vals if g_vals is not None else self.g_vals,
                                          refs):
            if is_pair(el):            # an L-C pair: one row for its L, one for its C
                role = PART_ROLE[el]
                if el == "shunt_LC" and self.params.get("kind") == "duplexer":
                    role = "shunt"      # duplexer: a shunt series resonator, not a trap
                gl, gc = (g[0], g[1]) if isinstance(g, (tuple, list)) else (g, g)
                parts = ((f"{role} L", "x_L", val[0], gl), (f"{role} C", "x_C", val[1], gc))
            else:
                parts = ((el.replace("_", " "), el, val, g),)
            for ref, (label, kind, v_si, gv) in zip(ref_list, parts):
                fixed = part_fixed(v_si)
                rows.append(((ref, label, format_component(kind, v_si, precise=True)
                              + (" ✎" if fixed else ""),
                              *(format_component(kind, v_si, series=ser)
                                for ser in ("E24", "E48", "E96")),
                              f"{gv:.4f}", self._q_text(ref)), fixed))
        tree.configure(height=min(max(len(rows), 3), 10))
        tree.tag_configure("set", foreground="#1040a0")
        for r, fixed in rows:
            tree.insert("", tk.END, values=r, tags=("set",) if fixed else ())

    def _plot(self):
        if self.params is None:
            return
        ax = self.ax
        ax.clear()
        f = self.freqs
        db = lambda i, j: 20 * np.log10(np.abs(self.s[:, i, j]) + 1e-15)
        n = ARM_NAMES[self.params.get("kind", "diplexer")]
        traces = ((self.var_s21, 1, 0, f"S21 {n['s2']}", "#1f77b4"),
                  (self.var_s31, 2, 0, f"S31 {n['s3']}", "#d62728"),
                  (self.var_s11, 0, 0, "S11 common", "#2ca02c"),
                  (self.var_s23, 1, 2, "S23 isolation", "#9467bd"))
        parts = self._parts()
        db_exact = lambda i, j: 20 * np.log10(np.abs(self.s_exact[:, i, j]) + 1e-15)
        shown_exact = False
        for var, i, j, label, color in traces:
            if var.get():
                ax.plot(f, db(i, j), label=label, color=color, linewidth=1.6)
                if parts != "exact" and self.var_show_exact.get():
                    ax.plot(f, db_exact(i, j), color=color, linewidth=1.0, linestyle="--",
                            alpha=0.55)
                    shown_exact = True
        if shown_exact:   # one neutral legend entry for all the dashed exact traces
            ax.plot([], [], color="#777", linewidth=1.0, linestyle="--",
                    label="Exact values (dashed)")

        p = self.params
        for fx in self._band_lines():
            ax.axvline(fx, color="#888", linestyle="--", linewidth=1)
        ax.axhline(-3, color="#bbb", linestyle=":", linewidth=1)
        try:
            floor = float(self.var_floor.get())
        except ValueError:
            floor = -60
        ax.set_ylim(min(floor, -5), 2)
        ax.set_xlim(f[0], f[-1])
        ax.set_xlabel("Frequency (MHz)")
        ax.set_ylabel("dB")
        ax.set_title(f"{self._design_title()}, {p['r0']:g} Ω{self._parts_suffix()}")
        ax.grid(True, alpha=0.3)
        if self.var_ham.get():
            draw_ham_bands(ax)
        limits = self._plot_limits()
        self.resp_limit_results = draw_limit_lines(ax, limits, f, self.s, self.gd, "response")
        if any(not l.get_label().startswith("_") for l in ax.lines):
            # with limit lines drawn, let matplotlib keep the legend clear of them
            ax.legend(loc="best" if self.resp_limit_results else "lower right", fontsize=9)

        # Markers: line + label, a dot on every visible trace, and the readout table
        markers = self._current_markers()
        info = {it["label"]: it for it in self._marker_items}
        rows = []
        to_db = lambda z: 20 * np.log10(max(abs(z), 1e-30))
        for label, color, fm, sm in markers:
            k = int(label[1:]) - 1
            inside = f[0] <= fm <= f[-1]
            spec = info[label]["spec"]
            if spec["kind"] == "level":
                ax.axhline(spec["level"], color=color, linestyle=":", linewidth=1.0, zorder=1)
            if inside:
                ax.axvline(fm, color=color, linestyle=":", linewidth=1.2, zorder=1)
                ax.annotate(label, (fm, 1.0), xycoords=("data", "axes fraction"),
                            xytext=(0, -3), textcoords="offset points", ha="center", va="top",
                            fontsize=8, fontweight="bold", color=color, zorder=7,
                            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=color, lw=0.8))
                for var, i, j, _lab, tcol in traces:
                    if var.get():
                        ax.plot(fm, to_db(sm[i, j]), "o", ms=6, mfc=tcol, mec=color,
                                mew=1.6, zorder=6)
            rows.append(((label, info[label]["desc"], f"{fm:.4f}" + ("" if inside else " *"),
                          db_text(sm[1, 0]), db_text(sm[2, 0]),
                          db_text(sm[0, 0]), db_text(sm[1, 2])), k))
        for it in self._marker_items:          # level markers that found no crossing
            if it["f"] is None:
                rows.append(((it["label"], it["desc"], it["note"], "", "", "", ""),
                             int(it["label"][1:]) - 1))
        rows.sort(key=lambda r: r[1])
        self._show_marker_table(self.resp_marker_tree, rows)
        self.fig.tight_layout()
        self.canvas.draw_idle()

    def _gd_traces(self):
        return [n for n, v in self.gd_vars.items() if v.get()]

    def _gd_ylim(self):
        out = []
        for var in (self.var_gd_min, self.var_gd_max):
            try:
                out.append(float(var.get()))
            except ValueError:
                out.append(None)
        return tuple(out)

    def _gd_args(self):
        """Everything draw_group_delay() needs for the current design and settings."""
        p = self.params
        markers = self._current_markers()
        freqs = [fm for _l, _c, fm, _s in markers]
        mgd = marker_group_delays(self.lpf_els, self.hpf_els, p["r0"], freqs)
        exact = (self.gd_exact if self._parts() != "exact" and self.var_show_exact.get()
                 else None)
        title = f"{self._design_title()}, {p['r0']:g} Ω{self._parts_suffix()} — group delay"
        return dict(freqs_mhz=self.freqs, s=self.s, gd_ns=self.gd, traces=self._gd_traces(),
                    fc_mhz=self._band_lines(), title=title, markers=markers, marker_gd=mgd,
                    ylim=self._gd_ylim(), gd_exact=exact, limits=self._plot_limits(),
                    names=ARM_NAMES[p.get("kind", "diplexer")])

    def _plot_gd(self):
        if self.params is None:
            return
        args = self._gd_args()
        self.gd_limit_results = draw_group_delay(self.gd_ax, **args)
        info = {it["label"]: it for it in self._marker_items}
        f0, f1 = self.freqs[0], self.freqs[-1]
        rows = []
        for (label, _c, fm, _sm), tm in zip(args["markers"], args["marker_gd"]):
            rows.append(((label, info[label]["desc"], f"{fm:.4f}" + ("" if f0 <= fm <= f1 else " *"))
                         + tuple(ns_text(tm[i, j]) for i, j, _c2, _l in GD_TRACES.values()),
                         int(label[1:]) - 1))
        for it in self._marker_items:          # level markers that found no crossing
            if it["f"] is None:
                rows.append(((it["label"], it["desc"], it["note"]) + ("",) * len(GD_TRACES),
                             int(it["label"][1:]) - 1))
        rows.sort(key=lambda r: r[1])
        self._show_marker_table(self.gd_marker_tree, rows)
        self.gd_fig.tight_layout()
        self.gd_canvas.draw_idle()

    def save_gd_plot(self):
        self.calculate()
        if self.params is None:
            return
        p = self.params
        path = filedialog.asksaveasfilename(
            title="Save group delay plot", defaultextension=".png",
            initialfile=self._file_stem("_delay.png"),
            filetypes=[("PNG image", "*.png"), ("SVG vector", "*.svg"),
                       ("PDF", "*.pdf"), ("All files", "*.*")])
        if not path:
            return
        try:
            save_group_delay_plot(path, **self._gd_args())
        except Exception as exc:
            messagebox.showerror("Save failed", str(exc))
            return
        self.status.config(text=f"Saved {os.path.basename(path)}", foreground="#1a7f37")

    def _design_title(self, ascii_only=False):
        p = self.params
        if p.get("kind") == "bpbp":
            dash = "-" if ascii_only else "–"
            parts = []
            for (o, r, rp), (a, b) in zip(p["specs"], (p["band"][:2], p["band"][2:])):
                spec = f" {rp:g} dB" if r == "chebyshev" else ""
                parts.append(f"{r.title()}{spec} n={o}, {a:g}{dash}{b:g}")
            return "BP / BP: " + " | ".join(parts) + " MHz"
        title = f"{p['order']}-order {p['response'].title()}"
        if p["response"] == "chebyshev":
            title += f" {p['ripple']:g} dB"
        elif p["response"] == "elliptic":
            title += f" {p['ripple']:g}/{p['stop']:g} dB"
        band = p.get("band")
        if p["response"] in ("chebyshev", "elliptic") and p["cross"] == "ripple_edge":
            title += (" (ripple edges at f1, f2)" if band else
                      " (ripple edges at the cutoffs)" if p.get("split") else
                      " (ripple edge at fc)")
        if band:
            dash = "-" if ascii_only else "–"
            return f"{title} duplexer, {band[0]:g}{dash}{band[1]:g} MHz"
        if p.get("split"):
            return f"{title} diplexer, {cutoff_text(*p['split'])}"
        return f"{title} diplexer, fc = {p['fc_mhz']:g} MHz"

    def _draw_smith(self):
        if self.params is None:
            return
        traces = [n for n, v in self.smith_vars.items() if v.get()]
        p = self.params
        markers = self._current_markers()
        self.smith_lines = draw_smith_chart(
            self.smith_ax, self.freqs, self.s, p["r0"], p["fc_mhz"], traces,
            f"{self._design_title()}{self._parts_suffix()}  (Z0 = {p['r0']:g} Ω)", markers,
            "f0 (band 1)" if p.get("kind") == "bpbp" else "f0" if p.get("band") else "fc (geometric mean)" if p.get("split") else "fc")
        f0, f1 = self.freqs[0], self.freqs[-1]
        rows = [((label, f"{fm:.4f}" + ("" if f0 <= fm <= f1 else " *"),
                  format_impedance(sm[0, 0], p["r0"]), f"{vswr_of(sm[0, 0]):.3f}",
                  format_impedance(sm[1, 1], p["r0"]), format_impedance(sm[2, 2], p["r0"])),
                 int(label[1:]) - 1) for label, _c, fm, sm in markers]
        for it in self._marker_items:          # level markers that found no crossing
            if it["f"] is None:
                rows.append(((it["label"], it["note"], "", "", "", ""), int(it["label"][1:]) - 1))
        rows.sort(key=lambda r: r[1])
        self._show_marker_table(self.smith_marker_tree, rows)
        self.smith_cursor = None
        self.smith_fig.subplots_adjust(left=0.02, right=0.80, top=0.93, bottom=0.03)
        self.smith_canvas.draw_idle()

    def _smith_hover(self, event):
        if event.inaxes is not self.smith_ax or not self.smith_lines or event.xdata is None:
            return
        z_mouse = complex(event.xdata, event.ydata)
        best = None
        for name in self.smith_lines:
            i, j, _ = SMITH_TRACES[name]
            g = self.s[:, i, j]
            k = int(np.argmin(np.abs(g - z_mouse)))
            d = abs(g[k] - z_mouse)
            if best is None or d < best[0]:
                best = (d, name, k, g[k])
        if best is None or best[0] > 0.08:
            return
        _, name, k, g = best
        r0 = self.params["r0"]
        mag = abs(g)
        z = r0 * (1 + g) / (1 - g) if abs(1 - g) > 1e-12 else complex(float("inf"), 0)
        rl = -20 * np.log10(mag) if mag > 1e-12 else float("inf")
        vswr = (1 + mag) / (1 - mag) if mag < 1 - 1e-12 else float("inf")
        sign = "+" if z.imag >= 0 else "−"
        self.smith_readout.config(
            text=f"{name} @ {self.freqs[k]:.3f} MHz   Z = {z.real:.2f} {sign} j{abs(z.imag):.2f} Ω   "
                 f"|Γ| = {mag:.3f} ∠{np.degrees(np.angle(g)):.1f}°   "
                 f"RL = {rl:.1f} dB   VSWR = {vswr:.2f}")
        if self.smith_cursor is None:
            (self.smith_cursor,) = self.smith_ax.plot([], [], "o", ms=9, mfc="none",
                                                      mec="black", mew=1.5, zorder=7)
        self.smith_cursor.set_data([g.real], [g.imag])
        self.smith_canvas.draw_idle()

    def save_smith(self):
        self.calculate()
        if self.params is None:
            return
        p = self.params
        path = filedialog.asksaveasfilename(
            title="Save Smith chart", defaultextension=".png",
            initialfile=self._file_stem("_smith.png"),
            filetypes=[("PNG image", "*.png"), ("SVG vector", "*.svg"),
                       ("PDF", "*.pdf"), ("All files", "*.*")])
        if not path:
            return
        traces = [n for n, v in self.smith_vars.items() if v.get()]
        try:
            save_smith_chart(path, self.freqs, self.s, p["r0"], p["fc_mhz"], traces,
                             f"{self._design_title()}{self._parts_suffix()}  (Z0 = {p['r0']:g} Ω)",
                             self._current_markers(), "f0 (band 1)" if p.get("kind") == "bpbp" else "f0" if p.get("band") else "fc (geometric mean)" if p.get("split") else "fc")
        except Exception as exc:
            messagebox.showerror("Save failed", str(exc))
            return
        self.status.config(text=f"Saved {os.path.basename(path)}", foreground="#1a7f37")

    # ------------------------------------------------------------ data table
    def _data_tab_visible(self):
        try:
            return self.tabs.select() == str(self.data_tab)
        except tk.TclError:
            return False

    def _on_tab_changed(self, _event=None):
        if self._data_dirty and self._data_tab_visible():
            self._fill_data()

    def _data_columns(self):
        """(column ids, headings, value functions) for the current selection."""
        fmt = self.var_data_fmt.get()
        cols, heads, funcs = ["f"], ["Freq (MHz)"], [None]
        for name, i, j in DATA_PARAMS:
            if not self.data_vars[name].get():
                continue
            if fmt == "dB / angle":
                pair = ((f"{name} dB", lambda z: 20 * np.log10(max(abs(z), 1e-30)), "{:.3f}"),
                        (f"{name} ∠°", lambda z: np.degrees(np.angle(z)), "{:.2f}"))
            elif fmt == "Mag / angle":
                pair = ((f"|{name}|", abs, None),
                        (f"{name} ∠°", lambda z: np.degrees(np.angle(z)), "{:.2f}"))
            else:
                pair = ((f"Re {name}", lambda z: z.real, None),
                        (f"Im {name}", lambda z: z.imag, None))
            for k, (head, fn, spec) in enumerate(pair):
                cols.append(f"{name}_{k}")
                heads.append(head)
                funcs.append((self.s, i, j, fn, spec))
            if self.var_data_gd.get():
                cols.append(f"{name}_gd")
                heads.append(f"τ {name} ns")
                funcs.append((self.gd, i, j, float, "gd"))
        return cols, heads, funcs

    @staticmethod
    def _num(x, spec):
        if spec == "gd":
            return ns_text(x, 4)
        if spec:
            return spec.format(x)
        # linear values: fixed point normally, scientific when very small
        return f"{x:.6f}" if x == 0 or abs(x) >= 1e-3 else f"{x:.4e}"

    def _data_rows(self):
        """Yields (heading row, data rows as strings) for the current selection."""
        cols, heads, funcs = self._data_columns()
        rows = []
        for k, f in enumerate(self.freqs):
            row = [f"{f:.4f}"]
            for src, i, j, fn, spec in funcs[1:]:
                row.append(self._num(float(fn(src[k, i, j])), spec))
            rows.append(row)
        return cols, heads, rows

    def _fill_data(self):
        if self.params is None:
            return
        tree = self.data_tree
        cols, heads, rows = self._data_rows()
        tree.delete(*tree.get_children())
        tree.configure(columns=cols)
        for c, h in zip(cols, heads):
            tree.heading(c, text=h)
            tree.column(c, width=96 if c == "f" else 88, anchor="e", stretch=False)
        k_fc = int(np.argmin(np.abs(self.freqs - self.params["fc_mhz"])))
        self._data_fc_item = None
        for k, row in enumerate(rows):
            tags = ("fc",) if k == k_fc else (("odd",) if k % 2 else ())
            item = tree.insert("", tk.END, values=row, tags=tags)
            if k == k_fc:
                self._data_fc_item = item
        parts = self._parts()
        self.data_info.config(
            text=f"{len(rows)} points · {'exact' if parts == 'exact' else parts} parts · "
                 f"highlighted: {'band center f0' if self.params.get('band') else 'geometric mean of the cutoffs' if self.params.get('split') else 'crossover'}"
                 f" ({self.freqs[k_fc]:.4f} MHz) · "
                 f"reciprocal: S12 = S21, S13 = S31, S32 = S23")
        self._data_k_fc = k_fc
        self._data_dirty = False

    def _data_goto_fc(self):
        if self._data_dirty:
            self._fill_data()
        if self._data_fc_item:
            n = len(self.data_tree.get_children())
            self.data_tree.update_idletasks()
            first, last = self.data_tree.yview()
            visible = max(1, int(round((last - first) * n)))
            self.data_tree.yview_moveto(max(0.0, (self._data_k_fc - visible / 2) / n))
            self.data_tree.selection_set(self._data_fc_item)

    def copy_data(self):
        if self.params is None:
            return
        _, heads, rows = self._data_rows()
        text = "\n".join("\t".join(r) for r in [heads] + rows)
        self.clipboard_clear()
        self.clipboard_append(text)
        self.status.config(text=f"Copied {len(rows)} rows (tab-separated) to the clipboard.",
                           foreground="#1a7f37")

    def save_data_csv(self):
        if self.params is None:
            return
        p = self.params
        path = filedialog.asksaveasfilename(
            title="Save S-parameter table", defaultextension=".csv",
            initialfile=self._file_stem("_sparams.csv"),
            filetypes=[("CSV", "*.csv"), ("All files", "*.*")])
        if not path:
            return
        import csv
        _, heads, rows = self._data_rows()
        try:
            with open(path, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow([h.replace("∠°", "angle (deg)").replace("τ ", "group delay ")
                            for h in heads])
                w.writerows(rows)
        except OSError as exc:
            messagebox.showerror("Save failed", str(exc))
            return
        self.status.config(text=f"Saved {os.path.basename(path)}", foreground="#1a7f37")

    def _draw_schematic(self):
        if self.params is None:
            return
        draw_schematic(self.sch_ax, self.lpf_exact, self.hpf_exact, self.params["r0"],
                          self._design_title(), series=self._parts())
        self.sch_fig.tight_layout()
        self.sch_canvas.draw_idle()

    # ----------------------------------------------------------------- output
    def save_spice(self):
        self.calculate()
        if self.params is None:
            return
        p = self.params
        fmt = self.var_spice_fmt.get()
        stem = self._file_stem()
        if fmt == "asc":
            path = filedialog.asksaveasfilename(
                title="Save LTspice schematic", defaultextension=".asc", initialfile=stem + ".asc",
                filetypes=[("LTspice schematic", "*.asc"), ("All files", "*.*")])
        elif fmt == "sch":
            path = filedialog.asksaveasfilename(
                title="Save uSimmics schematic", defaultextension=".sch", initialfile=stem + ".sch",
                filetypes=[("uSimmics / QucsStudio schematic", "*.sch"), ("All files", "*.*")])
        else:
            path = filedialog.asksaveasfilename(
                title="Save SPICE netlist", defaultextension=".cir", initialfile=stem + ".cir",
                filetypes=[("SPICE netlist", "*.cir *.net *.sp"), ("All files", "*.*")])
        if not path:
            return
        try:
            if fmt == "sch":
                lossy = has_losses(self.lpf_els, self.hpf_els)
                export_usimmics_sch(path, self.lpf_exact_q, self.hpf_exact_q, p["r0"], self._fc_arg(),
                                    self._design_title(ascii_only=True), p["fstart"], p["fstop"], p["npts"],
                                    series=self._parts(),
                                    q_info=(q_summary(p["q_l"], p["q_c"], self.q_overrides)
                                            if lossy else None), band=p.get("band"))
            else:
                export = export_ltspice_asc if fmt == "asc" else export_spice_netlist
                export(path, self.lpf_exact_q, self.hpf_exact_q, p["r0"], self._fc_arg(),
                       self._design_title(ascii_only=True), p["fstart"], p["fstop"], p["npts"],
                       series=self._parts(), band=p.get("band"))
        except Exception as exc:
            messagebox.showerror("Save failed", str(exc))
            return
        kind = {"asc": "LTspice schematic", "sch": "uSimmics schematic: open it in uSimmics or "
                "QucsStudio and Simulate"}.get(fmt, "netlist")
        self.status.config(text=f"Saved {os.path.basename(path)} ({kind})", foreground="#1a7f37")

    def save_schematic(self):
        self.calculate()
        if self.params is None:
            return
        p = self.params
        path = filedialog.asksaveasfilename(
            title="Save schematic", defaultextension=".png",
            initialfile=self._file_stem("_schematic.png"),
            filetypes=[("PNG image", "*.png"), ("SVG vector", "*.svg"),
                       ("PDF", "*.pdf"), ("All files", "*.*")])
        if not path:
            return
        try:
            save_schematic(path, self.lpf_exact, self.hpf_exact, p["r0"],
                              self._design_title(), series=self._parts())
        except Exception as exc:
            messagebox.showerror("Save failed", str(exc))
            return
        self.status.config(text=f"Saved {os.path.basename(path)}", foreground="#1a7f37")

    def save_touchstone(self):
        self.calculate()
        if self.params is None:
            return
        p = self.params
        path = filedialog.asksaveasfilename(
            title="Save Touchstone file", defaultextension=".s3p",
            initialfile=self._file_stem(".s3p"),
            filetypes=[("Touchstone 3-port", "*.s3p"), ("All files", "*.*")])
        if not path:
            return
        try:
            bpbp = p.get("kind") == "bpbp"
            export_touchstone(path, self._fc_arg(), p["r0"], p["order"],
                              self._design_title(ascii_only=True) if bpbp else p["response"],
                              p["ripple"], self.freqs, p["cross"], self._parts(), p["stop"],
                              self.var_ts_format.get(), p["q_l"], p["q_c"], self.q_overrides,
                              band=p.get("band"),
                              elements=((self.lpf_exact, self.hpf_exact)
                                        if bpbp or self.value_overrides else None))
        except Exception as exc:
            messagebox.showerror("Save failed", str(exc))
            return
        self.status.config(text=f"Saved {os.path.basename(path)} ({self.var_ts_format.get()} format)",
                           foreground="#1a7f37")

    def copy_components(self):
        if self.params is None:
            return
        p = self.params
        lines = [f"{self._design_title()}, {p['r0']:g} ohm"]
        lpf_refs, hpf_refs = part_refs(self.lpf_exact, self.hpf_exact)
        n = ARM_NAMES[p.get("kind", "diplexer")]
        dup = bool(p.get("band"))
        where_of = {"shunt_LC": "shunt series LC" if dup else "shunt trap",
                    "series_LC": "series LC", "shunt_LCp": "shunt tank L||C",
                    "series_LCp": "series tank L||C"}
        for name, els, refs in ((f"{n['s2']} (common -> port 2)", self.lpf_exact, lpf_refs),
                                (f"{n['s3']} (common -> port 3)", self.hpf_exact, hpf_refs)):
            lines.append(name)
            for (el, val), ref_list in zip(els, refs):
                where = where_of.get(el, el.replace("_", " "))
                for ref, (kind, v_si) in zip(ref_list, element_parts(el, val)):
                    k = "x_" + kind
                    lines.append(f"  {ref:<4} {where}: {format_component(k, v_si, precise=True)} "
                                 f"(E24 {format_component(k, v_si, series='E24')}, "
                                 f"E48 {format_component(k, v_si, series='E48')}, "
                                 f"E96 {format_component(k, v_si, series='E96')})"
                                 + ("  [entered by hand, used as entered]"
                                    if part_fixed(v_si) else ""))
                if el == "shunt_LC" and not dup:
                    lines.append(f"       trap notch {trap_notch_hz(val) / 1e6:.4g} MHz")
        if has_losses(self.lpf_els, self.hpf_els):
            lines.append(q_summary(p["q_l"], p["q_c"], self.q_overrides))
        self.clipboard_clear()
        self.clipboard_append("\n".join(lines))
        self.status.config(text="Component list copied to clipboard.", foreground="#1a7f37")



# =============================================================================
# Batch (command-line) mode
# =============================================================================

def run_cli():
    # USER CONFIGURATION PANEL
    # -------------------------------------------------------------
    RESPONSE = "chebyshev"    # "butterworth", "chebyshev", "bessel", "gaussian" or "elliptic"
    PASSBAND_RIPPLE = 0.5     # Chebyshev and elliptic only (e.g. 0.1, 0.5 dB)
    STOPBAND_DB = 40.0        # Elliptic only: minimum stopband attenuation (dB)
    CROSSOVER = "3db"         # Chebyshev/elliptic: "3db" (3 dB point at FC, well matched)
                              #             or "ripple_edge" (textbook tables)

    DESIGN = "diplexer"       # "diplexer" (low-pass / high-pass, crossover FC_MHZ),
                              # "bpbp" (two band-pass arms, BAND1_MHZ / BAND2_MHZ) or
                              # "duplexer" (band-pass / band-stop, band edges F1_MHZ - F2_MHZ;
                              #  not elliptic)
    FC_MHZ = 145.0            # Diplexer: crossover frequency (MHz)
    FC_LP_MHZ = None          # Diplexer with separate cutoffs: low-pass arm cutoff (MHz) and
    FC_HP_MHZ = None          #   high-pass arm cutoff (MHz); both set = FC_MHZ is not used
    F1_MHZ = 90.0             # Duplexer: lower band edge (MHz), 3 dB point of both arms
    F2_MHZ = 110.0            # Duplexer: upper band edge (MHz)
    BAND1_MHZ = (88.0, 108.0)     # BP / BP duplexer (DESIGN = "bpbp"): port 2 pass band (MHz)
    BAND2_MHZ = (118.0, 137.0)    #   and port 3 pass band; each arm is set on its own:
    ARM_SPECS = [(5, "chebyshev", 0.1),   # port 2 arm: (order, response, ripple dB)
                 (5, "chebyshev", 0.1)]   # port 3 arm (Chebyshev needs an odd order)
    JUNCTION_COMPENSATION = True  # retune each arm's first resonator for the other arm
    SWEEP_MHZ = None          # (start, stop) of the analysis in MHz; None = 10 - 400 MHz for a
                              # diplexer, 0.4 f0 - 2 f0 for a duplexer
    R0_OHMS = 50.0            # System Impedance (Ohms)
    ORDER = 3                 # Filter order (odd orders match best; elliptic needs odd)
    OUTPUT_FILENAME = None    # Touchstone file; None = "<design>_response_output.s3p"
    TOUCHSTONE_FORMAT = "MA"  # Touchstone data: "MA" (mag/angle), "RI" (real/imag), "DB" (dB/angle)
    SPICE_FORMAT = "cir"      # "cir" (netlist), "asc" (LTspice schematic), "sch" (uSimmics
                              # schematic), "both" (cir + asc) or "all" (cir + asc + sch)
    LIMIT_LINES = []          # Spec limits on the response (dB) or group delay (ns) plots, e.g.
                              # [{"name": "LPF stop", "target": "S21", "type": "max",
                              #   "points": [(200, -20), (400, -45)]},
                              #  {"name": "GD", "plot": "gd", "target": "S21", "type": "max",
                              #   "points": [(10, 6), (100, 6)]}]
                              # or the path of a .json file saved from the GUI
    HAM_BANDS_SHOWN = False   # band zones on the response, Monte Carlo and V / I plots
    BAND_ZONES = None         # the zones: None = US amateur bands; a band-set file (.json from
                              # the GUI, or .csv / .txt lines "name, start MHz, stop MHz"); or
                              # a list, e.g. [("40m", 7.0, 7.2), ("Sat", 435, 438)]
    MARKERS = []              # Up to 6 markers: frequencies in MHz and/or levels,
                              # e.g. [145, "S21=-20", "S31=-20", "S11=-20:2"]
    GROUP_DELAY = ["S21", "S31"]  # traces on the group delay plot (any of S21, S31, S23,
                              # S11, S22, S33); [] = no plot
    Q_INDUCTOR = None         # Component Q for the analysis only (None = ideal), e.g. 100
    Q_CAPACITOR = None        #   constant-Q model; the part values are not changed
    Q_PARTS = {}              # individual Q by designator, e.g. {"L1": 150, "C2": float("inf")}
    PART_VALUES_SET = {}      # part values entered by hand, by designator, used as entered
                              #   (never rounded), e.g. {"L1": "1.25uH", "C2": "330pF"}
    PART_VALUES = "exact"     # Part values for the analysis and all outputs:
                              # "exact", "E24", "E48" or "E96"
    MC_ITERATIONS = 0         # Monte Carlo trials (0 = off, up to 5000)
    MC_TOLERANCE_PCT = None   # ± tolerance of every part, in % (None = follow PART_VALUES:
                              #   E24 5, E48 2, E96 1, exact 5)
    MC_TOLERANCES = {}        # individual tolerances, e.g. {"L1": 2, "C1": 1}
    MC_DISTRIBUTION = "uniform"   # "uniform" or "gaussian" (tolerance = 3 sigma)
    MC_SEED = None            # a whole number makes the run repeatable
    MC_S11_SPEC_DB = -20.0    # yield limit on the worst S11 (None = no yield line)
    MC_SENS_RESULTS = "main"  # sensitivity chart: "main" (-3 dB edges + S11),
                              # "fc" (S21/S31 at fc + S11), "all" (all five) or
                              # "limits" (the worst margin of each limit line)
    MC_SENS_VALUE = "effect"  # bars show "effect" (1 sigma per part), "share" or "slope"
    VI_DRIVE_PORT = 0         # Voltages and currents of every part: the driven port (1, 2 or
                              # 3; 0 = off). The generator has R0_OHMS internal resistance.
    VI_POWER_W = 10.0         # available drive power (W)
    VI_MARKERS = []           # up to 6 markers on the V / I plot: MHz or a part level,
                              # e.g. [7.3, 14, "C4=100V", "L4=2.5A"]
    VI_RANGES_MHZ = []        # worst case over these ranges, e.g. [(3.5, 7.3), (14, 29)]
                              # for the bands below and above the crossover (the region
                              # between is plotted gray; the CSV also has the entire sweep
                              # and each range alone); [] = sweep
    VI_LOADS = {}             # loads of the other two ports (missing = R0): "R0", "open",
                              # "short", ohms, R + jX as complex(25, 30) or "25+30j", or a
                              # Touchstone file, e.g. {1: "R0", 3: "open"}
    # -------------------------------------------------------------

    if DESIGN not in DESIGN_KINDS:
        sys.exit(f"DESIGN must be one of {DESIGN_KINDS}")
    band = (F1_MHZ, F2_MHZ) if DESIGN == "duplexer" else None
    split = None
    bpbp = DESIGN == "bpbp"
    if bpbp:
        band = tuple(BAND1_MHZ) + tuple(BAND2_MHZ)
        FC_MHZ = math.sqrt(BAND1_MHZ[0] * BAND1_MHZ[1])
        if CROSSOVER == "3db" and any(r == "chebyshev" for _, r, _ in ARM_SPECS):
            print("Note: CROSSOVER = \"3db\" puts the 3 dB points of the Chebyshev arms on "
                  "the band edges; \"ripple_edge\" makes the bands the pass bands.")
    elif band:
        FC_MHZ = math.sqrt(F1_MHZ * F2_MHZ)          # f0, where every L-C pair resonates
    elif FC_LP_MHZ and FC_HP_MHZ:
        FC_MHZ, split = split_fc((FC_LP_MHZ, FC_HP_MHZ))
    fc_arg = split or FC_MHZ                         # what the exports take
    if SWEEP_MHZ:
        f_lo, f_hi = SWEEP_MHZ
    elif bpbp:
        f_lo, f_hi = 0.6 * min(band), 1.4 * max(band)
    else:
        f_lo, f_hi = (0.4 * FC_MHZ, 2.0 * FC_MHZ) if band else (10.0, 400.0)
    stem = DESIGN                                    # output file names: diplexer_* / duplexer_*
    if BAND_ZONES is not None:                       # the band zones to draw
        try:
            if isinstance(BAND_ZONES, str):
                set_band_zones(*reversed(load_band_set(BAND_ZONES)))
            else:
                set_band_zones(BAND_ZONES, "BAND_ZONES")
        except (OSError, ValueError) as exc:
            print(f"[Error] BAND_ZONES: {exc}")
            return
    if OUTPUT_FILENAME is None:
        OUTPUT_FILENAME = f"{stem}_response_output.s3p"
    marks = list(band) if band else list(split) if split else FC_MHZ   # dashed plot lines
    sweep_frequencies = np.linspace(f_lo, f_hi, 100)

    info = []
    lpf, hpf = design_elements(DESIGN, R0_OHMS, ORDER, RESPONSE, PASSBAND_RIPPLE, CROSSOVER,
                               STOPBAND_DB, fc_hz=(split[0] if split else FC_MHZ) * 1e6,
                               f1_hz=F1_MHZ * 1e6, f2_hz=F2_MHZ * 1e6,
                               fc_hp_hz=split[1] * 1e6 if split else None,
                               bands_hz=(tuple(x * 1e6 for x in BAND1_MHZ),
                                         tuple(x * 1e6 for x in BAND2_MHZ)),
                               specs=[(int(o), r.lower(), float(rp)) for o, r, rp in ARM_SPECS],
                               compensate=JUNCTION_COMPENSATION, info=info)
    if PART_VALUES_SET:                              # part values entered by hand
        try:
            vals = {}
            for ref, v in PART_VALUES_SET.items():
                ref = str(ref).upper()
                if not re.fullmatch(r"[LC]\d+", ref):
                    raise ValueError(f"{ref}: a designator is L or C and a number")
                vals[ref] = (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool)
                             else parse_part_value(v, ref[0]))
        except ValueError as exc:
            print(f"[Error] PART_VALUES_SET: {exc}")
            return
        lpf, hpf = apply_value_overrides(lpf, hpf, vals)
    spec = {"chebyshev": f" {PASSBAND_RIPPLE:g} dB",
            "elliptic": f" {PASSBAND_RIPPLE:g}/{STOPBAND_DB:g} dB"}.get(RESPONSE, "")
    arm_txt = [f"{o}-order {r.title()}{f' {rp:g} dB' if r.lower() == 'chebyshev' else ''} "
               f"{a:g}-{b:g} MHz" for (o, r, rp), (a, b) in zip(ARM_SPECS, (BAND1_MHZ, BAND2_MHZ))]
    if bpbp and info:
        print(f"Junction compensation: {info[0]}")
    export_touchstone(OUTPUT_FILENAME, fc_arg, R0_OHMS, ORDER,
                      "BP / BP duplexer: " + " | ".join(arm_txt) if bpbp else RESPONSE,
                      PASSBAND_RIPPLE, sweep_frequencies, CROSSOVER, PART_VALUES, STOPBAND_DB,
                      TOUCHSTONE_FORMAT, Q_INDUCTOR, Q_CAPACITOR, Q_PARTS, band=band,
                      elements=(lpf, hpf) if bpbp or PART_VALUES_SET else None)

    # Schematic image next to the Touchstone file
    title = ("BP / BP duplexer: " + " | ".join(arm_txt) if bpbp else
             f"{ORDER}-order {RESPONSE.title()}{spec} duplexer, {F1_MHZ:g}-{F2_MHZ:g} MHz"
             if band else
             f"{ORDER}-order {RESPONSE.title()}{spec} diplexer, {cutoff_text(*split)}" if split
             else f"{ORDER}-order {RESPONSE.title()}{spec} diplexer, fc = {FC_MHZ:g} MHz")
    save_schematic(f"{stem}_schematic.png", lpf, hpf, R0_OHMS, title, series=PART_VALUES)
    print(f"[Success] Schematic saved to: {stem}_schematic.png")
    lpf_q, hpf_q = apply_component_q(lpf, hpf, Q_INDUCTOR, Q_CAPACITOR, Q_PARTS)   # analysis only

    if SPICE_FORMAT in ("cir", "both", "all"):
        export_spice_netlist(f"{stem}.cir", lpf_q, hpf_q, R0_OHMS, fc_arg, title,
                             fstart_mhz=f_lo, fstop_mhz=f_hi, npts=391, series=PART_VALUES,
                             band=band)
        print(f"[Success] SPICE netlist saved to: {stem}.cir")
    if SPICE_FORMAT in ("asc", "both", "all"):
        export_ltspice_asc(f"{stem}.asc", lpf_q, hpf_q, R0_OHMS, fc_arg, title,
                           fstart_mhz=f_lo, fstop_mhz=f_hi, npts=391, series=PART_VALUES,
                             band=band)
        print(f"[Success] LTspice schematic saved to: {stem}.asc")
    if SPICE_FORMAT in ("sch", "all"):
        export_usimmics_sch(f"{stem}.sch", lpf_q, hpf_q, R0_OHMS, fc_arg, title,
                            fstart_mhz=f_lo, fstop_mhz=f_hi, npts=391, series=PART_VALUES,
                            q_info=(q_summary(Q_INDUCTOR, Q_CAPACITOR, Q_PARTS)
                                    if has_losses(lpf_q, hpf_q) else None), band=band)
        print(f"[Success] uSimmics schematic saved to: {stem}.sch")

    lpf_p = standardize_elements(lpf_q, PART_VALUES)
    hpf_p = standardize_elements(hpf_q, PART_VALUES)
    s_params = np.array([compute_full_3port_s_matrix(lpf_p, hpf_p, f * 1e6, R0_OHMS)
                         for f in sweep_frequencies])
    items = resolve_marker_specs(MARKERS, lpf_p, hpf_p, R0_OHMS, sweep_frequencies, s_params)
    markers = marker_s_params(lpf_p, hpf_p, R0_OHMS, [it["f"] if it else None for it in items])
    desc = {it["label"]: it["desc"] for it in items if it}
    if any(items):
        print("\nMarkers:")
        print(f"  {'':3} {'set by':>16} {'MHz':>10} {'S21 dB':>9} {'S31 dB':>9} {'S11 dB':>9} "
              f"{'S23 dB':>9} {'Z at port 1 (ohm)':>20} {'VSWR':>7}")
        found = {label: (fm, sm) for label, _c, fm, sm in markers}
        for it in items:
            if not it:
                continue
            label = it["label"]
            if label not in found:
                print(f"  {label:3} {it['desc']:>16} {it['note']}")
                continue
            fm, sm = found[label]
            print(f"  {label:3} {desc[label]:>16} {fm:10.4f} {db_text(sm[1, 0]):>9} {db_text(sm[2, 0]):>9} "
                  f"{db_text(sm[0, 0]):>9} {db_text(sm[1, 2]):>9} "
                  f"{format_impedance(sm[0, 0], R0_OHMS).replace('−', '-'):>20} "
                  f"{vswr_of(sm[0, 0]):7.3f}")
    save_smith_chart(f"{stem}_smith.png", sweep_frequencies, s_params, R0_OHMS, FC_MHZ,
                     title=f"{title}{'' if PART_VALUES == 'exact' else ', ' + PART_VALUES + ' parts'}"
                           f"  (Z0 = {R0_OHMS:g} ohm)", markers=markers,
                     fc_label="f0 (band 1)" if bpbp else "f0" if band else "fc")
    print(f"[Success] Smith chart saved to: {stem}_smith.png")

    gd_f = np.linspace(f_lo, f_hi, 781)
    gd_s, gd_tau = sweep_group_delay(lpf_p, hpf_p, gd_f * 1e6, R0_OHMS)
    limits = (load_limit_lines(LIMIT_LINES) if isinstance(LIMIT_LINES, str)
              else [normalize_limit_line(l) for l in LIMIT_LINES])
    ptitle = f"{title}, {R0_OHMS:g} ohm{'' if PART_VALUES == 'exact' else ', ' + PART_VALUES + ' parts'}"
    save_response_plot(f"{stem}_response.png", gd_f, gd_s, gd_tau * 1e9, marks, ptitle,
                       limits=limits, ham=HAM_BANDS_SHOWN)
    print(f"[Success] Response plot saved to: {stem}_response.png")
    if limits:
        results = check_limits(limits, gd_f, gd_s, gd_tau * 1e9)
        tested = [r for _, r in results if r["passed"] is not None]
        overall = "FAIL" if any(r["passed"] is False for r in tested) else "PASS"
        print(f"\nLimit lines: {overall} ({sum(1 for r in tested if r['passed'])} of "
              f"{len(tested)} pass, tested at {len(gd_f)} points from {f_lo:g} to {f_hi:g} MHz)")
        for line, res in results:
            print(f"  {'GD ' if line['plot'] == 'gd' else ''}{limit_result_text(line, res)}")
    _, tau_fc = sweep_group_delay(lpf_p, hpf_p, [FC_MHZ * 1e6], R0_OHMS)
    print(f"\nGroup delay at {'band 1 center ' if bpbp else 'f0 = ' if band else ''}"
          f"{FC_MHZ:.6g} MHz (ns): "
          + "  ".join(f"{n} {ns_text(tau_fc[0, i, j] * 1e9)}" for n, (i, j, _c, _l)
                      in GD_TRACES.items()))
    if markers:
        print(f"  {'':3} {'MHz':>10} " + " ".join(f"{'τ ' + n:>9}" for n in GD_TRACES))
        for (label, _c, fm, _sm), tm in zip(markers, marker_group_delays(
                lpf_p, hpf_p, R0_OHMS, [fm for _l, _c, fm, _s in markers])):
            print(f"  {label:3} {fm:10.4f} " + " ".join(
                f"{ns_text(tm[i, j]):>9}" for i, j, _c2, _l in GD_TRACES.values()))
    if GROUP_DELAY:
        save_group_delay_plot(
            f"{stem}_group_delay.png", gd_f, gd_s, gd_tau * 1e9, GROUP_DELAY, marks,
            f"{title}, {R0_OHMS:g} ohm{'' if PART_VALUES == 'exact' else ', ' + PART_VALUES + ' parts'}"
            " — group delay", markers,
            marker_group_delays(lpf_p, hpf_p, R0_OHMS, [fm for _l, _c, fm, _s in markers]),
            limits=limits, names=ARM_NAMES[DESIGN])
        print(f"[Success] Group delay plot saved to: {stem}_group_delay.png")

    if VI_DRIVE_PORT:
        if VI_DRIVE_PORT not in (1, 2, 3) or VI_POWER_W <= 0:
            sys.exit("VI_DRIVE_PORT must be 1, 2 or 3 and VI_POWER_W greater than 0.")
        fns, texts = {}, {}
        for port in (1, 2, 3):
            if port != VI_DRIVE_PORT:
                fns[port], texts[port] = vi_load_function(VI_LOADS.get(port), R0_OHMS)
        grids = ([vi_range_grid(a * 1e6, b * 1e6) for a, b in sorted(VI_RANGES_MHZ)]
                 if VI_RANGES_MHZ else [gd_f * 1e6])
        if len(grids) > 2 or any(g[0] <= 0 or g[-1] <= g[0] for g in grids):
            sys.exit("VI_RANGES_MHZ: one or two ranges (low, high) with 0 < low < high.")
        for fn in fns.values():
            if isinstance(fn, TouchstoneLoad):
                grids = [g[fn.covers(g)] for g in grids]
        if any(g.size < 2 for g in grids):
            sys.exit("A VI load file does not cover the frequency ranges.")
        full = vi_sweep_grid(grids)          # low end of range 1 to high end of range 2
        for fn in fns.values():
            if isinstance(fn, TouchstoneLoad):
                full = full[fn.covers(full)]
        views = vi_views(lpf_p, hpf_p, grids, R0_OHMS, VI_DRIVE_PORT, VI_POWER_W, fns, full)
        main_view = views["both"] if len(grids) == 2 else views["sweep"]
        rows, vi_data = main_view["rows"], main_view["data"]
        rng_txt = vi_range_text([(g[0], g[-1]) for g in grids])
        full_txt = vi_range_text([(full[0], full[-1])])
        names = ARM_NAMES[DESIGN]
        vg = vi_data["vg"]
        head = (f"{ptitle}: {VI_POWER_W:g} W ({watts_to_dbm(VI_POWER_W):.2f} dBm) available "
                f"into port {VI_DRIVE_PORT}, EMF {vg:.4g} V peak behind {R0_OHMS:g} ohm; loads: "
                + ", ".join(f"port {k} {t}" for k, t in sorted(texts.items())))
        tables = [(f"worst case over {rng_txt}"
                   + (f" ({vi_range_text(main_view['inactive'])} inactive)"
                      if main_view["inactive"] else ""), rows)]
        if len(grids) == 2:
            tables += [(f"entire sweep, {full_txt}", views["sweep"]["rows"])]
            tables += [(f"range {k}, {vi_range_text([(g[0], g[-1])])}", views[key]["rows"])
                       for k, (g, key) in enumerate(zip(grids, ("r1", "r2")), start=1)]
        print(f"\nVoltages and currents")
        print(f"  {_ascii(head)}")
        for caption, trows in tables:
            print(_ascii(f"  -- {caption}"))
            print(f"  {'Part':5} {'Type':16} {'Value':>11} {'V peak':>10} {'at MHz':>8} "
                  f"{'I peak':>10} {'at MHz':>8} {'Loss':>10}")
            for r in trows:
                print(_ascii(f"  {r['ref']:5} {(names['s2'], names['s3'])[r['arm']] + ' ' + r['role']:16} "
                             f"{format_component('x_' + r['kind'], r['value']):>11} "
                             f"{eng_text(r['v_pk'], 'V'):>10} {r['f_v'] / 1e6:8.4g} "
                             f"{eng_text(r['i_pk'], 'A'):>10} {r['f_i'] / 1e6:8.4g} "
                             f"{eng_text(r['p_loss'], 'W') if r['p_loss'] > 0 else '-':>10}"))
        port_lines = vi_port_lines(vi_data, VI_DRIVE_PORT, texts, names)
        for line in port_lines:
            print(f"  {_ascii(line)}")
        vi_eval = lambda ff: element_vi(lpf_p, hpf_p, np.atleast_1d(ff), R0_OHMS, VI_DRIVE_PORT,
                                        VI_POWER_W, {p_: fn(np.atleast_1d(ff))
                                                     for p_, fn in fns.items()})
        vi_items = resolve_vi_markers([str(m) for m in VI_MARKERS[:MAX_MARKERS]], vi_data,
                                      vi_eval)
        vi_vals = {it["label"]: vi_eval(np.array([it["f"] * 1e6]))
                   for it in vi_items if it["f"] is not None}
        if vi_items:
            print("  Markers (peak V / I at the marker frequency):")
            act = [(a / 1e6, b / 1e6) for a, b in main_view["spans"]]
            for it in vi_items:
                if it["f"] is None:
                    print(_ascii(f"    {it['label']}  {it['desc']}: {it['note']}"))
                    continue
                if not vi_in_spans(it["f"], act):
                    print(_ascii(f"    {it['label']}  {it['desc']}  at {it['f']:.6g} MHz: "
                                 "inactive region"))
                    continue
                print(_ascii(f"    {it['label']}  {it['desc']}  at {it['f']:.6g} MHz"))
                for r in rows:
                    print(_ascii(f"      {r['ref']:5} {vi_marker_cell(vi_vals[it['label']], r['ref'])}"))
        vi_stem = f"{stem}_VI_port{VI_DRIVE_PORT}"
        with open(f"{vi_stem}.csv", "w", encoding="utf-8") as fh:
            fh.write(f"# {head}\n" + "".join(f"# {l}\n" for l in port_lines))
            for it in vi_items:
                fh.write(f"# marker {it['label']}: {it['desc']}, "
                         + (f"{it['f']:.6g} MHz" if it["f"] is not None else it["note"]) + "\n")
            fh.write(f"# worst case over {rng_txt}\n")
            if len(grids) == 2:
                fh.write(f"# range column: sweep = {full_txt}, both = {rng_txt}, 1 and 2\n")
                lines = []
                for key, lab in (("sweep", "sweep"), ("both", "both"), ("r1", "1"), ("r2", "2")):
                    lines += vi_csv_lines(views[key]["rows"], names, lab, header=not lines)
                fh.write("\n".join(lines) + "\n")
            else:
                fh.write("\n".join(vi_csv_lines(rows, names)) + "\n")
        from matplotlib.figure import Figure
        fig = Figure(figsize=(10, 6.5), dpi=120)
        mhz = lambda sp: [(a / 1e6, b / 1e6) for a, b in sp]
        draw_vi(fig, main_view["plot"], [r["ref"] for r in rows],
                f"{ptitle}\nport {VI_DRIVE_PORT} driven, {VI_POWER_W:g} W, {rng_txt} "
                "(dots = maximum)", vlines=marks if isinstance(marks, list) else [marks],
                spans=mhz(main_view["spans"]), inactive=mhz(main_view["inactive"]), rows=rows,
                ham=HAM_BANDS_SHOWN)
        if vi_items:
            ff_ = main_view["plot"]["freq"] / 1e6
            draw_vi_markers(fig, vi_items, vi_vals, [r["ref"] for r in rows],
                            (float(np.nanmin(ff_)), float(np.nanmax(ff_))),
                            mhz(main_view["spans"]))
        fig.savefig(f"{vi_stem}.png")
        print(f"[Success] Voltages and currents saved to: {vi_stem}.csv, {vi_stem}.png")

    if MC_ITERATIONS:
        from matplotlib.figure import Figure
        mc_items = [it for it in items if it and it.get("f") is not None]
        parts = mc_parts(lpf_p, hpf_p)
        mc_tol_all = (MC_TOLERANCE_PCT if MC_TOLERANCE_PCT is not None
                      else SERIES_TOL_PCT.get(PART_VALUES, 5.0))
        run = MonteCarloRun(lpf_p, hpf_p, R0_OHMS, np.linspace(f_lo, f_hi, 401),
                            [MC_TOLERANCES.get(ref, mc_tol_all) for ref, _, _, _ in parts],
                            MC_DISTRIBUTION, MC_SEED, FC_MHZ,
                            [it["f"] for it in mc_items], [it["label"] for it in mc_items],
                            limits, band=band)
        run.run(min(int(MC_ITERATIONS), MC_MAX_ITERATIONS))
        text = run.statistics(MC_S11_SPEC_DB)
        enc = sys.stdout.encoding or "utf-8"
        print("\nMonte Carlo:\n" + text.encode(enc, errors="replace").decode(enc))
        fig = Figure(figsize=(9, 7), dpi=120)
        mc_draw(fig, run, ("thru", "S11"), False, -60.0, MC_MAX_DRAWN, title + " — Monte Carlo",
                mc_marker_list(mc_items), HAM_BANDS_SHOWN)
        fig.tight_layout()
        fig.savefig(f"{stem}_monte_carlo.png", facecolor="white")
        print(f"[Success] Monte Carlo plot saved to: {stem}_monte_carlo.png")
        sens = mc_sensitivity(run)
        if sens:
            print("\n" + mc_sensitivity_text(sens).encode(enc, errors="replace").decode(enc))
            fig = Figure(figsize=(11, 0.32 * len(run.parts) + 2.4), dpi=120)
            mc_draw_sensitivity(fig, sens, title, dict((k, v) for k, _l, v in mc_sens_views(
                                    "bpbp" if run.kind == "bpbp" else bool(run.band)))
                                [MC_SENS_RESULTS], MC_SENS_VALUE)
            fig.tight_layout(rect=(0, 0.03, 1, 1))
            fig.savefig(f"{stem}_mc_sensitivity.png", facecolor="white")
            print(f"[Success] Sensitivity chart saved to: {stem}_mc_sensitivity.png")
        else:
            print(f"(Sensitivities need at least {len(run.parts) + MC_SENS_MIN_EXTRA} trials.)")


if __name__ == "__main__":
    if "--cli" in sys.argv[1:]:
        run_cli()
    elif _GUI_IMPORT_ERROR is not None:
        sys.exit(f"The GUI needs tkinter, which this Python does not have "
                 f"({_GUI_IMPORT_ERROR}).\nInstall it, or run batch mode: "
                 f"python diplexer.py --cli")
    else:
        DiplexerApp().mainloop()
