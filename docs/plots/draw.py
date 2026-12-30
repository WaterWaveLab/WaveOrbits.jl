# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
"""Draw the six manual figures from the measured WaveOrbits tables."""

import csv
import os

os.environ.setdefault("MPLBACKEND", "Agg")

from style import docs, hs, np, plt, save
from matplotlib.ticker import MaxNLocator, NullLocator


hs.configure(9.0, usetex=False, family="libertine")
plt.rcParams.update({
    "svg.hashsalt": "WaveOrbits", "svg.fonttype": "path", "axes.unicode_minus": True,
    "legend.columnspacing": 1.05, "legend.handlelength": 1.6, "legend.handletextpad": .45,
})


def read(key, columns):
    """Preserve continuation order and check the shared CSV schema before plotting."""
    path = docs / "data" / (key + ".csv")
    names = columns.split()
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(line for line in stream if line.strip() and not line.startswith("#"))
        if next(reader) != names:
            raise ValueError(f"Expected columns {columns} in {path}")
        rows = []
        for row in reader:
            # The triplet label 3(1,1) itself contains a comma.
            if names[0] == "state" and len(row) > len(names):
                row = [",".join(row[:-2]), *row[-2:]]
            if len(row) != len(names):
                raise ValueError(f"Unexpected row in {path}: {row}")
            rows.append(row)
    if not rows:
        raise ValueError(f"No data in {path}")
    arrays = []
    for name, values in zip(names, zip(*rows)):
        if name in {"state", "series", "kind", "branch", "precision"}:
            arrays.append(np.array(values))
        else:
            x = np.array(values, dtype=float)
            if not np.isfinite(x).all():
                raise ValueError(f"Nonfinite {name} in {path}")
            arrays.append(x)
    return np.rec.fromarrays(arrays, names=names)


def group(d, field, name):
    part = d[d[field] == name]
    if not len(part):
        raise ValueError(f"Missing {field} group {name}")
    return part


def canvas(height):
    fig = plt.figure(figsize=(hs.WIDTH, height), layout="constrained")
    fig.get_layout_engine().set(w_pad=.065, h_pad=.045, wspace=.04, hspace=.045)
    return fig


def pair(height=3.05):
    fig = canvas(height)
    a, b = fig.subplots(1, 2)
    return fig, a, b


def heading(ax, title, columns=0, *, align=False, **kwargs):
    """Give the legend its own line between the panel title and the data."""
    hs.panel(ax, title, pad=29 if columns or align else 7)
    if columns:
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=columns, **kwargs)


def write(fig, key, description):
    # Freeze the Agg layout so that SVG font metrics cannot move the axes.
    fig.canvas.draw()
    fig.set_layout_engine("none")
    save(fig, key, description)
    size = (docs / "figures" / (key + ".svg")).stat().st_size
    print(f"{key}.svg   {size:,} bytes   zero overlaps")


def limits(values, fraction=.07):
    lo, hi = np.min(values), np.max(values)
    pad = fraction * (hi - lo if hi > lo else max(1., abs(lo)))
    return lo - pad, hi + pad


def scaled(values):
    """Return readable linear ordinates and their common power of ten."""
    peak = np.max(np.abs(values))
    exponent = int(np.floor(np.log10(peak))) if peak else 0
    if -1 <= exponent <= 2:
        return 1., ""
    return 10.**exponent, rf"  ($10^{{{exponent}}}$)"


def sparse_ticks(ax, nx=5, ny=4):
    ax.xaxis.set_major_locator(MaxNLocator(nx, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_locator(MaxNLocator(ny, steps=[1, 2, 2.5, 5, 10]))


def log_axis(ax, values, nticks=5):
    """Use a separate zero strip only when the table contains exact zeros."""
    values = np.asarray(values)
    positive = values[values > 0]
    if not positive.size or np.any(values < 0):
        raise ValueError("A log ordinate needs nonnegative values and a positive maximum.")
    low, high = np.log10(positive.min()), np.log10(positive.max())
    stride = max(1, int(np.ceil((high-low) / (nticks-1))))
    start = int(np.ceil(low / stride)) * stride
    decades = list(range(start, int(np.floor(high)) + 1, stride))
    if len(decades) < 2:
        decades = list(range(int(np.floor(low)), int(np.ceil(high)) + 1))
    ticks = [10.**k for k in decades]
    labels = [rf"$10^{{{k}}}$" if k else "1" for k in decades]
    pad = max(.28, .065 * (high - low))
    bottom = low - pad
    if np.any(values == 0):
        zero = 10.**(low - max(1., stride))
        bottom = np.log10(zero) - pad
        ax.axhspan(10.**bottom, np.sqrt(zero * positive.min()), color=hs.SAND, lw=0)
        ticks.insert(0, zero)
        labels.insert(0, "0")
    ax.set(yscale="log", ylim=(10.**bottom, 10.**(high + pad)))
    ax.set_yticks(ticks, labels)
    ax.yaxis.set_minor_locator(NullLocator())
    hs.grid(ax)


def trace(ax, x, y, index, label, every=1, ms=3.6):
    """Break log curves at zeros and put a hollow marker in the zero strip."""
    y = np.asarray(y)
    zero = (y == 0) if ax.get_yscale() == "log" else np.zeros(y.shape, bool)
    props = hs.series(index)
    ax.plot(x, np.where(zero, np.nan, y), label=label, markevery=every, lw=1.22,
            ms=ms, mew=.85, **props)
    if zero.any():
        ax.plot(np.asarray(x)[zero], np.full(zero.sum(), ax.get_yticks()[0]),
                ls="none", marker=props["marker"], ms=ms, mfc="white",
                mec=props["color"], mew=.85)


def zero_line(ax):
    ax.axhline(0, color=hs.MIST, lw=.8, zorder=0)


def orbit(ax, d, breaks, label=None):
    ax.plot(d.u1, d.u2, color=hs.NAVY, lw=1.5)
    ax.plot(d.u1[breaks], d.u2[breaks], "o", ms=3.1, mew=.8, mfc=hs.PAPER,
            mec=hs.TEAL, label=label, zorder=3)


def hero_orbits():
    cycle = read("hero_vdp_mesh", "tau u1 u2 is_breakpoint")
    waves = read("hero_multipulse", "state x u")
    fig = canvas(3.32)
    grid = fig.add_gridspec(3, 2, width_ratios=(1., 1.08))
    a = fig.add_subplot(grid[:, 0])
    bp = cycle.is_breakpoint == 1
    orbit(a, cycle, bp, "Mesh boundaries")
    a.set(xlabel=r"Displacement  $u_1$", ylabel=r"Velocity  $u_2$")
    sparse_ticks(a, 4, 5)
    heading(a, r"(a)  Van der Pol cycle at $\mu=6$", 1)
    # A shared vertical scale keeps the relative pulse heights visible.
    for i, (state, name, color) in enumerate((
            ("1-pulse", "Single", hs.NAVY), ("2(1)", "Pair", hs.WINE),
            ("3(1,1)", "Triplet", hs.TEAL))):
        d = group(waves, "state", state)
        ax = fig.add_subplot(grid[i, 1])
        zero_line(ax)
        ax.fill_between(d.x, 0, d.u, color=color, alpha=.10, lw=0)
        ax.plot(d.x, d.u, color=color, lw=1.25)
        ax.set(xlim=limits(waves.x, .01), ylim=limits(waves.u, .10), ylabel=name)
        sparse_ticks(ax, 5, 2)
        if i == 0:
            heading(ax, r"(b)  Pulse profiles  $u(x)$", align=True)
        if i < 2:
            ax.tick_params(axis="x", labelbottom=False)
        else:
            ax.set_xlabel(r"Position  $x$")
    write(fig, "hero_orbits",
          "The Van der Pol phase portrait at parameter six shows the adapted mesh "
          "boundaries as open circles. The single pulse, pair and triplet share "
          "the same position and amplitude scales.")


def collocation_convergence():
    conv = read("collocation_conv", "m M h err")
    layer = read("bl_adaptation", "kind x u err")
    fig = canvas(3.42)
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 2))
    a = fig.add_subplot(grid[:, 0])
    b = fig.add_subplot(grid[0, 1])
    c = fig.add_subplot(grid[1, 1], sharex=b)
    n = np.unique(conv.M)
    a.set_xscale("log", base=2)
    a.set_xticks(n, [f"{x:g}" for x in n])
    a.xaxis.set_minor_locator(NullLocator())
    log_axis(a, conv.err)
    for i, m in enumerate((2, 3, 4)):
        d = group(conv, "m", m)
        trace(a, d.M, d.err, i, rf"$m={m}$")
    a.set(xlabel=r"Intervals  $M$", ylabel="Nodal error")
    heading(a, "(a)  Bratu convergence", 3)
    # Show the profile on the whole interval and the positive interior
    # errors below it. An exactly attained value has no finite logarithm.
    interior = layer[(layer.x > 0) & (layer.x < 1)]
    log_axis(c, interior.err[interior.err > 0], 4)
    peaks = []
    for i, kind in ((1, "uniform"), (0, "adapted")):
        d = group(layer, "kind", kind)
        peaks.append(np.max(np.abs(d.err)))
        trace(b, d.x, d.u, i, kind.capitalize(), (i*250, 500), 3.)
        q = group(interior, "kind", kind)
        trace(c, q.x, np.where(q.err > 0, q.err, np.nan), i, None, 500, 3.)
    b.set(ylabel=r"Profile  $u$", yticks=[0, 1], ylim=(-.1, 1.1))
    b.tick_params(axis="x", labelbottom=False)
    c.set(xlabel=r"Position  $x$", ylabel="Absolute error", xticks=[0, .25, .5, .75, 1])
    heading(b, "(b)  Boundary layers at $M=32$", 2)
    write(fig, "collocation_convergence",
          "The Bratu errors compare polynomial degrees two, three and four. "
          "The lower right panel shows positive interior errors on the two grids. "
          f"At fixed interval count the largest boundary layer errors are {peaks[0]:.3g} "
          f"on the uniform grid and {peaks[1]:.3g} on the adapted grid.")


def spectral_vs_collocation():
    decay = read("spectral_decay", "series k coeff_abs")
    cond = read("ultraspherical_cond", "N cond_ultraspherical cond_cheb_dense")
    fig, a, b = pair(3.10)
    log_axis(a, decay.coeff_abs)
    for i, (series, label) in enumerate((("kdv_L5", r"$L=5$"), ("kdv_L25", r"$L=2.5$"),
                                         ("kink_odd", "Kink"))):
        part = group(decay, "series", series)
        trace(a, part.k, part.coeff_abs, i, label, max(1, len(part)//7), 3.1)
    a.set(xlabel=r"Mode index  $k$", ylabel=r"Coefficient magnitude  $|a_k|$")
    a.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    heading(a, "(a)  KdV pulses and an odd kink", 3, handlelength=1.25)
    b.set_xscale("log", base=2)
    b.set_xticks(cond.N, [f"{n:g}" for n in cond.N])
    b.xaxis.set_minor_locator(NullLocator())
    log_axis(b, np.r_[cond.cond_ultraspherical, cond.cond_cheb_dense])
    trace(b, cond.N, cond.cond_ultraspherical, 0, "Ultraspherical")
    trace(b, cond.N, cond.cond_cheb_dense, 1, "Collocation")
    b.set(xlabel=r"Basis size  $N$", ylabel="Condition number")
    heading(b, "(b)  Conditioning on a finite interval", 2)
    i = np.argmax(cond.N)
    write(fig, "spectral_vs_collocation",
          "The rational Chebyshev coefficients compare two KdV map scales with the odd kink. "
          f"At size {cond.N[i]:g} the ultraspherical condition number is "
          f"{cond.cond_ultraspherical[i]:.3g} and the dense collocation value is "
          f"{cond.cond_cheb_dense[i]:.3g}.")


def duffing_data():
    palc = read("duffing_palc", "omega amp")
    anm = read("duffing_anm", "omega amp is_fold")
    folds = anm[anm.is_fold == 1]
    if len(folds) != 2:
        raise ValueError("The Duffing response needs both measured fold points.")
    # Fold records can follow the continuation samples. Keep the order of
    # the regular points, including the return path in decreasing frequency.
    return palc, anm[anm.is_fold == 0], folds[np.argsort(folds.omega)]


def response(ax, palc, anm, folds, every=2):
    ax.plot(anm.omega, anm.amp, color=hs.NAVY, lw=1.55, label="ANM")
    ax.plot(palc.omega, palc.amp, "o", mfc="white", mec=hs.WINE, mew=.7,
            ms=2.6, markevery=every, label="PALC")
    ax.plot(folds.omega, folds.amp, "D", color=hs.TEAL, mec="white",
            mew=.65, ms=5.4, zorder=5, label="Folds")
    ax.set(xlabel=r"Angular frequency  $\omega$", ylabel="First harmonic amplitude")
    sparse_ticks(ax, 4, 5)


def hbm_duffing_breather():
    p, a, folds = duffing_data()
    data = read("kg_breather", "x t u")
    x, ix = np.unique(data.x, return_inverse=True)
    t, it = np.unique(data.t, return_inverse=True)
    field = np.full((len(t), len(x)), np.nan)
    field[it, ix] = data.u
    if field.size != len(data) or not np.isfinite(field).all():
        raise ValueError("The breather must have exactly one sample at every grid point.")
    fig, left, right = pair(3.03)
    response(left, p, a, folds)
    heading(left, "(a)  Forced Duffing response", 3, handlelength=1.1)
    extent = np.max(np.abs(field))
    phase = (t - t[0]) / (t[-1] - t[0])
    image = right.contourf(x, phase, field, levels=np.linspace(-extent, extent, 25),
                           cmap=hs.SIGNED_COLORMAP, vmin=-extent, vmax=extent)
    bar = hs.colorbar(fig, image, right, r"$u$", aspect=22, pad=.055,
                      ticks=[-extent, 0, extent], format="%.2g")
    bar.solids.set_rasterized(False)
    right.set(xlabel=r"Position  $x$", ylabel=r"Time  $t/T$", yticks=[0, .25, .5, .75, 1])
    right.xaxis.set_major_locator(MaxNLocator(4))
    heading(right, "(b)  Klein–Gordon breather", align=True)
    write(fig, "hbm_duffing_breather",
          f"Both continuation methods trace the Duffing response through folds at angular "
          f"frequencies {folds.omega[0]:.6f} and {folds.omega[1]:.6f}. The Klein–Gordon "
          "field over one period uses wine for negative displacement and navy for positive.")


def gap_data():
    d = read("lin_gap_sweep", "T1 xi1")
    return d[np.argsort(d.T1)]


def gap_plot(ax, d):
    scale, unit = scaled(d.xi1)
    zero_line(ax)
    ax.plot(d.T1, d.xi1/scale, color=hs.NAVY, lw=1.4)
    # Highlight measured brackets without presenting interpolants as roots.
    changes = np.flatnonzero(np.signbit(d.xi1[:-1]) != np.signbit(d.xi1[1:]))
    for i in changes:
        ax.axvspan(d.T1[i], d.T1[i+1], color=hs.SAND, lw=0, zorder=-2)
        ax.plot(d.T1[i:i+2], d.xi1[i:i+2]/scale, "o", ms=2.85,
                mec=hs.WINE, mfc="white", mew=.8)
    ax.set(xlabel=r"Separation  $T_1$", ylabel=r"Lin gap  $\xi_1$" + unit)
    sparse_ticks(ax, 4, 4)
    return changes


REV_LABELS = (r"$R_1$ crosses", r"$R_2$ approaches")
REV_DESCRIPTION = (
    "The even branch R1 crosses the Belyakov transition at minus two. "
    "The odd branch R2 approaches from the saddle-focus side only, "
    "ending at minus 1.4. "
)


def homoclinic_rev_kdv():
    branches = read("rev_branches", "branch P crest belyakov")
    kdv = read("kdv_orbit_flip", "x r_num r_exact adjoint_norm")
    gap = gap_data()
    fig = canvas(4.90)
    (a, b), (c, d) = fig.subplots(2, 2)
    for i, branch in enumerate(("R1", "R2")):
        part = group(branches, "branch", branch)
        trace(a, part.P, part.crest, i, REV_LABELS[i], max(1, len(part)//8))
    a.axvline(-2, color=hs.OCHRE, lw=1.15, ls=":", zorder=1)
    a.set(xlabel=r"Parameter  $P$", ylabel="Crest")
    sparse_ticks(a)
    heading(a, r"(a)  Reversible waves near $P=-2$", 2)
    b.plot(kdv.x, kdv.r_exact, color=hs.NAVY, lw=1.5, label="Exact")
    b.plot(kdv.x, kdv.r_num, "o", mec=hs.WINE, mfc="white", mew=.9,
           ms=3.6, markevery=max(1, len(kdv)//21), label="Computed")
    b.set(xlabel=r"Position  $x$", ylabel=r"Profile  $r$")
    sparse_ticks(b)
    heading(b, "(b)  Fifth-order KdV orbit flip", 2)
    changes = gap_plot(c, gap)
    heading(c, "(c)  Sign changes of the Lin gap")
    d.plot(kdv.x, kdv.adjoint_norm, color=hs.TEAL, lw=1.35)
    d.fill_between(kdv.x, 0, kdv.adjoint_norm, color=hs.TEAL, alpha=.12, lw=0)
    d.set(xlabel=r"Position  $x$", ylabel=r"Adjoint norm  $\|\psi\|$")
    sparse_ticks(d)
    heading(d, "(d)  Bounded KdV adjoint")
    write(fig, "homoclinic_rev_kdv",
          REV_DESCRIPTION +
          f"Shading identifies {len(changes)} measured sign changes of the Lin gap. "
          "The right panels compare the numerical KdV orbit with the exact profile and "
          "show the norm of its bounded adjoint.")


def prc_plot(ax, d):
    for i, (num, exact) in enumerate(((d.psi1_num, d.psi1_exact), (d.psi2_num, d.psi2_exact))):
        color = hs.SERIES[i]
        ax.plot(d.t, exact, color=color, ls=hs.DASHES[i], lw=1.25,
                label=rf"$\psi_{i+1}$")
        ax.plot(d.t, num, hs.MARKERS[i], mfc="white", mec=color, ms=3.25,
                markevery=(i, max(1, len(d)//13)), mew=.85)
    ax.set(xlabel=r"Time  $t$", ylabel="Phase response")
    sparse_ticks(ax)


def multisegment_variational():
    cycle = read("hybrid_cycle", "seg tau u1 u2")
    prc = read("stuart_landau_prc", "t psi1_num psi2_num psi1_exact psi2_exact")
    fig, a, b = pair(3.0)
    for i in (1, 2):
        d = group(cycle, "seg", i)
        color = hs.SERIES[i-1]
        a.plot(d.u1, d.u2, color=color, lw=1.6, ls=hs.DASHES[i-1], label=f"Segment {i}")
        a.plot(d.u1[0], d.u2[0], hs.MARKERS[i-1], ms=5., mfc="white", mec=color, mew=1.1)
        j = len(d)//2
        k = max(0, j-max(1, len(d)//15))
        a.annotate("", xy=(d.u1[j], d.u2[j]), xytext=(d.u1[k], d.u2[k]),
                   arrowprops=dict(arrowstyle="-|>", color=color, lw=1.25, shrinkB=0))
    a.set(xlabel=r"State  $u_1$", ylabel=r"State  $u_2$")
    sparse_ticks(a, 4, 4)
    heading(a, "(a)  Hybrid cycle", 2)
    prc_plot(b, prc)
    heading(b, "(b)  Stuart–Landau adjoint", 2)
    write(fig, "multisegment_variational",
          "Arrows follow the two segments of the hybrid cycle. Open symbols on "
          "the phase response curves compare both computed adjoint components "
          "with their exact time dependence.")


if __name__ == "__main__":
    for draw in (hero_orbits, collocation_convergence, spectral_vs_collocation,
                 hbm_duffing_breather, homoclinic_rev_kdv, multisegment_variational):
        draw()
