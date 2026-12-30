# Dr. Denys Dutykh (WaterWaveLab, https://waterwavelab.org)
"""Plot eight tutorial figures and four measured sequences with matching vector frames."""

from draw import (REV_DESCRIPTION, REV_LABELS, canvas, duffing_data, gap_data,
                  gap_plot, group, heading, limits, log_axis, pair, prc_plot,
                  read, response, scaled, sparse_ticks, trace, write, zero_line)
from style import docs, hs, np, plt
from anim_helper import fig_to_rgb, save_gif
from matplotlib.ticker import MaxNLocator


def frames(key, columns):
    """Retain whole measured frames in the order given by their frame IDs."""
    rows = read(key, columns)
    ids, first = np.unique(rows.frame, return_index=True)
    if len(ids) > 40:
        # Thin only the interiors, preserving both ends of every Lin bracket
        # and the repeated spatial root in the reversible-wave sweep.
        keep = np.zeros(len(ids), dtype=bool)
        keep[[0, -1]] = True
        if "xi1" in rows.dtype.names:
            edges = np.flatnonzero(np.diff(np.signbit(rows.xi1[first])))
            keep[edges] = keep[edges + 1] = True
        if "P" in rows.dtype.names:
            keep[np.argmin(abs(rows.P[first]+2))] = True
        candidates = np.flatnonzero(~keep)
        drop = np.linspace(0, len(candidates)-1, len(ids)-40+2)[1:-1]
        ids = np.delete(ids, candidates[np.rint(drop).astype(int)])
    return [group(rows, "frame", n) for n in ids]


def sequence(data, field):
    return np.array([d[field][0] for d in data])


def periodic_stuart_vdp(data):
    fig, a, b = pair(3.1)
    t = np.linspace(0, 2*np.pi, 321)
    radius = .5
    a.plot(radius*np.cos(t), radius*np.sin(t), color=hs.NAVY, lw=1.5,
           label=r"$r=1/2$")
    a.plot([0, radius], [0, 0], color=hs.OCHRE, ls=hs.DASHES[1], lw=1.2)
    a.plot(radius, 0, "o", color=hs.WINE, ms=4.2, label=r"$t=0,\;2\pi$")
    a.set(xlim=(-.61, .61), ylim=(-.61, .61), aspect="equal", xticks=[-.5, 0, .5],
          yticks=[-.5, 0, .5], xlabel=r"State  $u_1$", ylabel=r"State  $u_2$")
    heading(a, "(a)  Stuart–Landau cycle", 2)
    for i, d in enumerate((data[0], data[len(data)//2], data[-1])):
        b.plot(d.u1, d.u2, lw=1.3, color=hs.SERIES[i], ls=hs.DASHES[i],
               label=rf"$\mu={d.mu[0]:.2g}$")
    b.set(xlabel=r"Displacement  $u_1$", ylabel=r"Velocity  $u_2$")
    sparse_ticks(b, 4, 5)
    heading(b, "(b)  Van der Pol cycles", 3, handlelength=1.12, columnspacing=.82)
    write(fig, "tut_periodic_stuart_vdp",
          "The exact Stuart–Landau circle has radius one half and period two pi. "
          f"Van der Pol phase portraits show how the cycle changes as the parameter "
          f"increases from {data[0].mu[0]:g} to {data[-1].mu[0]:g}.")


def periodic_adapt_floquet(data):
    pendulum = read("tut_periodic_pendulum", "theta0 T_num T_exact unfolding_abs")
    fig = canvas(4.85)
    (a, b), (c, d) = fig.subplots(2, 2)
    last = data[-1]
    a.plot(last.tau, last.u1, color=hs.NAVY, lw=1.4)
    bp = last.is_bp == 1
    a.plot(last.tau[bp], last.u1[bp], "o", mec=hs.TEAL, mfc="white", ms=3.4,
           mew=.85, label="Mesh boundaries")
    a.set(xlabel=r"Phase  $\tau$", ylabel=r"Displacement  $u_1$", xlim=(-.025, 1.025))
    sparse_ticks(a, 4, 4)
    heading(a, rf"(a)  Van der Pol mesh at $\mu={last.mu[0]:g}$", 1)
    mu, multiplier = sequence(data, "mu"), np.abs(sequence(data, "floquet_nt"))
    log_axis(b, multiplier)
    trace(b, mu, multiplier, 1, "Contracting mode", max(1, len(data)//9))
    b.set(xlabel=r"Parameter  $\mu$", ylabel=r"Floquet magnitude  $|\rho|$")
    heading(b, "(b)  Contraction over one cycle", 1)
    c.plot(pendulum.theta0, pendulum.T_exact, color=hs.NAVY, lw=1.45, label="Exact")
    c.plot(pendulum.theta0, pendulum.T_num, "o", mfc="white", mec=hs.WINE, ms=3.6,
           mew=.85, markevery=max(1, len(pendulum)//12), label="Computed")
    c.set(xlabel=r"Initial angle  $\theta_0$  (rad)", ylabel=r"Period  $T$")
    sparse_ticks(c, 4, 4)
    heading(c, "(c)  Conservative pendulum", 2)
    if np.any(pendulum.unfolding_abs):
        log_axis(d, pendulum.unfolding_abs, 4)
    trace(d, pendulum.theta0, pendulum.unfolding_abs, 2, "Unfolding",
          max(1, len(pendulum)//12))
    d.set(xlabel=r"Initial angle  $\theta_0$  (rad)", ylabel=r"Coefficient  $|\lambda|$")
    d.xaxis.set_major_locator(MaxNLocator(4))
    heading(d, "(d)  Artificial forcing", 1)
    write(fig, "tut_periodic_adapt_floquet",
          "Open circles mark the Van der Pol mesh beside the measured nontrivial "
          f"Floquet multiplier, which falls to {multiplier[-1]:.5g} at parameter {mu[-1]:g}. "
          "The lower panels compare pendulum periods against the "
          f"exact values and show the unfolding magnitude up to {max(pendulum.unfolding_abs):.3g}.")


def spectral_kdv_scale():
    d = read("tut_spectral_scale", "L crest_err tail_ratio")
    fig, a, b = pair()
    for ax, y, title, ylabel in (
            (a, d.crest_err, "(a)  KdV crest accuracy", r"Crest error  $|u(0)-c|$"),
            (b, d.tail_ratio, "(b)  Spectral resolution", "Tail ratio")):
        log_axis(ax, y)
        trace(ax, d.L, y, 0, None, max(1, len(d)//12), 2.8)
        for scale, marker, color in ((2.5, "s", hs.WINE), (5., "D", hs.TEAL)):
            idx = np.isclose(d.L, scale)
            ax.axvline(scale, color=color, lw=.9, ls=":", zorder=1)
            ax.plot(d.L[idx], np.where(y[idx] > 0, y[idx], ax.get_yticks()[0]),
                    marker, ms=5.5, mfc=color, mec="white", mew=.65, zorder=4,
                    label=rf"$L={scale:g}$")
        ax.set(xlabel=r"Map scale  $L$", ylabel=ylabel)
        ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
        heading(ax, title, 2, handlelength=1.1)
    j = np.argmin(d.crest_err)
    write(fig, "tut_spectral_kdv_scale",
          "The same 32 even rational Chebyshev modes give different KdV crest errors "
          "and tail ratios as the map scale changes. The two guides mark scales 2.5 and 5. "
          f"The smallest measured crest error is {d.crest_err[j]:.3g} at scale {d.L[j]:g}.")


def hbm_duffing_folds():
    palc, anm, folds = duffing_data()
    fig, a, b = pair()
    response(a, palc, anm, folds)
    response(b, palc, anm, folds, every=1)
    lo, hi = folds.omega
    zoom = limits(folds.omega, .45)
    a.axvspan(*zoom, color=hs.SAND, lw=0, zorder=-1)
    heading(a, "(a)  Duffing frequency response", 3, handlelength=1.1)
    for x in folds.omega:
        b.axvline(x, color=hs.TEAL, lw=.85, ls=":", zorder=1)
    b.set(xlim=zoom, ylim=limits(folds.amp, .45))
    b.set_xticks(folds.omega, [f"{x:.6f}" for x in folds.omega])
    heading(b, "(b)  The two folds", 3, handlelength=1.1)
    write(fig, "tut_hbm_duffing_folds",
          "The shaded frequency interval is enlarged on the right. Both methods "
          f"follow the returning branch between folds at {lo:.6f} and {hi:.6f}. "
          "Open circles are PALC samples, the solid curve follows ANM and diamonds mark folds.")


def homoclinic_projection():
    d = read("tut_homoclinic_truncation", "T err_proj err_clamp")
    t = d["T"]
    fig, a, b = pair()
    log_axis(a, np.r_[d.err_proj, d.err_clamp])
    trace(a, t, d.err_clamp, 1, "Clamped")
    trace(a, t, d.err_proj, 0, "Projection")
    a.set(xlabel=r"Half-length  $T$", ylabel="Truncation error")
    heading(a, "(a)  KdV boundary conditions", 2)
    # An exact zero in the denominator has no finite improvement factor.
    ok = d.err_proj > 0
    gain = d.err_clamp[ok] / d.err_proj[ok]
    log_axis(b, gain)
    trace(b, t[ok], gain, 2, "Clamped / projected")
    b.set(xlabel=r"Half-length  $T$", ylabel="Error ratio")
    heading(b, "(b)  Gain from projection", 1)
    for ax in (a, b):
        ax.xaxis.set_major_locator(MaxNLocator(5))
    write(fig, "tut_homoclinic_projection",
          "The KdV truncation errors compare clamped endpoints with Beyn projection "
          f"at the same half-length. The largest measured ratio of the clamped error "
          f"to the projection error is {gain.max():.3g}.")


def homoclinic_rev_kdv():
    rev = read("rev_branches", "branch P crest belyakov")
    kdv = read("kdv_orbit_flip", "x r_num r_exact adjoint_norm")
    fig, a, b = pair()
    zero_line(a)
    a.axvline(-2, color=hs.OCHRE, ls=":", lw=1.1, zorder=1)
    # The tests coincide on the shared range. Put the R2 symbols halfway
    # between the R1 markers so both samples remain visible.
    even, odd = (group(rev, "branch", branch) for branch in ("R1", "R2"))
    trace(a, even.P, even.belyakov, 0, REV_LABELS[0], 5)
    a.plot(odd.P, odd.belyakov, "s", mfc="white", mec=hs.WINE, ms=3.6,
           mew=.85, markevery=(1, 5), label=REV_LABELS[1])
    a.set(xlabel=r"Parameter  $P$", ylabel="Belyakov test")
    sparse_ticks(a, 5, 4)
    heading(a, r"(a)  Transition at $P=-2$", 2)
    err = np.abs(kdv.r_num - kdv.r_exact)
    if np.any(err):
        log_axis(b, err, 4)
    trace(b, kdv.x, err, 0, "Absolute difference", max(1, len(err)//12), 3.1)
    b.set(xlabel=r"Position  $x$", ylabel=r"Profile error  $|r-r_{\rm exact}|$")
    b.xaxis.set_major_locator(MaxNLocator(4))
    heading(b, "(b)  KdV orbit-flip accuracy", 1)
    write(fig, "tut_homoclinic_rev_kdv",
          REV_DESCRIPTION +
          "The two Belyakov tests coincide over their shared parameter range. "
          f"The largest absolute error in the fifth-order KdV orbit-flip profile is "
          f"{err.max():.3g} relative to the exact solution.")


def segments(ax, d):
    for i, (v, name) in enumerate(((d.u_left, "Left"), (d.u_right, "Right"))):
        ax.plot(d.x, v, lw=1.38, color=hs.SERIES[i], ls=hs.DASHES[i], label=name)


def multipulse_lin_gap(data):
    gap = gap_data()
    fig, a, b = pair()
    changes = gap_plot(a, gap)
    heading(a, "(a)  Brackets for pulse pairs", align=True)
    separation = sequence(data, "T1")
    if len(changes):
        first = changes[0]
        target = np.mean(gap.T1[first:first+2])
        idx = np.argmin(abs(separation - target))
    else:
        idx = np.argmin(abs(sequence(data, "xi1")))
    d = data[idx]
    zero_line(b)
    segments(b, d)
    b.set(xlabel=r"Position  $x$", ylabel=r"Profile  $u$")
    sparse_ticks(b)
    heading(b, rf"(b)  Initial pulses at $T_1={separation[idx]:.3f}$", 2)
    write(fig, "tut_multipulse_lin_gap",
          "Shaded brackets mark sign changes between successive measured gaps. "
          f"The right panel shows the two initial pulses at separation "
          f"{separation[idx]:.5g}. The corrected open orbit has a gap of {d.xi1[0]:.3g}.")


def multipulse_variational():
    prc = read("stuart_landau_prc", "t psi1_num psi2_num psi1_exact psi2_exact")
    d = read("tut_multipulse_sens", "precision err")
    fig, a, b = pair(3.12)
    prc_plot(a, prc)
    heading(a, "(a)  Stuart–Landau phase response", 2)
    log_axis(b, d.err)
    for i, error in enumerate(d.err):
        pos = error if error else b.get_yticks()[0]
        color = (hs.WINE, hs.OCHRE, hs.TEAL, hs.NAVY)[i]
        b.vlines(i, b.get_ylim()[0], pos, lw=1.5, color=color)
        b.plot(i, pos, hs.MARKERS[i], ms=5.2, mec=color, mfc="white", mew=1.3)
    b.set(xlim=(-.5, len(d)-.5), xlabel="Working precision", ylabel="Sensitivity error")
    b.set_xticks(np.arange(len(d)), d.precision, rotation=24, ha="right")
    heading(b, "(b)  Parameter sensitivity", align=True)
    write(fig, "tut_multipulse_variational",
          "Open markers compare measured Stuart–Landau adjoints against the two "
          "exact component curves. The sensitivity errors by arithmetic type are "
          + ", ".join(f"{k} {v:.3g}" for k, v in zip(d.precision, d.err)) + ".")


# Every GIF frame is a tile with two linked views. The four tiles in the
# manual use the identical physical dimensions, axes and measured samples.
TILE_HEIGHT = 2.52


def tile(fig, side, cell):
    row, col = divmod(cell, side)

    def axes(y, h):
        return fig.add_axes([(col + .176)/side, (side-1-row+y)/side, .767/side, h/side],
                            facecolor=hs.PAPER)

    main, track = axes(.495, .332), axes(.147, .141)
    for ax in (main, track):
        ax.tick_params(axis="both", labelsize=7.45, pad=1.7, length=2.4)
        ax.xaxis.labelpad = 1.0
        ax.yaxis.labelpad = 2.0
        sparse_ticks(ax, 4, 3 if ax is main else 2)
    return main, track


def label(ax, title, badge, color=hs.NAVY):
    ax.text(0., 1.28, title, ha="left", va="center", transform=ax.transAxes,
            color=hs.INK, fontsize=8.7)
    ax.text(1., 1.28, badge, ha="right", va="center", transform=ax.transAxes,
            color=color, fontsize=8.3,
            bbox=dict(boxstyle="round,pad=.28", fc=hs.PAPER, ec=hs.MIST, lw=.75))


def cursor(ax, abscissa, values, i, color=hs.TEAL):
    ax.plot(abscissa, values, color=hs.MIST, lw=1.3)
    ax.plot(abscissa[:i+1], values[:i+1], color=hs.NAVY, lw=1.3)
    ax.plot(abscissa[i], values[i], "o", ms=5., color=color, mec=hs.PAPER, mew=.75)
    ax.set(xlim=limits(abscissa, .035), ylim=limits(values, .16))


def movie(key, count, snapshots, render, description, *, cyclic=False):
    """Use a fixed frame of reference and check every rendered set of axes."""
    path = docs / "figures" / (key + ".gif")
    if len(set(snapshots)) != 4 or not all(0 <= i < count for i in snapshots):
        raise ValueError(f"{key} needs four distinct measured frames")
    with plt.rc_context({"axes.labelsize": 8., "figure.facecolor": hs.PAPER,
                         "axes.facecolor": hs.PAPER}):
        for dpi in (210, 180, 155):
            fig = plt.figure(figsize=(hs.WIDTH/2, TILE_HEIGHT), dpi=dpi, layout="none")
            rgb = []
            for i in range(count):
                fig.clear()
                render(*tile(fig, 1, 0), i)
                problems = hs.check_overlaps(fig)
                if problems:
                    raise ValueError(f"{key}, frame {i}: {problems}")
                frame = fig_to_rgb(fig)
                # Keep antialiasing at the paper boundary from shifting
                # the background by one RGB level during GIF quantisation.
                paper = frame[0, 0].copy()
                frame[np.all(frame >= paper - 5, axis=2)] = paper
                rgb.append(frame)
            plt.close(fig)
            save_gif(rgb, path, fps=12.5, end_hold_ms=0 if cyclic else 550,
                     max_colors=64, dither=False)
            if path.stat().st_size < 500_000:
                break
        else:
            raise ValueError(f"{key}.gif exceeds the 500 kB size limit")
        print(f"{key}.gif   {count} frames   {path.stat().st_size:,} bytes   zero overlaps")
        fig = plt.figure(figsize=(hs.WIDTH, 2*TILE_HEIGHT), layout="none")
        for cell, i in enumerate(snapshots):
            render(*tile(fig, 2, cell), i)
        write(fig, key, description)


def periodic_anim(data):
    mu, period = sequence(data, "mu"), sequence(data, "period")
    xlim = limits(np.concatenate([d.u1 for d in data]))
    ylim = limits(np.concatenate([d.u2 for d in data]))

    def render(a, b, i):
        v = data[i]
        mask = v.is_bp == 1
        a.plot(v.u1, v.u2, color=hs.NAVY, lw=1.35)
        a.plot(v.u1[mask], v.u2[mask], "o", mec=hs.TEAL, mfc=hs.PAPER, ms=2.65, mew=.7)
        a.set(xlim=xlim, ylim=ylim, xlabel=r"Displacement  $u_1$", ylabel=r"Velocity  $u_2$")
        label(a, "Van der Pol cycle", rf"$\mu={mu[i]:.2f}$")
        cursor(b, mu, period, i)
        b.set(xlabel=r"Parameter  $\mu$", ylabel=r"Period  $T$")

    movie("tut_periodic_anim", len(data), np.rint(np.linspace(0, len(data)-1, 4)).astype(int),
          render, "Four measured Van der Pol cycles on fixed phase axes. The open circles "
          "mark mesh boundaries. The lower dot follows the period as the parameter increases.")


def spectral_hbm_anim(data):
    phase = sequence(data, "t_frac")
    x = data[0].x
    if not all(np.array_equal(d.x, x) for d in data):
        raise ValueError("Use a common spatial grid for the breather frames.")
    field = np.stack([d.u for d in data])
    peak = np.abs(field).max()
    site = np.argmax(np.abs(field).max(axis=0))
    # Close the time trace at one period. Do not duplicate the GIF endpoint.
    time = np.r_[phase, phase[0]+1]
    trace_at_site = np.r_[field[:, site], field[0, site]]

    def render(a, b, i):
        u = field[i]
        zero_line(a)
        for positive, color in ((True, hs.NAVY), (False, hs.WINE)):
            a.fill_between(x, 0, u, where=(u >= 0 if positive else u <= 0),
                           interpolate=True, color=color, alpha=.17, lw=0)
        color = hs.NAVY if u[site] >= 0 else hs.WINE
        a.plot(x, u, color=color, lw=1.55)
        a.plot(x[site], u[site], "o", ms=4.7, mfc=hs.PAPER, mec=color, mew=1.15)
        a.set(xlim=limits(x, .035), ylim=(-1.14*peak, 1.14*peak),
              xlabel=r"Position  $x$", ylabel=r"Field  $u$")
        label(a, "Klein–Gordon breather", rf"$t/T={phase[i]:.2f}$", color)
        zero_line(b)
        cursor(b, time, trace_at_site, i, color)
        b.set(xlabel=r"Time  $t/T$", ylabel=r"Site value", xticks=[0, .25, .5, .75, 1])

    choose = [np.argmin(abs(phase-t)) for t in (0., .25, .5, .85)]
    movie("tut_spectral_hbm_anim", len(data), choose, render,
          f"Four phases of one Klein–Gordon breather period. The open marker at "
          f"position {x[site]:g} and the moving dot on the time trace show the same "
          "displacement. Wine indicates negative excursions and navy positive ones.",
          cyclic=True)


def homoclinic_anim(data):
    p = sequence(data, "P")
    freq = np.maximum(np.abs(sequence(data, "im1")), np.abs(sequence(data, "im2")))
    xlim = limits(np.concatenate([d.x for d in data]), .01)
    ylim = limits(np.concatenate([d.u for d in data]), .08)

    def render(a, b, i):
        d = data[i]
        color = hs.NAVY if p[i] < -2 else hs.WINE if p[i] > -2 else hs.OCHRE
        zero_line(a)
        a.plot(d.x, d.u, color=color, lw=1.5)
        a.fill_between(d.x, 0, d.u, color=color, lw=0, alpha=.12)
        a.set(xlim=xlim, ylim=ylim, xlabel=r"Position  $x$", ylabel=r"Profile  $u$")
        label(a, r"Reversible $R_1$ wave", rf"$P={p[i]:.2f}$", color)
        b.axvline(-2, color=hs.OCHRE, lw=1., ls=":", zorder=0)
        cursor(b, p, freq, i, color)
        b.set(xlabel=r"Parameter  $P$", ylabel=r"$|\mathrm{Im}\,\lambda|$")

    j = int(np.argmin(abs(p+2)))
    choose = [0, j, (j+len(data)-1)//2, len(data)-1]
    movie("tut_homoclinic_anim", len(data), choose, render,
          "Four reversible wave profiles across the Belyakov transition. The lower "
          "trace follows the magnitude of the imaginary part of the spatial eigenvalues. "
          "The dotted guide marks the transition at minus two.")


def multipulse_anim(data):
    t, gap = sequence(data, "T1"), sequence(data, "xi1")
    scale, unit = scaled(gap)
    xlim = limits(np.concatenate([d.x for d in data]), .01)
    ylim = limits(np.concatenate([np.r_[d.u_left, d.u_right] for d in data]), .08)

    def render(a, b, i):
        zero_line(a)
        segments(a, data[i])
        a.set(xlim=xlim, ylim=ylim, xlabel=r"Position  $x$", ylabel=r"Profile  $u$")
        label(a, "Initial pulse pair", rf"$T_1={t[i]:.3f}$")
        zero_line(b)
        cursor(b, t, gap/scale, i, hs.WINE if gap[i] < 0 else hs.TEAL)
        b.set(xlabel=r"Separation  $T_1$", ylabel=r"$\xi_1$" + unit, yticks=[-.3, .3])

    # Keep frames on either side of both sign changes when available.
    crossings = np.flatnonzero(np.signbit(gap[:-1]) != np.signbit(gap[1:]))
    choose = np.rint(np.linspace(0, len(data)-1, 4)).astype(int)
    if len(crossings) >= 2 and crossings[1] > crossings[0]+1:
        i, j = crossings[:2]
        choose = [i, i+1, j, j+1]
    movie("tut_multipulse_anim", len(data), choose, render,
          "The initial pulses in navy and dashed wine move apart. The lower point "
          "follows the Lin gap of the corrected open orbit at the same separation. "
          "The horizontal line marks zero gap.")


def main():
    periodic = frames("tut_periodic_branch", "frame mu period floquet_nt tau u1 u2 is_bp")
    breather = frames("tut_hbm_breather_frames", "frame t_frac x u")
    rev = frames("tut_homoclinic_rev_frames", "frame P re1 im1 re2 im2 x u")
    pulses = frames("tut_multipulse_frames", "frame T1 xi1 x u_left u_right")
    periodic_stuart_vdp(periodic)
    periodic_adapt_floquet(periodic)
    spectral_kdv_scale()
    hbm_duffing_folds()
    homoclinic_projection()
    homoclinic_rev_kdv()
    multipulse_lin_gap(pulses)
    multipulse_variational()
    periodic_anim(periodic)
    spectral_hbm_anim(breather)
    homoclinic_anim(rev)
    multipulse_anim(pulses)


if __name__ == "__main__":
    main()
