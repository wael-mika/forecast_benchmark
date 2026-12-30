"""Figures 1-5 -> paper/output/figures/Figure_<n>.pdf and .png.

Figures 2, 4 and 5 need only paper/results/. Figure 1 needs the GRDC catchments and Natural Earth;
Figure 3 needs the GRDC discharge, the feature frames and the published runs (see README).
Run: python -m paper.figures [1 2 3 4 5]
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import BoundaryNorm, ListedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrow, Patch, Rectangle

from paper import common as C
from paper import effects, maps, predictions, scores
from paper import style as S

OUT = C.OUTPUT / "figures"


# ------------------------------------------------------------------------------------------- Figure 1, study area
LABEL_OFFSET = {7: (-4, 3), 10: (5, -1), 18: (4, 4)}  # gauge number labels moved off the lines (points)


def figure1():
    g = C.gauges()
    x, y = maps.laea(g.lon.values, g.lat.values)
    slovakia = maps.project(maps.read_lines(C.NATURAL_EARTH / "ne_10m_admin_0_countries.geojson",
                                            lambda p: p["ADMIN"] == "Slovakia"))
    basins, extent = [], []
    for f in json.loads(C.BASINS.read_text())["features"]:
        gauge = str(int(f["attributes"]["grdc_no"]))
        if gauge in g.index:
            rings = maps.project([np.asarray(r) for r in f["geometry"]["rings"]])
            basins += [r for r in rings if np.ptp(r[:, 0]) + np.ptp(r[:, 1]) > 3e3]  # drop slivers
            if g.loc[gauge, "no"] not in (17, 20):  # Morava and Danube catchments run off the map
                extent += rings
    pts = np.vstack(extent + [np.column_stack([x, y])])
    pad, legend_space = 10e3, 22e3
    bb = (pts[:, 0].min() - pad, pts[:, 0].max() + pad, pts[:, 1].min() - pad, pts[:, 1].max() + pad + legend_space)
    others = maps.clip(maps.project(maps.read_lines(C.NATURAL_EARTH / "ne_10m_admin_0_countries.geojson",
                                                    lambda p: p["ADMIN"] != "Slovakia")), bb)
    rivers = maps.clip(maps.project(maps.read_lines(C.NATURAL_EARTH / "ne_10m_rivers_lake_centerlines.geojson")
                                    + maps.read_lines(C.NATURAL_EARTH / "ne_10m_rivers_europe.geojson")), bb)
    w, h = bb[1] - bb[0], bb[3] - bb[2]
    fig = S.figure(190 * h / w + 4)
    ax = fig.add_subplot()
    ax.set(xlim=bb[:2], ylim=bb[2:], aspect="equal", xticks=[], yticks=[])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.6)
    ax.add_collection(LineCollection(others, colors="#b5b5b5", linewidths=0.5, linestyles=(0, (2, 1.2)), zorder=1))
    ax.add_collection(PolyCollection(slovakia, facecolors="#f4f4f2", edgecolors="none", zorder=0))
    ax.add_collection(LineCollection(slovakia, colors="black", linewidths=0.8, zorder=4))
    ax.add_collection(LineCollection(basins, colors="#6f6f6f", linewidths=0.35, zorder=2))
    ax.add_collection(LineCollection(rivers, colors="#5b8fc7", linewidths=0.6, zorder=3))
    lq = np.log10(g.mean_q.values)

    def size(q):  # marker area grows with log mean discharge
        return (2.5 + 5.5 * (np.log10(q) - lq.min()) / (lq.max() - lq.min())) ** 2

    ax.scatter(x, y, s=size(g.mean_q.values), c=[S.REGIME_COLOR[r] for r in g.regime], edgecolors="black",
               linewidths=0.4, zorder=6)
    for xi, yi, n in zip(x, y, g.no):
        dx, dy = LABEL_OFFSET.get(n, (4, 3))
        ax.annotate(str(n), (xi, yi), xytext=(dx, dy), textcoords="offset points", fontsize=S.TICK, zorder=7,
                    ha="left" if dx >= 0 else "right", va="bottom" if dy >= 0 else "top")
    x0, y0 = bb[0] + 0.745 * w, bb[2] + 0.05 * h  # scale bar, lower right
    for k, colour in ((0, "black"), (50e3, "white")):
        ax.add_patch(Rectangle((x0 + k, y0), 50e3, 2.2e3, facecolor=colour, edgecolor="black", lw=0.5, zorder=8))
    for k, t in ((0, "0"), (50e3, "50"), (100e3, "100")):
        ax.text(x0 + k, y0 + 4e3, t, ha="center", va="bottom", fontsize=S.TICK, zorder=8)
    ax.text(x0 + 109e3, y0 + 4e3, "km", ha="left", va="bottom", fontsize=S.TICK, zorder=8)
    p0, p1 = np.array(maps.laea(21.59, 47.82)), np.array(maps.laea(21.59, 47.82 + 0.12))  # true north at the arrow
    v = (p1 - p0) / np.linalg.norm(p1 - p0) * 14e3
    xa, ya = x0 + 4e3, y0 + 20e3
    ax.add_patch(FancyArrow(xa, ya, v[0], v[1], width=1.2e3, head_width=5e3, head_length=5e3,
                            length_includes_head=True, color="black", zorder=8))
    ax.text(xa + v[0] * 1.05, ya + v[1] * 1.05, "N", ha="center", va="bottom", fontsize=S.LABEL, zorder=8)
    handles = [Line2D([], [], ls="", marker="o", ms=5, mfc=S.REGIME_COLOR[k], mec="black", mew=0.4,
                      label=S.REGIME_LABEL[k]) for k in ("mixed", "snowmelt-dominated")]
    handles += [Line2D([], [], ls="", marker="o", ms=np.sqrt(size(q)), mfc="white", mec="black", mew=0.4,
                       label=f"{q:,} m³/s") for q in (2, 20, 200, 2000)]
    lg = ax.legend(handles=handles, loc="upper left", ncol=6, bbox_to_anchor=(0.0, 1.0), borderaxespad=0.4,
                   handletextpad=0.2, columnspacing=0.9, frameon=True, framealpha=1, borderpad=0.3)
    lg.get_frame().set_edgecolor("none")
    lg.set_zorder(9)
    return S.save(fig, OUT / "Figure_1")


# ------------------------------------------------------------------------------- Figure 2, error reduction by gauge
def figure2():
    g, s = C.gauges(), scores.load()
    by_flashiness = g.sort_values("flashiness", ascending=False).index.tolist()
    order = [x for x in by_flashiness if x not in C.EARLY_GAUGES] + [x for x in by_flashiness if x in C.EARLY_GAUGES]
    cols = [f"{m}@2" for m in C.MODELS] + [None, "ridge_arx@2"]  # None: empty column before the regression
    er = s[s.arm.isin([c for c in cols if c])].groupby(["arm", "unique_id", "horizon"]).er.mean()
    vmin, vmax = min(-20.0, np.floor(er[er.index.get_level_values("horizon") != 2].min() / 10) * 10), 60.0
    norm = TwoSlopeNorm(vcenter=0, vmin=vmin, vmax=vmax)
    cmap = colormaps["RdBu"].copy()
    cmap.set_bad("white")
    split = len(order) - len(C.EARLY_GAUGES) - 0.5  # line above the five early gauges
    fig = S.figure(104)
    gs = fig.add_gridspec(1, 5, width_ratios=[0.45, 9.6, 0.45, 9.6, 0.45])
    strips = []
    for k, lead in enumerate((1, 3)):
        strip, ax = fig.add_subplot(gs[0, 2 * k]), fig.add_subplot(gs[0, 2 * k + 1])
        z = np.array([[np.nan if c is None else er.loc[(c, x, lead)] for c in cols] for x in order])
        im = ax.imshow(np.ma.masked_invalid(z), cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
        ax.axhline(split, color="black", lw=1.2)
        names = ["Linear, per gauge" if c == "ridge_arx@2" else C.LABEL[c.split("@")[0]] for c in cols if c]
        ax.set_xticks([i for i, c in enumerate(cols) if c], names, rotation=90)
        ax.set_yticks([])
        regime = np.array([[0 if g.loc[x, "regime"] == "mixed" else 1] for x in order])
        strip.imshow(regime, cmap=ListedColormap([S.REGIME_COLOR["mixed"], S.REGIME_COLOR["snowmelt-dominated"]]),
                     norm=BoundaryNorm([-0.5, 0.5, 1.5], 2), aspect="auto", interpolation="nearest")
        strip.axhline(split, color="black", lw=1.2)
        strip.set_xticks([])
        strip.set_yticks(range(len(order)), [f"{g.loc[x, 'no']}*" if x in C.EARLY_GAUGES else str(g.loc[x, "no"])
                                             for x in order])
        for a in (ax, strip):
            a.tick_params(length=0)
            for sp in a.spines.values():
                sp.set_visible(False)
        strips.append(strip)
    strips[0].set_ylabel("Station")
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[0, 4]), ticks=np.arange(vmin, vmax + 1, 20))
    cb.set_label("Error reduction (%)")
    cb.outline.set_linewidth(0.6)
    fig.legend(handles=[Line2D([], [], ls="", marker="s", ms=4.5, mfc=S.REGIME_COLOR[k], mec="none",
                               label=S.REGIME_LABEL[k]) for k in ("mixed", "snowmelt-dominated")],
               loc="outside upper right", ncol=2)
    S.panel_letters(strips)
    return S.save(fig, OUT / "Figure_2")


# ------------------------------------------------------------------------------------------ Figure 3, four floods
FLOODS = [("6144300", "2018-04-02"), ("6142551", "2024-09-15"), ("6144350", "2021-05-19"), ("6142200", "2024-09-18")]
LINES = [("xgboost_scaled", "XGBoost", S.MODEL_COLOR["xgboost_scaled"]), ("lstm", "LSTM", S.MODEL_COLOR["lstm"]),
         ("ridge_arx", "Linear regression (per gauge)", S.RIDGE_COLOR)]
MONTHS = "January February March April May June July August September October November December".split()


def _flood_data(gauges):
    """Seed-mean forecasts (wide, by gauge, lead and target day), seed range of XGBoost and LSTM, observations."""
    parts = [predictions.published(m, 2, s).assign(model=m, seed=s)
             for m in ("xgboost_scaled", "lstm") for s in C.SEEDS]
    parts.append(predictions.reference("ridge_arx").assign(model="ridge_arx", seed=0))
    p = pd.concat(parts, ignore_index=True)
    p = p[p.unique_id.isin(gauges)].assign(target_ds=lambda d: d.forecast_origin_ds + pd.to_timedelta(d.horizon, "D"))
    keys = ["unique_id", "horizon", "target_ds"]
    mean = p.groupby(keys + ["model"]).y_pred.mean().unstack("model")
    mean["current_y"] = p.groupby(keys).current_y.first()
    spread = p[p.model != "ridge_arx"].groupby(["model"] + keys).y_pred.agg(["min", "max"])
    f = pd.read_parquet(C.FRAMES[2], columns=["unique_id", "ds", "y", "era5_precipitation_sum_lag_0"])
    f = f.astype({"unique_id": str}).assign(ds=pd.to_datetime(f.ds))
    obs = f[f.unique_id.isin(gauges)].rename(columns={"y": "Q", "era5_precipitation_sum_lag_0": "P"})
    return mean, spread, obs.set_index(["unique_id", "ds"]).sort_index()


def _flood_panel(ax, gauge, peak, lead, mean, spread, obs):
    lo, hi = peak - pd.Timedelta(days=7), peak + pd.Timedelta(days=7)
    m = mean.loc[(gauge, lead)].loc[lo:hi]
    days = (m.index - peak).days
    q = obs.Q.loc[gauge].loc[lo:hi]
    ax.axvline(0, color="0.85", lw=0.5, zorder=0)
    ax.plot((q.index - peak).days, q.values, **S.OBSERVED, zorder=6)
    ax.plot(days, m.current_y.values, **S.PERSISTENCE, zorder=3)
    for model, _, colour in LINES:
        if model != "ridge_arx":
            r = spread.loc[(model, gauge, lead)].reindex(m.index)
            ax.fill_between(days, r["min"].values, r["max"].values, color=colour, alpha=0.18, lw=0, zorder=2)
        ax.plot(days, m[model].values, color=colour, lw=1.0, zorder=5)
    ax.set_xlim(-7.4, 7.4)
    ax.set_xticks([-6, -3, 0, 3, 6])
    values = np.concatenate([q.values, m[[k for k, _, _ in LINES] + ["current_y"]].to_numpy().ravel()])
    return np.nanmax(values), np.nanmin(values)


def _rain(ax, gauge, peak, obs, p_axis, ticks):
    """ERA5 precipitation hanging from the top of the panel (axis inverted, shared scale)."""
    p = obs.P.loc[gauge].loc[peak - pd.Timedelta(days=7): peak + pd.Timedelta(days=7)]
    a2 = ax.twinx()
    a2.bar((p.index - peak).days, p.values, width=0.75, color=S.RAIN_COLOR, alpha=0.75, lw=0, zorder=1)
    a2.set_ylim(p_axis, 0)
    a2.set_xlim(ax.get_xlim())
    a2.spines["right"].set_visible(ticks)
    a2.spines["top"].set_visible(False)
    if ticks:
        step = 10 if p_axis / 3 <= 60 else 20
        a2.set_yticks(np.arange(step, p_axis / 3 + 0.1, step))
        a2.set_ylabel("Precipitation (mm)", labelpad=2)
        a2.yaxis.set_label_coords(1.18, 0.70)
    else:
        a2.set_yticks([])
    ax.set_zorder(a2.get_zorder() + 1)
    ax.patch.set_visible(False)


def figure3():
    g = C.gauges()
    mean, spread, obs = _flood_data(sorted({x for x, _ in FLOODS}))
    fig = S.figure(112)
    axs = fig.subplots(2, len(FLOODS))
    p_max = max(obs.P.loc[x].loc[pd.Timestamp(d) - pd.Timedelta(days=7): pd.Timestamp(d) + pd.Timedelta(days=7)].max()
                for x, d in FLOODS)
    for c, (gauge, day) in enumerate(FLOODS):
        peak = pd.Timestamp(day)
        top, bottom = axs[0, c], axs[1, c]
        ext = [_flood_panel(ax, gauge, peak, lead, mean, spread, obs) for ax, lead in ((top, 1), (bottom, 3))]
        ymax, ymin = max(e[0] for e in ext), min(e[1] for e in ext)
        base = 0 if ymin < 0.35 * ymax else ymin * 0.85
        top.set_ylim(base, base + (ymax - base) * 1.55)  # room for the rain bars
        bottom.set_ylim(base, base + (ymax - base) * 1.12)
        _rain(top, gauge, peak, obs, 3.0 * p_max, ticks=(c == len(FLOODS) - 1))
        river = g.loc[gauge, "river"]
        name = f"{river} at {g.loc[gauge, 'station']}" if river == "Váh" else river
        top.set_title(f"({'abcd'[c]}) {name}, {MONTHS[peak.month - 1]} {peak.year}", loc="left", fontsize=S.LABEL,
                      fontweight="bold", pad=3)
        if c == 0:
            top.set_ylabel("1 day ahead\nDischarge (m$^3$ s$^{-1}$)")
            bottom.set_ylabel("3 days ahead\nDischarge (m$^3$ s$^{-1}$)")
        top.tick_params(labelbottom=False)
        bottom.set_xlabel("Days from peak")
    handles = [Line2D([], [], **S.OBSERVED, label="Observed"), Line2D([], [], **S.PERSISTENCE, label="Persistence")]
    handles += [Line2D([], [], color=colour, lw=1.0, label=label) for _, label, colour in LINES]
    handles += [Patch(facecolor="0.5", alpha=0.3, lw=0, label="Seed range"),
                Patch(facecolor=S.RAIN_COLOR, alpha=0.75, lw=0, label="ERA5 precipitation")]
    fig.legend(handles=handles, loc="outside upper center", ncol=len(handles))
    return S.save(fig, OUT / "Figure_3")


# --------------------------------------------------------------------------------- Figure 4, effects of changes
def figure4():
    v = effects.load()
    rows = [r for r in dict.fromkeys(v.row) if r != "Linear regression (per gauge)"]
    y = {r: -i for i, r in enumerate(rows)}
    fig = S.figure(92)
    axs = fig.subplots(1, 2, sharey=True)
    for ax, lead, title in zip(axs, (1, 3), ("(a) One day ahead", "(b) Three days ahead")):
        x = v[v.lead == lead].set_index("row")
        ax.axvline(x.loc["Linear regression (per gauge)", "after"], color="black", ls=(0, (1, 1.5)), lw=0.9, zorder=1)
        for r in rows:
            z, c = x.loc[r], S.CHANGE_COLOR[x.loc[r, "kind"]]
            if z.tested:  # 'before' plus the 95% interval of the change
                ax.hlines(y[r], z.before + z.ci_low, z.before + z.ci_high, color=c, lw=4.5, alpha=0.25, zorder=1)
            ax.plot([z.before, z.after], [y[r], y[r]], color=c, lw=1.2, zorder=2)
            ax.plot(z.before, y[r], ls="", marker="o", ms=4.2, color="0.6", mec="0.6", zorder=3)
            filled = z.clear or not z.tested
            ax.plot(z.after, y[r], ls="", marker="o" if z.tested else "s", ms=5, color=c, mfc=c if filled else "white",
                    mew=1.1, zorder=4)
            if isinstance(z.gauges_improved, str):
                ax.text(1.0, y[r], z.gauges_improved, transform=ax.get_yaxis_transform(), ha="right", va="center",
                        fontsize=S.TICK, color="0.25")
        ax.set_xlim(0, 39)
        ax.set_xticks([0, 10, 20, 30])
        ax.spines["bottom"].set_bounds(0, 30)
        ax.set_xlabel("Error reduction (%)")
        ax.set_title(title, loc="left", fontsize=S.PANEL, fontweight="bold", pad=4)
        ax.grid(axis="x", color="#e6e6e6", lw=0.4)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axs[0].set_yticks([y[r] for r in rows], rows)
    axs[0].set_ylim(-len(rows) + 0.5, 0.6)
    handles = [Line2D([], [], ls="", marker="o", ms=4.2, color="0.6", label="Before"),
               Line2D([], [], ls="", marker="o", ms=5, color="0.25", label="After, clear improvement"),
               Line2D([], [], ls="", marker="o", ms=5, color="0.25", mfc="white", mew=1.1, label="After, not clear"),
               Line2D([], [], ls="", marker="s", ms=5, color="0.25", label="Not tested"),
               Line2D([], [], color="0.25", lw=4.5, alpha=0.25, label="Before + 95% interval of the change"),
               Line2D([], [], color="black", ls=(0, (1, 1.5)), lw=0.9, label="Linear regression (per gauge)")]
    fig.legend(handles=handles, loc="outside upper center", ncol=6, columnspacing=0.8, handletextpad=0.6)
    return S.save(fig, OUT / "Figure_4")


# ------------------------------------------------------------------------------------ Figure 5, memory of inputs
VARS_A = ["P", "T2m", "logQ", "SM1", "SM2", "SM3", "SM4"]
VARS_B = ["P", "SM1", "SM2", "SM3", "SM4"]
LARGE = {17: ("Morava", (0, 7), "center", "bottom"), 18: ("Bodrog", (2, -7), "center", "top"),
         19: ("Váh–Šaľa", (6, 0), "left", "center"), 20: ("Danube", (-4, -7), "center", "top")}


def _quartiles(df, col):
    return df.groupby("lag")[col].quantile([0.25, 0.5, 0.75]).unstack()


def figure5():
    acf = pd.read_csv(C.RESULTS / "memory_acf.csv")
    ccf = pd.read_csv(C.RESULTS / "memory_ccf.csv")
    change = pd.read_csv(C.RESULTS / "memory_change.csv")
    rain = pd.read_csv(C.RESULTS / "heavy_rain.csv")
    fig = S.figure(68)
    a, b, c, d = fig.subplots(1, 4, gridspec_kw={"width_ratios": [1, 1, 0.9, 1]})
    a.axhline(1 / np.e, color="0.45", lw=0.6, ls=(0, (1, 1.5)), zorder=1)  # e-folding level
    b.axhline(0, color="0.45", lw=0.6, zorder=1)
    b.axvline(0, color="0.45", lw=0.6, zorder=1)
    for ax, df, col, variables in ((a, acf, "acf", VARS_A), (b, ccf, "ccf", VARS_B)):
        for v in variables:  # median and interquartile range over the gauges
            q = _quartiles(df[(df.variable == v) & (df.lag <= 90)].dropna(subset=[col]), col)
            ax.fill_between(q.index, q[0.25], q[0.75], color=S.VARIABLE_COLOR[v], alpha=0.18, lw=0, zorder=2)
            ax.plot(q.index, q[0.5], color=S.VARIABLE_COLOR[v], lw=1.0, zorder=3)
    a.set(xlim=(0, 90), xticks=[0, 30, 60, 90], xlabel="Lag (days)", ylabel="Autocorrelation of anomalies (–)")
    b.set(xlim=(-60, 60), xticks=[-60, -30, 0, 30, 60], xlabel="Lag k (days; k > 0:\nvariable leads)",
          ylabel="Correlation with log discharge (–)")
    jitter = np.random.default_rng(0)
    for i, v in enumerate(VARS_A):
        r = change[change.variable == v].sd_change_3d_over_sd.dropna().to_numpy()
        c.plot(i + jitter.uniform(-0.18, 0.18, len(r)), r, ls="", marker="o", ms=2.2, color=S.VARIABLE_COLOR[v],
               alpha=0.8, mew=0, zorder=2)
        c.hlines(np.median(r), i - 0.3, i + 0.3, color="black", lw=1.2, zorder=3)
    c.set_xticks(range(len(VARS_A)), ["P", "T", "log Q", "SM1", "SM2", "SM3", "SM4"], rotation=90)
    c.set_xlim(-0.6, len(VARS_A) - 0.4)
    c.set_ylabel("SD(3-day change) / SD(anomaly) (–)")
    large = rain.area_km2 > 10000
    for sel, marker, colour in ((~large, "o", "#4477AA"), (large, "D", "#CC6677")):  # diamonds: > 10,000 km2
        d.plot(rain.rising_day2_pct[sel], rain.gain_h3[sel], ls="", marker=marker, ms=4, color=colour, mew=0, zorder=3)
    for _, r in rain[large].iterrows():
        label, offset, ha, va = LARGE[int(r.no)]
        d.annotate(label, (r.rising_day2_pct, r.gain_h3), xytext=offset, textcoords="offset points", ha=ha, va=va,
                   fontsize=S.TICK)
    d.set(xlim=(0, 100), xticks=[0, 25, 50, 75, 100], ylim=(0, 12), yticks=[0, 3, 6, 9, 12],
          xlabel="Still rising two days after\nheavy rain (% of events)", ylabel="Gain from weather, day 3 (% points)")
    labels = {"P": "Precipitation (P)", "T2m": "Air temperature (T)", "logQ": "Log discharge (log Q)",
              "SM1": "SM1 0–7 cm", "SM2": "SM2 7–28 cm", "SM3": "SM3 28–100 cm", "SM4": "SM4 100–289 cm"}
    fig.legend(handles=[Line2D([], [], color=S.VARIABLE_COLOR[v], lw=1.0, label=labels[v]) for v in VARS_A],
               loc="outside upper center", ncol=7)
    S.panel_letters([a, b, c, d], shift=False)
    return S.save(fig, OUT / "Figure_5")


FIGURES = {1: figure1, 2: figure2, 3: figure3, 4: figure4, 5: figure5}

if __name__ == "__main__":
    for n in [int(a) for a in sys.argv[1:]] or FIGURES:
        print(f"Figure {n}", FIGURES[n]())
