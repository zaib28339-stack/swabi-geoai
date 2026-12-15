"""Agreement between WaPOR v3 and MODIS MOD16 evapotranspiration over Swabi cropland (cf. Weerasinghe et al. 2020).

WaPOR has not been validated against field measurements in Khyber Pakhtunkhwa, and no flux tower exists here.
The best available check is agreement with an independent satellite product built with a different method:
MOD16A2GF (Penman-Monteith with MODIS inputs, 500 m, 8-day). Both are reduced to monthly mean daily ET (mm/day)
per 1 km cropland cell over the same cropland pixels, 2018-2024, and compared:

  seasonal r   correlation of the monthly series (seasonal cycle and anomalies together)
  anomaly r    correlation after removing each product's own monthly climatology per cell; this is the part
               the water-stress index uses (relative ET anomalies), so it matters most here
  bias         mean WaPOR minus MOD16, mm/day and as a share of MOD16

Reported for irrigated and rain-fed cells separately (src/water.irrigated_status). Agreement is not
validation: two products can share an error. The products can also differ widely in level (MOD16 is far lower
here), so timing (the correlations) matters more than bias for the water-stress index, which uses anomalies.

    python -m src.wapor_check
"""
import json

import numpy as np
import pandas as pd

import config as C

MOD16_CSV = C.RAW / "mod16_grid.csv"
OUT_JSON = C.OUT / "metrics_wapor_check.json"
FIG = C.OUT / "figures" / "wapor_vs_mod16.png"
FIRST, LAST = "2018-01-01", "2024-12-31"


# ---------------------------------------------------------------- daily allocation (unit-tested)
def wapor_period_days(start):
    """Length of the WaPOR dekad starting on `start` (days 1, 11, 21; the third runs to month end)."""
    s = pd.to_datetime(start)
    nxt = np.where(s.dt.day < 21, s + pd.to_timedelta(10, "D"), s + pd.offsets.MonthBegin(1))
    return (pd.to_datetime(nxt) - s).dt.days.values


def mod16_period_days(start):
    """Length of the MOD16 8-day composite starting on `start` (the last one of a year stops on 31 Dec)."""
    s = pd.to_datetime(start)
    year_end = pd.to_datetime(s.dt.year.astype(str) + "-12-31")
    return np.minimum(8, (year_end - s).dt.days.values + 1)


def monthly_mean(df, value, days):
    """Per cell and month: mean over days of a per-period daily rate (each period's rate fills its days)."""
    d = df.loc[df.index.repeat(days), ["cell_id", "start", value]].copy()
    d["day"] = d["start"] + pd.to_timedelta(d.groupby(level=0).cumcount(), "D")
    d = d[(d.day >= FIRST) & (d.day <= LAST)]
    d["month"] = d.day.dt.to_period("M")
    return d.groupby(["cell_id", "month"])[value].mean()


def cell_agreement(m):
    """m: DataFrame indexed (cell_id, month) with columns wapor, mod16 -> per-cell agreement metrics."""
    m = m.dropna().reset_index()
    m["moy"] = m.month.dt.month
    for c in ("wapor", "mod16"):
        m[c + "_anom"] = m[c] - m.groupby(["cell_id", "moy"])[c].transform("mean")
    g = m.groupby("cell_id")
    out = pd.DataFrame({
        "n_months": g.size(),
        "seasonal_r": g.apply(lambda x: x.wapor.corr(x.mod16), include_groups=False),
        "anomaly_r": g.apply(lambda x: x.wapor_anom.corr(x.mod16_anom), include_groups=False),
        "bias_mm_day": g.apply(lambda x: (x.wapor - x.mod16).mean(), include_groups=False),
        "mod16_mean": g.mod16.mean(), "wapor_mean": g.wapor.mean()})
    out["rel_bias"] = out.bias_mm_day / out.mod16_mean
    return out


def summarise(a):
    q = lambda s: [round(float(v), 3) for v in s.quantile([0.25, 0.5, 0.75])]
    return dict(cells=int(len(a)), seasonal_r_quartiles=q(a.seasonal_r), anomaly_r_quartiles=q(a.anomaly_r),
                bias_mm_day_median=round(float(a.bias_mm_day.median()), 3),
                rel_bias_median=round(float(a.rel_bias.median()), 3),
                share_cells_anomaly_r_above_0_5=round(float((a.anomaly_r > 0.5).mean()), 3))


def load_aeti():
    """WaPOR AETI (mm/day) per cell and dekad, cleaned as src.water.load does (rescaled from x10 integers,
    cells kept only if relative ET exists for over 80 % of dekads); kept separate so this check runs without
    the forecasting stack (PyTorch) that src.water imports."""
    w = pd.read_csv(C.WAPOR_CSV).dropna(subset=["aeti", "ret"])
    for c in ("aeti", "ret"):
        if w[c].median() > 15:
            w[c] = w[c] / 10.0
    w["start"] = pd.to_datetime(w["start"])
    w["re"] = (w["aeti"] / w["ret"].clip(lower=0.1)).clip(0, 1.5)
    piv = w.pivot_table(index="start", columns="cell_id", values="re")
    keep = piv.columns[piv.notna().mean() > 0.8]
    return w[w.cell_id.isin(keep)][["cell_id", "start", "aeti"]].dropna().reset_index(drop=True)


def run(make_figure=True):
    w = load_aeti()
    wap = monthly_mean(w, "aeti", wapor_period_days(w.start)).rename("wapor")
    m = pd.read_csv(MOD16_CSV).dropna(subset=["et"])
    m["start"] = pd.to_datetime(m["start"])
    m = m[m.cell_id.isin(w.cell_id.unique())].reset_index(drop=True)
    days = mod16_period_days(m.start)
    m["et_day"] = m["et"] / days                                  # mm per composite -> mm/day
    mod = monthly_mean(m, "et_day", days).rename("mod16")
    both = pd.concat([wap, mod], axis=1, join="inner")
    a = cell_agreement(both)
    cells = pd.read_csv(C.PROC / "water_cells.csv")[["cell_id", "irrigated"]]
    a = a.join(cells.set_index("cell_id"), how="left")
    district = both.groupby(level="month").mean()
    res = dict(period=[FIRST, LAST], months=int(both.index.get_level_values("month").nunique()),
               district_monthly_r=round(float(district.wapor.corr(district.mod16)), 3),
               all_cells=summarise(a),
               irrigated=summarise(a[a.irrigated == True]),           # noqa: E712 (column holds bools)
               rain_fed=summarise(a[a.irrigated == False]),           # noqa: E712
               note="agreement with an independent product, not validation against field data")
    OUT_JSON.write_text(json.dumps(res, indent=2))
    a.round(4).to_csv(C.OUT / "wapor_check_cells.csv")
    print(json.dumps(res, indent=2))
    if make_figure:
        figure(district, a)
    return res


WAPOR_C, MOD16_C = "#1f5fa8", "#8c8c8c"                 # focal product, comparator
IRR_C, RF_C = "#2a9d8f", "#d08c2c"                       # irrigated, rain-fed (not a red-green pair)


def figure(district, a, path=FIG):
    """a: district-mean monthly ET from both products; b: per-cell anomaly correlation by irrigation status."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left",
                         "savefig.dpi": 400, "savefig.bbox": "tight", "xtick.direction": "out",
                         "ytick.direction": "out"})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={"width_ratios": [2.3, 1]})
    t = district.index.to_timestamp()
    ax1.plot(t, district.mod16, color=MOD16_C, lw=1.0, label="MODIS MOD16")
    ax1.plot(t, district.wapor, color=WAPOR_C, lw=1.6, label="WaPOR v3")
    ax1.set_ylabel("Actual ET (mm/day)")
    ax1.set_title("Swabi cropland, monthly mean of all cells")
    ax1.legend(loc="upper left", ncol=2, handlelength=1.5)
    ax1.set_ylim(0, max(district.max()) * 1.18)
    ax1.margins(x=0.01)
    groups = [("Irrigated", a[a.irrigated == True].anomaly_r.dropna(), IRR_C),   # noqa: E712
              ("Rain-fed", a[a.irrigated == False].anomaly_r.dropna(), RF_C)]  # noqa: E712
    bp = ax2.boxplot([g[1] for g in groups], widths=0.55, patch_artist=True, showfliers=False,
                     medianprops=dict(color="black", lw=1.4), whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8))
    for patch, (_, _, c) in zip(bp["boxes"], groups):
        patch.set(facecolor=c, alpha=0.55, edgecolor=c, lw=0.8)
    ax2.set_xticks([1, 2], [f"{n}\nn = {len(v)} cells" for n, v, _ in groups])
    ax2.axhline(0, color="#bbbbbb", lw=0.6, zorder=0)
    ax2.set_ylabel("Anomaly correlation (r)")
    ax2.set_title("Per-cell agreement, 2018-2024")
    lo = min(float(min(line.get_ydata())) for line in bp["whiskers"])          # keep every whisker in view
    ax2.set_ylim(min(-0.1, lo - 0.05), 1.0)
    fig.tight_layout(w_pad=2.0)
    fig.canvas.draw()                      # panel letters above each y-axis label, level with the titles
    to_fig = fig.transFigure.inverted()
    for ax, letter in ((ax1, "a"), (ax2, "b")):
        lab = ax.yaxis.label.get_window_extent().transformed(to_fig)
        tit = ax.title.get_window_extent().transformed(to_fig)
        fig.text(lab.x0, tit.y0, letter, fontweight="bold", fontsize=10, va="bottom", ha="left")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    return fig


if __name__ == "__main__":
    run()
