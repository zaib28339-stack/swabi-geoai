"""What drove the 2022 and 2025 floods, and how unusual was the rain (context for the cross-event test)?

Machine-learning flood models transfer best between events with similar mechanisms (Pakdehi et al. 2024).
From daily CHIRPS rainfall (data/raw/chirps_jun_sep.csv, notebook 04) this summarises, for 1 July to 10
September of every year 2000-2025, the season's total over the valley and over Swabi, the wettest 3 days over
the valley, and the wettest single day at any CHIRPS pixel in Swabi (CHIRPS is ~5 km, so local cloudbursts are
smoothed), and ranks 2022 and 2025 among the 26 years.

    python -m src.event_drivers
"""
import json

import pandas as pd

import config as C

CHIRPS_CSV = C.RAW / "chirps_jun_sep.csv"
OUT_JSON = C.OUT / "metrics_event_drivers.json"
WINDOW = ("07-01", "09-10")
EVENT_YEARS = (2022, 2025)


def season_table(d):
    """One row per year: rainfall measures over the WINDOW."""
    d = d.copy()
    d["date"] = pd.to_datetime(d["date"])
    md = d.date.dt.strftime("%m-%d")
    d = d[(md >= WINDOW[0]) & (md <= WINDOW[1])].sort_values("date")
    rows = []
    for y, g in d.groupby(d.date.dt.year):
        rows.append(dict(year=int(y), days=int(len(g)),
                         valley_total_mm=float(g.valley_mean.sum()), swabi_total_mm=float(g.swabi_mean.sum()),
                         valley_max_3day_mm=float(g.valley_mean.rolling(3).sum().max()),
                         swabi_max_1day_pixel_mm=float(g.swabi_max.max()),
                         swabi_wettest_day=g.loc[g.swabi_max.idxmax(), "date"].strftime("%Y-%m-%d")))
    return pd.DataFrame(rows).set_index("year")


def rank_years(t, years=EVENT_YEARS):
    """Rank (1 = wettest) and percentile of each event year for every measure, among complete years."""
    full = t[t.days == t.days.max()]
    out = {}
    for y in years:
        if y not in full.index:
            out[int(y)] = "incomplete or missing season"
            continue
        r = {}
        for c in [c for c in t.columns if c.endswith("_mm")]:
            r[c] = dict(value=round(float(full.loc[y, c]), 1), rank=int((full[c] > full.loc[y, c]).sum() + 1),
                        of=int(len(full)), median_all_years=round(float(full[c].median()), 1))
        r["swabi_wettest_day"] = full.loc[y, "swabi_wettest_day"]
        out[int(y)] = r
    return out


def run():
    t = season_table(pd.read_csv(CHIRPS_CSV))
    res = dict(window=f"{WINDOW[0]} to {WINDOW[1]}", years=[int(t.index.min()), int(t.index.max())],
               source="CHIRPS daily (UCSB-CHG/CHIRPS/DAILY), valley and Swabi means, Swabi pixel maximum",
               events=rank_years(t))
    OUT_JSON.write_text(json.dumps(res, indent=2))
    t.round(1).to_csv(C.OUT / "event_rain_by_year.csv")
    print(json.dumps(res["events"], indent=2))
    return res


if __name__ == "__main__":
    run()
