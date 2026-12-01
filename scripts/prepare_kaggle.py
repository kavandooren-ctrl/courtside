"""Trim the Kaggle 'Historical NBA Data and Player Box Scores' files into data/ for the repo.

Run from the courtside folder:  python scripts/prepare_kaggle.py <folder with the Kaggle files>
- data/kaggle_team*.csv.gz    : TeamStatistics, games from 2013-10-01
- data/kaggle_player*.csv.gz  : PlayerStatistics, games from 2013-10-01
- data/kaggle_pbp*.parquet    : PlayByPlay, games from 2022-10-01 (zstd)
Any output over 95 MB is split by season (season = year in which it starts, Oct-Sep).
"""
import os, sys
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

SRC = sys.argv[1]
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
LIMIT = 95 * 1024 * 1024


def season_of(dates):  # pandas Series of datetimes -> "2013-14"
    y = dates.dt.year - (dates.dt.month < 10)
    return y.astype(str) + "-" + ((y + 1) % 100).astype(str).str.zfill(2)


def write_csv(df, name):
    path = os.path.join(OUT, f"{name}.csv.gz")
    df.to_csv(path, index=False, compression="gzip")
    if os.path.getsize(path) <= LIMIT:
        return [path]
    os.remove(path)
    paths = []
    for s, part in df.groupby(season_of(pd.to_datetime(df["gameDateTimeEst"])), sort=True):
        p = os.path.join(OUT, f"{name}_{s}.csv.gz")
        part.to_csv(p, index=False, compression="gzip"); paths.append(p)
    return paths


def do_csv(src, name):
    df = pd.read_csv(os.path.join(SRC, src), low_memory=False)
    d = pd.to_datetime(df["gameDateTimeEst"], errors="coerce")
    df = df[d >= "2013-10-01"]
    return write_csv(df, name), df


def do_pbp():
    t = pq.read_table(os.path.join(SRC, "PlayByPlay.parquet"),
                      filters=[("gameDateTimeEst", ">=", "2022-10-01")])
    path = os.path.join(OUT, "kaggle_pbp.parquet")
    pq.write_table(t, path, compression="zstd")
    if os.path.getsize(path) <= LIMIT:
        return [path], t
    os.remove(path)
    dates = pd.to_datetime(pd.Series(t.column("gameDateTimeEst").to_pylist()), errors="coerce")
    seasons = season_of(dates)
    paths = []
    for s in sorted(seasons.dropna().unique()):
        mask = pa.array((seasons == s).to_numpy())
        part = t.filter(mask)
        p = os.path.join(OUT, f"kaggle_pbp_{s}.parquet")
        pq.write_table(part, p, compression="zstd")
        if os.path.getsize(p) > LIMIT:  # still too big: split season into two halves by date
            os.remove(p)
            sd = dates[(seasons == s).to_numpy()].reset_index(drop=True)
            cut = sd.sort_values().iloc[len(sd) // 2]
            for tag, m in [("a", sd < cut), ("b", sd >= cut)]:
                pp = os.path.join(OUT, f"kaggle_pbp_{s}{tag}.parquet")
                pq.write_table(part.filter(pa.array(m.to_numpy())), pp, compression="zstd")
                paths.append(pp)
        else:
            paths.append(p)
    return paths, t


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    report = []
    for src, name in [("TeamStatistics.csv", "kaggle_team"), ("PlayerStatistics.csv", "kaggle_player")]:
        paths, df = do_csv(src, name)
        report.append((name, paths, len(df), list(df.columns)))
        del df
    paths, t = do_pbp()
    report.append(("kaggle_pbp", paths, t.num_rows, t.column_names))
    for name, paths, n, cols in report:
        print(f"\n== {name}: {n:,} rows, {len(cols)} columns")
        for p in paths:
            print(f"   {os.path.relpath(p, os.path.dirname(OUT))}  {os.path.getsize(p) / 1e6:.1f} MB")
        print("   columns:", ", ".join(cols))
