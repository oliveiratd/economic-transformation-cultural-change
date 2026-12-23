import argparse
import sys
import os
import venv
import subprocess
from importlib import metadata
from pathlib import Path

BASE = Path(__file__).resolve().parent
PINS = {"numpy": "2.2.6", "pandas": "2.2.3", "scipy": "1.15.3",
        "statsmodels": "0.14.5"}

MIN_DOCS_PER_YEAR = 1
FRAC = 0.55
IT = 0
SAVE_SMOOTHED = False
FIGSIZE = (16, 9)
FS = 20
X_COL, Y_COL = "to_year", "jsd"


def bootstrap():
    version = sys.version_info[:2]
    if not (3, 10) <= version <= (3, 13):
        sys.exit("Use Python 3.10–3.13 for these package versions (prefer 3.13).")
    env = BASE / f".jsd-env-{version[0]}.{version[1]}"
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if Path(sys.prefix).resolve() != env.resolve():
        if not python.is_file():
            print("Creating private Python environment:", env, flush=True)
            venv.create(env, with_pip=True)
        raise SystemExit(subprocess.call([str(python), str(Path(__file__).resolve()), *sys.argv[1:]]))

    pins = PINS
    def installed(name):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None

    if any(installed(k) != v for k, v in pins.items()):
        specs = [f"{k}=={v}" for k, v in pins.items()]
        print("Installing dependencies into", env, flush=True)
        cmd = [sys.executable, "-m", "pip", "--disable-pip-version-check"]
        try:
            subprocess.run(cmd + ["install", *specs], check=True)
            subprocess.run(cmd + ["check"], check=True)
        except subprocess.CalledProcessError:
            sys.exit("Setup failed. Check the pip message above and access to PyPI, then rerun.")
        if any(installed(k) != v for k, v in pins.items()):
            sys.exit("Version check failed. Inspect the private environment with python -m pip list.")


def kl_div(p, q):
    mask = p > 0
    return np.sum(p[mask] * np.log2(p[mask] / q[mask]))

def js_divergence(p, q):
    m = 0.5 * (p + q)
    return 0.5 * kl_div(p, m) + 0.5 * kl_div(q, m)

def normalize(v):
    s = v.sum()
    return v / s if s > 0 else np.ones_like(v) / len(v)


def write_matlab_script(script_path: str) -> None:
    script = """% Keep this script and jsd.mat together.
folder = fileparts(mfilename('fullpath'));

data = load(fullfile(folder, 'jsd.mat'));

fig = figure('Units', 'inches', 'Position', [1 1 data.fig_width data.fig_height]);
plot(data.x, data.y, 'LineWidth', 3);

xlabel('Year', 'FontSize', data.fs);
ylabel('Jensen-Shannon Divergence', 'FontSize', data.fs);
set(gca, 'FontSize', data.fs);
title('');
set(fig, 'Color', 'w');

savefig(fig, fullfile(folder, 'jsd.fig'));
"""
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(script)


def compute_jsd(DOCS_CSV, OUT_CSV):
    df = pd.read_csv(DOCS_CSV)

    if "year" not in df.columns:
        raise RuntimeError(f"'year' column not found in {DOCS_CSV}")

    topic_cols = [c for c in df.columns if c.startswith("topic_")]
    if len(topic_cols) == 0:
        raise RuntimeError("No topic_* columns found. Expected topic_0..topic_9 in docs_with_topics.csv")

    # Keep only rows with a valid year
    df = df[pd.notnull(df["year"])].copy()
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df = df[pd.notnull(df["year"])].copy()
    df["year"] = df["year"].astype(int)

   
    yearly = (
        df.groupby("year")[topic_cols]
          .mean()
          .reset_index()
          .sort_values("year")
    )

    # Doc count per year 
    counts = df.groupby("year").size().rename("n_docs").reset_index()
    yearly = yearly.merge(counts, on="year", how="left")

    # Filter sparse years
    yearly = yearly[yearly["n_docs"] >= MIN_DOCS_PER_YEAR].reset_index(drop=True)

    print("Years retained:", yearly["year"].min(), "→", yearly["year"].max())
    print("Number of years:", len(yearly))
    print("MIN_DOCS_PER_YEAR =", MIN_DOCS_PER_YEAR)


    rows = []

    years = yearly["year"].values

    if len(years) < 2:
        raise RuntimeError("Not enough years to compute JSD (need at least 2).")

    for i in range(len(yearly) - 1):
        y0 = int(years[i])
        y1 = int(years[i + 1])

        p = normalize(yearly.loc[i, topic_cols].values.astype(float))
        q = normalize(yearly.loc[i + 1, topic_cols].values.astype(float))

        jsd = js_divergence(p, q)

        rows.append({
            "from_year": y0,
            "to_year": y1,
            "year_gap": y1 - y0,
            "jsd": jsd,
            "n_docs_from": int(yearly.loc[i, "n_docs"]),
            "n_docs_to": int(yearly.loc[i + 1, "n_docs"]),
        })

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)
    print("Saved JSD data:", OUT_CSV)

    # Optional quick note about gaps
    max_gap = out["year_gap"].max()
    if max_gap > 1:
        print(f"Note: there are gaps in years (max gap = {max_gap}). JSD is computed between consecutive AVAILABLE years.")


def smooth_and_export(csv_path, folder):
    from scipy.io import savemat
    from statsmodels.nonparametric.smoothers_lowess import lowess

    MAT_PATH = folder / "jsd.mat"
    M_SCRIPT_PATH = folder / "jsd_make_fig.m"
    SMOOTHED_PATH = folder / f"jsd_lowess_unweighted_frac{FRAC}.csv"
    # Preserve the original CSV round trip before LOWESS.
    df = pd.read_csv(csv_path)
    required_u = [X_COL, Y_COL]
    missing_u = [c for c in required_u if c not in df.columns]
    if missing_u:
        raise KeyError(
            f"Missing required column(s): {missing_u}\nAvailable columns: {list(df.columns)}"
        )

    df_u = df.copy()
    df_u[X_COL] = pd.to_numeric(df_u[X_COL], errors="coerce")
    df_u[Y_COL] = pd.to_numeric(df_u[Y_COL], errors="coerce")
    df_u = df_u.dropna(subset=[X_COL, Y_COL]).sort_values(X_COL).reset_index(drop=True)

    x_u = df_u[X_COL].to_numpy(float)
    y_u = df_u[Y_COL].to_numpy(float)

    low_u = lowess(endog=y_u, exog=x_u, frac=FRAC, it=IT, return_sorted=True)
    x_smooth_u, y_smooth_u = low_u[:, 0], low_u[:, 1]

    # MATLAB export
    savemat(
        MAT_PATH,
        {
            "x": np.asarray(x_smooth_u, dtype=np.float64).reshape(-1, 1),
            "y": np.asarray(y_smooth_u, dtype=np.float64).reshape(-1, 1),
            "frac": np.array([[FRAC]], dtype=np.float64),
            "it": np.array([[IT]], dtype=np.int32),
            "fs": np.array([[FS]], dtype=np.float64),
            "fig_width": np.array([[FIGSIZE[0]]], dtype=np.float64),
            "fig_height": np.array([[FIGSIZE[1]]], dtype=np.float64),
        },
        do_compression=False,
        oned_as="column",
    )
    print("Saved MATLAB data:", MAT_PATH)

    write_matlab_script(M_SCRIPT_PATH)
    print("Saved MATLAB rebuild script:", M_SCRIPT_PATH)

    if SAVE_SMOOTHED:
        out = pd.DataFrame({X_COL: x_smooth_u, f"{Y_COL}_lowess": y_smooth_u})
        out.to_csv(SMOOTHED_PATH, index=False)
        print("Saved smoothed values to:", SMOOTHED_PATH)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, help="Per-play LDA topic CSV")
    parser.add_argument("--out", type=Path, help="Output directory")
    args = parser.parse_args()
    docs = args.docs or BASE / "out_lda" / "docs_with_topics.csv"
    if not docs.is_file():
        parser.error(f"Missing {docs}. Run lda.py first or use --docs PATH.")
    folder = args.out or docs.parent
    folder.mkdir(exist_ok=True, parents=True)
    bootstrap()
    global np, pd
    import numpy as np
    import pandas as pd

    csv_path = folder / "jsd_lda_topics_over_time_yearly.csv"
    compute_jsd(docs, csv_path)
    smooth_and_export(csv_path, folder)


if __name__ == "__main__":
    main()
