import sys
import os
import venv
import subprocess
from importlib import metadata
from pathlib import Path

BASE = Path(__file__).resolve().parent
PINS = {"numpy": "2.2.6", "pandas": "2.2.3", "scipy": "1.15.3",
        "matplotlib": "3.10.8", "scikit-learn": "1.6.1"}


def bootstrap():
    version = sys.version_info[:2]
    if not (3, 10) <= version <= (3, 13):
        sys.exit("Use Python 3.10–3.13 for these package versions (prefer 3.13).")
    env = BASE / f".lda-env-{version[0]}.{version[1]}"
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if Path(sys.prefix).resolve() != env.resolve():
        if not python.is_file():
            print("Creating private Python environment:", env, flush=True)
            venv.create(env, with_pip=True)
        raise SystemExit(subprocess.call([str(python), str(Path(__file__).resolve()), *sys.argv[1:]]))

    def installed(name):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None

    if any(installed(k) != v for k, v in PINS.items()):
        specs = [f"{k}=={v}" for k, v in PINS.items()]
        print("Installing dependencies into", env, flush=True)
        cmd = [sys.executable, "-m", "pip", "--disable-pip-version-check"]
        try:
            subprocess.run(cmd + ["install", *specs], check=True)
            subprocess.run(cmd + ["check"], check=True)
        except subprocess.CalledProcessError:
            sys.exit("Setup failed. Check the pip message above and access to PyPI, then rerun.")
        if any(installed(k) != v for k, v in PINS.items()):
            sys.exit("Version check failed. Inspect the private environment with python -m pip list.")


if __name__ == "__main__":
    bootstrap()


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.io import savemat
from sklearn.metrics.pairwise import cosine_distances
from sklearn.manifold import MDS

CSV = "out_lda/docs_with_topics.csv"

RANDOM_STATE = 42
TOP_K = 5


TOPIC_LABELS = {
    "topic_4": "Bourgeois Life",
    "topic_8": "Aristocratic Life",
    "topic_9": "Household Economics",
}

FS = 20                  
FIGSIZE = (16, 9)       


MAT_PATH = "out_lda/map.mat"
M_SCRIPT_PATH = "out_lda/map_make_fig.m"


def write_matlab_script(script_path: str, topic_keys_in_order):
    script = """clear;
close all;
clc;

data = load('map.mat');

fig = figure('Units', 'inches', 'Position', [1 1 data.fig_width data.fig_height]);

scatter(data.x_mds, data.y_mds, 40, data.years, 'filled', ...
    'MarkerFaceAlpha', 0.75, 'MarkerEdgeAlpha', 0.75);
colormap(viridis);
cb = colorbar;
cb.Label.String = 'Year';
cb.Label.FontSize = data.fs;
cb.FontSize = data.fs;

xlabel('Dimension 1', 'FontSize', data.fs);
ylabel('Dimension 2', 'FontSize', data.fs);
set(gca, 'FontSize', data.fs);
title('');
hold on;

"""

    for topic in topic_keys_in_order:
        label = TOPIC_LABELS[topic].replace("'", "''")
        script += f"""scatter(data.cx_{topic}, data.cy_{topic}, 240, 'w', 'filled', ...
    'MarkerEdgeColor', 'k', 'LineWidth', 2);
text(data.cx_{topic} + 0.02 * range(data.x_mds), ...
     data.cy_{topic} + 0.02 * range(data.y_mds), ...
     '{label}', ...
     'FontSize', data.fs, ...
     'FontWeight', 'bold', ...
     'BackgroundColor', 'w', ...
     'EdgeColor', 'k', ...
     'Margin', 4);
"""

    script += """
set(fig, 'Color', 'w');

savefig(fig, 'map.fig');
"""

    with open(script_path, "w", encoding="utf-8") as f:
        f.write(script)


df = pd.read_csv(CSV)

required = {"year"} | set(TOPIC_LABELS.keys())
missing = required - set(df.columns)
if missing:
    raise RuntimeError(f"Missing columns: {sorted(missing)}")

topic_cols = [c for c in df.columns if c.startswith("topic_")]
X = df[topic_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).values
years = pd.to_numeric(df["year"], errors="coerce").values

D = cosine_distances(X)

mds = MDS(
    n_components=2,
    dissimilarity="precomputed",
    random_state=RANDOM_STATE,
    n_init=4,
    max_iter=300
)
X_mds = mds.fit_transform(D)


centroids = {}

for topic, label in TOPIC_LABELS.items():
    w = pd.to_numeric(df[topic], errors="coerce").to_numpy(dtype=float)
    w = np.where(np.isfinite(w), w, -np.inf)

    idx = np.argsort(w)[::-1][:TOP_K]
    idx = idx[np.isfinite(w[idx])]

    if len(idx) == 0:
        continue

    cx = float(np.mean(X_mds[idx, 0]))
    cy = float(np.mean(X_mds[idx, 1]))
    centroids[topic] = (cx, cy)


fig, ax = plt.subplots(figsize=FIGSIZE)


sc = ax.scatter(
    X_mds[:, 0],
    X_mds[:, 1],
    c=years,
    cmap="viridis",
    alpha=0.75,
    s=40,
    zorder=1
)

# Colorbar with matching font size
cbar = fig.colorbar(sc, ax=ax)
cbar.set_label("Year", fontsize=FS)
cbar.ax.tick_params(labelsize=FS)

# Axis labels with matching font size
ax.set_xlabel("Dimension 1", fontsize=FS)
ax.set_ylabel("Dimension 2", fontsize=FS)
ax.tick_params(axis="both", labelsize=FS)


ax.set_title("")


for topic, label in TOPIC_LABELS.items():
    if topic not in centroids:
        continue

    cx, cy = centroids[topic]

    ax.scatter(
        [cx], [cy],
        s=240,
        facecolors="white",
        edgecolors="black",
        linewidths=2,
        zorder=5
    )

    ax.annotate(
        label,
        (cx, cy),
        xytext=(10, 10),
        textcoords="offset points",
        fontsize=FS,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", alpha=0.95),
        zorder=6
    )

plt.tight_layout()
plt.close(fig)


matlab_export = {
    "x_mds": np.asarray(X_mds[:, 0], dtype=np.float64).reshape(-1, 1),
    "y_mds": np.asarray(X_mds[:, 1], dtype=np.float64).reshape(-1, 1),
    "years": np.asarray(years, dtype=np.float64).reshape(-1, 1),
    "fs": np.array([[FS]], dtype=np.float64),
    "fig_width": np.array([[FIGSIZE[0]]], dtype=np.float64),
    "fig_height": np.array([[FIGSIZE[1]]], dtype=np.float64),
    "random_state": np.array([[RANDOM_STATE]], dtype=np.int32),
    "top_k": np.array([[TOP_K]], dtype=np.int32),
}

topic_keys_in_order = []
for topic in TOPIC_LABELS:
    if topic in centroids:
        cx, cy = centroids[topic]
        matlab_export[f"cx_{topic}"] = np.array([[cx]], dtype=np.float64)
        matlab_export[f"cy_{topic}"] = np.array([[cy]], dtype=np.float64)
        topic_keys_in_order.append(topic)

savemat(
    MAT_PATH,
    matlab_export,
    do_compression=False,
    oned_as="column",
)
print("Saved MATLAB data:", MAT_PATH)

write_matlab_script(M_SCRIPT_PATH, topic_keys_in_order)
print("Saved MATLAB rebuild script:", M_SCRIPT_PATH)