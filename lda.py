import argparse
import json
import re
from pathlib import Path

import os
import subprocess
import sys
import venv
from importlib import metadata

BASE = Path(__file__).resolve().parent

PLOT = {"numpy": "2.2.6", "pandas": "2.2.3", "openpyxl": "3.1.5",
        "matplotlib": "3.10.8", "scipy": "1.15.3"}
MODEL = {"scikit-learn": "1.6.1", "spacy": "3.8.11",
         "fr-core-news-sm": "3.8.0", "click": "8.1.8"}


def bootstrap(args):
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

    pins = PLOT.copy()
    if not (args.docs or args.yearly):
        pins.update(MODEL)

    def installed(name):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None

    if any(installed(k) != v for k, v in pins.items()):
        specs = [f"{k}=={v}" for k, v in pins.items() if k != "fr-core-news-sm"]
        if "fr-core-news-sm" in pins and installed("fr-core-news-sm") != pins["fr-core-news-sm"]:
            model = "fr_core_news_sm-" + pins["fr-core-news-sm"]
            specs.append("https://github.com/explosion/spacy-models/releases/download/"
                         f"{model}/{model}-py3-none-any.whl")
        print("Installing dependencies into", env, flush=True)
        cmd = [sys.executable, "-m", "pip", "--disable-pip-version-check"]
        try:
            subprocess.run(cmd + ["install", *specs], check=True)
            subprocess.run(cmd + ["check"], check=True)
        except subprocess.CalledProcessError:
            sys.exit("Setup failed. Check the pip message above and access to PyPI and GitHub, then rerun.")
        if any(installed(k) != v for k, v in pins.items()):
            sys.exit("Version check failed. Inspect the private environment with python -m pip list.")


START_YEAR, END_YEAR = 1700, 1900
MIN_WORDS = 200
MIN_TOKENS = 50
N_TOPICS = 10
COLS = [f"topic_{i}" for i in range(N_TOPICS)]
LOWESS_FRAC = 0.3
FS = 20

TOPIC_LABELS = {
    "topic_8": "Aristocratic Life",
    "topic_4": "Bourgeois Life",
    "topic_9": "Household Economics",
}

MAX_FEATURES = 8000
MIN_DF = 5
MAX_DF = 0.6

# LDA hyperparams
MAX_ITER = 30
LEARNING_METHOD = "batch"
RANDOM_STATE = 42

TEXT_FIELDS = ["spoken_text", "text", "spokenText"]

KEEP_POS = {"NOUN", "PROPN", "VERB", "ADJ"}

DROP_LEMMAS = {
    "dire", "faire", "aller", "venir", "voir", "pouvoir", "vouloir", "savoir",
    "être", "avoir", "mettre", "prendre", "donner", "falloir", "devoir",
}

DROP_EXTRA = {
    "monsieur", "madame", "mademoiselle", "seigneur", "monseigneur"
}

RE_WORD = re.compile(r"^[a-zàâçéèêëîïôûùüÿñæœ-]+$", re.IGNORECASE)


def safe_int(x):
    try:
        return int(str(x).strip())
    except Exception:
        return None

def pick_text(r: dict) -> str:
    for k in TEXT_FIELDS:
        t = r.get(k)
        if isinstance(t, str) and t.strip():
            return t
    return ""

def normalize_ws(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip()

def build_pos_filtered_lemmas(nlp, text: str):
    doc = nlp(text)
    out = []
    for t in doc:
        if t.is_space or t.is_punct or t.like_num:
            continue
        if t.is_stop:
            continue
        if t.pos_ not in KEEP_POS:
            continue

        lemma = t.lemma_.lower().strip()
        if len(lemma) < 3:
            continue
        if lemma in DROP_LEMMAS or lemma in DROP_EXTRA:
            continue
        if not RE_WORD.match(lemma):
            continue

        out.append(lemma)
    return out


def play_author(record):
    return record.get("firstAuthor") or record.get("author") or "[Unknown]"


def escape(value):
    specials = {c: "\\" + c for c in "&%#_{}$"}
    specials.update({"~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
                     "\\": r"\textbackslash{}"})
    return "".join(specials.get(c, c) for c in " ".join(str(value).split()))


def table(docs, top_words):
    before = docs.year < 1800
    if not before.any() or before.all():
        raise ValueError("Both periods must contain plays.")
    lines = [r"""\begin{table}[H]
\centering
\caption{Topic Prevalence 1700--1800 vs. 1800--1900, 15 Top Words and 5 Representative Works}
\begingroup
\scriptsize
\setlength{\tabcolsep}{2pt}
\renewcommand{\arraystretch}{1.05}
\begin{tabularx}{\linewidth}{@{}ccc
  >{\RaggedRight\arraybackslash}X
  >{\RaggedRight\arraybackslash}p{7.4cm}@{}}
Topic
  & Prevalence\textsubscript{1700--1800}
  & Prevalence\textsubscript{1800--1900}
  & 15 Top Words Translated
  & 5 Representative Works \\
\midrule
"""]
    for k in range(N_TOPICS):
        weights = docs[f"topic_{k}"]
        first, second = weights[before].mean(), weights[~before].mean()
        french = ", ".join(escape(w) for w in top_words[k])
        works = []
        for i in np.argsort(weights.to_numpy())[::-1][:5]:
            p = docs.iloc[i]
            author = p.author or "[Unknown]"
            if not p.author:
                print("Missing author:", p.title)
            works.append(escape(author) + r": \textit{" + escape(p.title) + "}")
        lines.append(f"{k} & {first:.2f} & {second:.2f} &")
        lines.append(french + " &")
        spacing = r" \addlinespace[5pt]" if k < N_TOPICS - 1 else ""
        lines.append((r"\newline" + "\n").join(works) + r" \\" + spacing)
        lines.append("")
    lines.extend([r"\bottomrule", r"\end{tabularx}", r"\endgroup",
                  r"\label{ldatable}", r"\end{table}", ""])
    return "\n".join(lines)


def write_table(docs, top_words, out):
    if not (docs.year.lt(1800).any() and docs.year.ge(1800).any()):
        print("Skipping Table 1 because both periods must contain plays.")
        return
    path = out / "table_1.tex"
    path.write_text(table(docs, top_words), encoding="utf-8")
    print("Saved:", path)


def table_from_saved_run(docs, words_path, data_path, out):
    if not words_path.is_file() or not data_path.is_file() or "playname" not in docs:
        print("Skipping Table 1. Reuse requires playname, corpus.jsonl and the matching topics_words.txt.")
        return
    words = {}
    for line in words_path.read_text(encoding="utf-8-sig").splitlines():
        match = re.fullmatch(r"Topic (\d+): (.+)", line.strip())
        if match:
            words[int(match[1])] = match[2].split(", ")
    if set(words) != set(range(N_TOPICS)):
        print("Skipping Table 1. The topic word list is incomplete.")
        return
    metadata = {}
    with data_path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            r = json.loads(line)
            key = r.get("playname") or r.get("name")
            if not key or key in metadata:
                print("Skipping Table 1. Missing or duplicate play identifier.")
                return
            metadata[key] = (r.get("title"), play_author(r), safe_int(r.get("yearNormalized") or r.get("year")))
    records = [metadata.get(key) for key in docs.playname]
    if any(row is None or row[2] != safe_int(year) for row, year in zip(records, docs.year)):
        print("Skipping Table 1. Play identifiers or years differ from corpus.jsonl.")
        return
    matched = docs.copy()
    matched["title"] = [row[0] for row in records]
    matched["author"] = [row[1] for row in records]
    write_table(matched, words, out)


def fit_topics(path, out):
    from click import NoSuchOption  
    import spacy
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.decomposition import LatentDirichletAllocation

    print("Loading fr_core_news_sm")
    nlp = spacy.load("fr_core_news_sm", disable=["ner", "parser"])
    docs_tokens, meta = [], []
    with path.open(encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            y = safe_int(r.get("yearNormalized") or r.get("year"))
            if y is None or not START_YEAR <= y <= END_YEAR:
                continue
            raw = normalize_ws(pick_text(r))
            if len(raw.split()) < MIN_WORDS:
                continue
            toks = build_pos_filtered_lemmas(nlp, raw)
            if len(toks) < MIN_TOKENS:
                continue
            docs_tokens.append(toks)
            meta.append(dict(playname=r.get("playname") or r.get("name"),
                             title=r.get("title"), author=play_author(r),
                             year=y))
            if len(meta) % 50 == 0:
                print("Plays retained:", len(meta), flush=True)
    if not meta:
        raise ValueError("No eligible plays. Check year and spoken_text.")
    print("Plays used for LDA:", len(meta))
    vectorizer = CountVectorizer(
        tokenizer=lambda x: x,
        preprocessor=lambda x: x,
        token_pattern=None,
        lowercase=False,
        max_features=MAX_FEATURES,
        min_df=MIN_DF,
        max_df=MAX_DF,
    )

    X = vectorizer.fit_transform(docs_tokens)
    vocab = vectorizer.get_feature_names_out()

    lda = LatentDirichletAllocation(
        n_components=N_TOPICS,
        max_iter=MAX_ITER,
        learning_method=LEARNING_METHOD,
        random_state=RANDOM_STATE,
        evaluate_every=-1,
        n_jobs=-1
    )

    print("\nFitting LDA...")
    doc_topic = lda.fit_transform(X)  # shape: (n_docs, n_topics)

    doc_topic = doc_topic / doc_topic.sum(axis=1, keepdims=True)

    lines = []
    top_words = []
    for k in range(N_TOPICS):
        top_idx = np.argsort(lda.components_[k])[::-1][:15]
        words = [vocab[i] for i in top_idx]

        top_words.append(words)
        lines.append(f"Topic {k}: " + ", ".join(words))


    (out / "topics_words.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(*lines, sep="\n")
    print("Check the labels for topics 8, 4 and 9 against these words.")
    docs = pd.concat([pd.DataFrame(meta), pd.DataFrame(doc_topic, columns=COLS)], axis=1)
    docs.to_csv(out / "docs_with_topics.csv", index=False, encoding="utf-8-sig")
    write_table(docs, top_words, out)
    return docs


def clean(table, cols):
    missing = set(cols) - set(table.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    data = table[cols].apply(pd.to_numeric, errors="coerce").dropna()
    data = data[data.year.between(START_YEAR, END_YEAR)].copy()
    if data.empty or not np.isfinite(data.to_numpy(float)).all() or (data.year % 1 != 0).any():
        raise ValueError("Check numeric values and whole years in 1700–1900.")
    data["year"] = data.year.astype(int)
    return data.sort_values("year")


def annual_means(docs):
    groups = clean(docs, ["year", *COLS]).groupby("year")
    means = groups[COLS].mean()
    means["n_docs"] = groups.size()
    return means.reset_index()


def weighted_lowess(x, y, w=None, frac=0.3):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    n = len(x)
    if n <= 1:
        return x.copy(), y.copy()

    if w is None:
        w = np.ones(n, dtype=float)
    else:
        w = np.asarray(w, dtype=float)
        w = np.where(np.isfinite(w) & (w >= 0), w, 0.0)

    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(w)
    x, y, w = x[mask], y[mask], w[mask]

    idx = np.argsort(x)
    x, y, w = x[idx], y[idx], w[idx]

    n = len(x)
    r = max(2, int(np.ceil(frac * n)))
    yhat = np.empty(n)

    for i in range(n):
        d = np.abs(x - x[i])
        h = np.partition(d, r - 1)[r - 1]

        if h <= 0:
            yhat[i] = np.average(y[d == 0], weights=w[d == 0])
            continue

        u = d / h
        k = (1 - u**3) ** 3
        k[u >= 1] = 0.0
        ww = k * w

        X = x - x[i]
        S0 = np.sum(ww)
        S1 = np.sum(ww * X)
        S2 = np.sum(ww * X * X)
        T0 = np.sum(ww * y)
        T1 = np.sum(ww * y * X)

        denom = S0 * S2 - S1 * S1
        yhat[i] = T0 / (S0 + 1e-12) if denom <= 1e-18 else (T0 * S2 - T1 * S1) / denom

    return x, yhat



def export_matlab(folder, fig, lines):
    from scipy.io import savemat
    from matplotlib.colors import to_rgb

    mat = folder / "lda.mat"
    script = folder / "lda_make_fig.m"
    width, height = fig.get_size_inches()
    data = dict(fs=float(FS), fig_width=width, fig_height=height,
                lowess_frac=LOWESS_FRAC)
    for key, line in zip([*TOPIC_LABELS, "gdp"], lines):
        data[f"x_{key}"] = np.asarray(line.get_xdata(), dtype=float)
        data[f"y_{key}"] = np.asarray(line.get_ydata(), dtype=float)
    savemat(str(mat), data, oned_as="column")
    code = """% Run this file in MATLAB with lda.mat in the same directory.
% The plotted values already include LOWESS smoothing.
folder = fileparts(mfilename('fullpath'));
data = load(fullfile(folder, 'lda.mat'));
fig = figure('Color', 'w', 'Units', 'inches', ...
    'Position', [1 1 data.fig_width data.fig_height]);
ax = axes('Parent', fig, 'FontSize', data.fs);
yyaxis(ax, 'left');
hold(ax, 'on');
"""
    for key, line in zip(TOPIC_LABELS, lines):
        rgb = " ".join(f"{c:.8f}" for c in to_rgb(line.get_color()))
        label = line.get_label().replace("'", "''")
        code += (f"h_{key} = plot(ax, data.x_{key}, data.y_{key}, ...\n"
                 f"    'Color', [{rgb}], 'LineWidth', 2, 'DisplayName', '{label}');\n")

    handles = ", ".join([f"h_{key}" for key in TOPIC_LABELS] + ["h_gdp"])
    code += f"""ylabel(ax, 'Topic Prevalence', 'FontSize', data.fs);
ax.YColor = 'k';
yyaxis(ax, 'right');
h_gdp = plot(ax, data.x_gdp, data.y_gdp, '--k', ...
    'LineWidth', 2, 'DisplayName', 'GDP');
ax.YColor = 'k';
ylabel(ax, 'GDP', 'FontSize', data.fs);
xlabel(ax, 'Year', 'FontSize', data.fs);
legend(ax, [{handles}], 'Location', 'northwest', ...
    'Box', 'off', 'FontSize', data.fs);
box(ax, 'on');
hold(ax, 'off');

% Save the editable figure.
savefig(fig, fullfile(folder, 'lda.fig'));
"""
    script.write_text(code, encoding="utf-8")
    print("Saved:", mat, "and", script)


def plot(yearly, gdp, output):
    if "n_docs" not in yearly:
        print("No n_docs column. Weighting years equally.")
        yearly = yearly.assign(n_docs=1)
    topics = clean(yearly, ["year", *TOPIC_LABELS, "n_docs"])
    df = topics.merge(gdp, on="year", how="inner", validate="one_to_one").sort_values("year")
    if len(df) < 2:
        raise ValueError("Need at least two years in common between topics and GDP.")
    print(f"Plotting {len(df)} matching years ({df.year.min()}–{df.year.max()}).")
    time = df.year.to_numpy(float)
    weights = np.where(df.n_docs > 0, df.n_docs, 1.0)
    fig, ax1 = plt.subplots(figsize=(16, 9))
    for col, label in TOPIC_LABELS.items():
        xs, ys = weighted_lowess(time, df[col], weights, LOWESS_FRAC)
        ax1.plot(xs, ys, linewidth=2, label=label)
    ax1.set_xlabel("Year", fontsize=FS)
    ax1.set_ylabel("Topic Prevalence", fontsize=FS)
    ax1.tick_params(axis="both", labelsize=FS)
    ax2 = ax1.twinx()
    xs, ys = weighted_lowess(time, df.gdp, frac=LOWESS_FRAC)
    ax2.plot(xs, ys, linestyle="--", color="black", linewidth=2, label="GDP")
    pd.DataFrame({
        "year": ax1.lines[0].get_xdata().astype(int),
        "Aristocratic_smooth": ax1.lines[0].get_ydata(),
        "Bourgeois_smooth": ax1.lines[1].get_ydata(),
        "Household_smooth": ax1.lines[2].get_ydata(),
        "GDP_smooth": ax2.lines[0].get_ydata(),
    }).to_csv(output / "selected_topics.csv", index=False)
    ax2.set_ylabel("GDP", fontsize=FS)
    ax2.tick_params(axis="y", labelsize=FS)
    lines = ax1.lines[:] + ax2.lines[:]
    ax1.legend(lines, [line.get_label() for line in lines],
               loc="upper left", frameon=False, fontsize=FS)
    fig.tight_layout()
    export_matlab(output, fig, lines)
    plt.close(fig)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--docs", type=Path, help="Reuse per-play CSV without refitting")
    source.add_argument("--yearly", type=Path, help="Plot an existing annual CSV directly")
    parser.add_argument("--gdp", type=Path, default=BASE / "gdp.xlsx")
    parser.add_argument("--out", type=Path, default=BASE / "out_lda")
    args = parser.parse_args()
    data_path = BASE / "corpus.jsonl"
    for path in (args.gdp, args.docs or args.yearly or data_path):
        if not path.is_file():
            parser.error(f"Cannot find input file: {path}")
    bootstrap(args)
    global np, pd, plt
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    book = pd.read_excel(args.gdp)
    book.columns = [str(c).strip().lower() for c in book.columns]
    gdp = clean(book, ["year", "gdp"])
    if gdp.year.duplicated().any():
        parser.error("The GDP sheet must have one row per year.")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.yearly:
        yearly = pd.read_csv(args.yearly)
    else:
        if args.docs:
            docs = pd.read_csv(args.docs)
            table_from_saved_run(docs, args.docs.with_name("topics_words.txt"), data_path, args.out)
        else:
            docs = fit_topics(data_path, args.out)
        yearly = annual_means(docs)
        yearly.to_csv(args.out / "topic_evolution_yearly_from_docs.csv", index=False)
    plot(yearly, gdp, args.out)


if __name__ == "__main__":
    main()
