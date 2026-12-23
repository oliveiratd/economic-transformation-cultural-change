# Replication instructions and codes for 'Economic transformation and cultural change: evidence from two centuries of French drama'

## 1) REPLICATION INSTRUCTIONS: Table 1; Figures 1 and 2

Keep the four scripts, `corpus.jsonl` (1,215 plays) and `gdp.xlsx` in the same folder. Use the supplied data (`corpus.jsonl` and `gdp.xlsx`) to reproduce the study. `data.jsonl` was scraped from DraCor's French Drama Corpus using `scraper.py`.

### What each script generates

| Script | Output |
| --- | --- |
| `scraper.py` | Downloads all French plays from DraCor's French Drama Corpus with at least 200 words between 1700-1900 generating `corpus.jsonl`. The corpus is provided as `corpus.zip`, extract this archive before running the analysis scripts |
| `lda.py` | Table 1 of the article (`table_1.tex`), topic scores for each play (`docs_with_topics.csv`), top words per topic in French (`topics_words.txt`), annual topic averages (`topic_evolution_yearly_from_docs.csv`), lowess-smoothed series for selected topics (`selected_topics.csv`),  `lda.mat`, and `lda_make_fig.m` are exported to the folder `out_lda/`. To generate Figure 1 of the manuscript run `lda_make_fig.m` in MATLAB. The annual topic averages and lowess-smoothed series were used as inputs for `mydata.csv` in step 3. The top 15 words in Table 1 were translated by the authors based on the French words in `topics_words.txt`|
| `jsd.py` | Code to generate Figure 2 (left) in the manuscript. The code generates A CSV of Jensen–Shannon divergence between consecutive observed years (`jsd_lda_topics_over_time_yearly.csv`) and a MATLAB figure script with its data in `out_lda/`. To generate Figure 2 (left) Run `jsd_make_fig` in MATLAB. |
| `map.py` | Code to generate Figure 2 (right) in the manuscript. The code generates a MATLAB script for the thematic map of plays based on LDA topic distributions in `out_lda/`. To generate Figure 2 (right) Run `map_make_fig` in MATLAB.  |

### Run the Python scripts

Python 3.10–3.13 is supported. The analysis was run with Python 3.13. The analysis scripts install their dependencies when first run. `scraper.py` requires `requests` to be installed.

Run the scripts from the folder containing the inputs and scripts

## 2) REPLICATION INSTRUCTIONS: Figures 3, 4 and S1; Tables 2, 3 and S1

1. Extract the replication folder. Keep the scripts and the Excel files
   (0. DATA1.xlsx and 0. DATA2.xlsx) in its main folder.
   Keep toolbox.jl in empirics_main_text/toolboxes.

2. Open Julia (1.11.5). Set the working directory and install the packages
   (installation is required only once):

   cd(raw"PASTE YOUR REPLICATION FOLDER PATH HERE")
   using Pkg
   Pkg.add(["XLSX","DataFrames","ProgressMeter","StatsBase","FFTW","MAT","PyPlot"])
   mkpath("bvarresults")

3. Run the following commands in Julia, in this order:
   (Use a fresh Julia session and repeat cd for each script.)

   include("figure3.jl")
   include("table2.jl")
   include("figure4.jl")
   include("table3.jl")
   include("figureS1.jl")
   include("tableS1.jl")

   The estimation results are saved in bvarresults.
   Tables 2, 3 and S1 are saved as table2.xlsx, table3.xlsx and tableS1.xlsx.

4. Open MATLAB and set the Current Folder to the same replication folder.
   In the Command Window, run:

   figure3
   figure4
   figureS1

   The figures are saved as figure3.png, figure4.png and figureS1.png.

## 3) REPLICATION INSTRUCTIONS: Unique and Multiple Equilibria (Figure 5 in the manuscript) and Monte Carlo Simulations (Figure 6 in the manuscript):

Extract `Model.m` and `mydata.csv`

Run `Model.m` in MatLab to generate Figures 5 and 6 in the manuscript. 