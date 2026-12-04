# Do time-of-use tariffs reach public charging prices? Component-resolved evidence from Beijing and Shenzhen

Dongsheng Gao, Junjie Hu, Kyo-Beum Lee and Jaeyoung Jay Lee

These materials accompany a comparison of scheduled electricity-price changes with total public-charging prices in Beijing and Shenzhen. The exhibit index covers 17 main-text and appendix exhibits and 81 supplementary exhibits. Each entry links a figure or table to its inputs, statistical definitions or study design. [Exhibit index](CLAIMS_TO_FILES.csv)

## Using the materials

The repository contains the figure PDFs, typeset table sources, two sets of Python requirements and the analysis entry points. For a self-contained copy with the derived data, select the research materials archive named `Public_Charging_TOU_Research_Materials.zip` and its SHA-256 file from the repository releases. Verify the archive against the accompanying checksum, extract it into an empty directory, and run the commands below from the extracted root. [Repository releases](https://github.com/DS-Gao/public-charging-tou-price-assessment/releases)

| Directory in the archive | Contents |
| --- | --- |
| `figures/` and `tables/` | Article figure PDFs and table displays, indexed under `main` and `supplement` |
| `data/current/`, `data/diagnostics/`, `data/masking_mean/` | Component prices, local and historical comparisons, diagnostic summaries and simulated masking draws |
| `inputs/`, `legacy/`, `reference/` | Derived endpoints, supporting analysis code, station frames and reference or sensitivity results |
| `evidence/` | Calendar coverage, fixed membership, energy weights, service-fee levels, calibration and exhibit data |
| `display_reproduction/` | Software and frozen inputs for the station-month fee comparison, price-construction table and monitoring lists |

## Verification

Use Python 3.12 and two separate environments for the published numerical routines and the figures. Windows PowerShell commands follow. On macOS or Linux use `.venv-core/bin/python` and `.venv-figures/bin/python`.

```powershell
python -m venv .venv-core
.venv-core/Scripts/python -m pip install -r requirements-lock.txt
.venv-core/Scripts/python -B -I code/verify_package.py
python -m venv .venv-figures
.venv-figures/Scripts/python -m pip install -r requirements-displays.txt
.venv-figures/Scripts/python -B -I verify_current.py
```

The core check validates the file manifest and recomputes component identities, direction and amount statistics, historical errors, station-bootstrap intervals, Shenzhen boundary results and masking summaries from the bundled derivatives. It writes `validation_report.json`. The second command reproduces the station-month fee analysis, all 35 numerical entries in Table 4, the ten monitoring-list overlaps and the two updated figures. It checks calendar counts and produces `display_reproduction/qa/current_verification.json`. Both commands exit with status zero on success. The figure check records bytewise PDF agreement with the supplied figures. Font libraries can affect PDF bytes across platforms.

Readers with the original Beijing data can additionally run `calendar_reproduction/scripts/check_boundary.py` with the core Python environment and `--raw-dir` pointing to the directory containing both source Parquet files. The script checks the source hashes before reconstructing calendar counts. The corresponding reference values are in `evidence/calendar/`. The daily plots select dates in the calendar month of each file.

## Reading the new displays

Table 4 compares seven price constructions. Direction retention divides the number of direction-retaining comparisons by the electricity-qualified count. The large-discrepancy share uses the direction-retaining population. Figure 5(d) displays the empirical distributions of July station-month service fees, with equal weight for each station. Figure 6 shows how many comparisons selected by the electricity list also enter the total-price list in each of the ten Beijing layers. Its label denominator is the number selected by electricity on the locally supported population.

## Data access and use

The Beijing transaction and infrastructure data are available from Figshare under CC BY 4.0. The UrbanEV station observations are available from Dryad under CC0. The data-source guide gives the dataset versions, source credits, access instructions and terms for derived data. The software carries the MIT license. [Data sources and terms](DATA_SOURCES.md) · [Software license](LICENSE)

