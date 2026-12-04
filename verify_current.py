"""Verify station-month fees, the published price-construction table, screening and calendar totals."""
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "display_reproduction"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compare_csv(rebuilt, frozen):
    # str.splitlines removes the operating system's line terminators only.
    actual = rebuilt.read_text(encoding="utf-8").splitlines()
    expected = frozen.read_text(encoding="utf-8").splitlines()
    if len(actual) != len(expected):
        raise ValueError(f"{frozen.name}: {len(actual)} lines, expected {len(expected)}")
    for index, (a, b) in enumerate(zip(actual, expected), start=1):
        if a != b:
            raise ValueError(f"{frozen.name} line {index}: {a!r}, expected {b!r}")


def run(script, *args):
    subprocess.run([sys.executable, "-B", "-I", str(WORK / "scripts" / script), *args], check=True, cwd=ROOT)


def main():
    data = ROOT / "evidence/calendar/record_and_station_totals.csv"
    if not data.is_file():
        raise SystemExit("Run this command in the extracted Public_Charging_TOU_Research_Materials archive.")
    run("check_levels.py")
    run("verify_displays.py", "--table-tex", str(ROOT / "tables/main/Table_4.tex"))
    run("draw_displays.py")
    qa = WORK / "qa"
    compared = {}
    for frozen in sorted((ROOT / "evidence/levels").glob("*.csv")):
        rebuilt = qa / "levels" / frozen.name
        compare_csv(rebuilt, frozen)
        compared[frozen.name] = sha(rebuilt)
    assert len(compared) == 7
    result = json.loads((qa / "display_checks.json").read_text(encoding="utf-8"))
    assert result == json.loads((ROOT / "evidence/levels/display_checks.json").read_text(encoding="utf-8"))
    with data.open(encoding="utf-8-sig", newline="") as f:
        calendar = {r["month"]:r for r in csv.DictReader(f)}
    assert [int(calendar["both"][k]) for k in ("in_month_n","in_month_stations","valid_n","contained_n")] == [8531202,8548,8495859,6262859]
    assert int(calendar["2025-07"]["extract_n"]) - int(calendar["2025-07"]["in_month_n"]) == 13493
    pdf_match = {}
    for name in ("Power.pdf", "Screening.pdf"):
        rebuilt = WORK / "delivery/source/Manuscript" / name
        ref = ROOT / "figures/main" / name
        pdf_match[name] = sha(rebuilt) == sha(ref)
    outcome = {"passed":True,"reproduced_csv_sha256":compared,"csv_content_check":"exact lines, independent of line endings","table_cells":35,"screening_layers":10,
               "calendar_totals_match":True,"same_pdf_bytes":pdf_match}
    (qa / "current_verification.json").write_text(json.dumps(outcome,indent=2)+"\n",encoding="utf-8")
    print("PASS: station-month results, 35 table cells, 10 screening layers and calendar counts")
    print("Byte-identical figure files:",pdf_match)


if __name__ == "__main__":
    main()

