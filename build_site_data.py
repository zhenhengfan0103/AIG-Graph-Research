"""Refresh the static site's data and figures from the experiment results."""
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
SITE = ROOT / "docs"
CSV_NAMES = (
    "ablation_summary", "ablation_seeds", "graph_stats", "hyperparam_comparison",
    "set2_design_comparison", "set2_perm_importance", "shuffle_runs",
    "shuffle_summary", "structure_response_neighbors",
)
FIGURES = (
    "fig1_scale_inversion_gap.png", "fig2_critical_path_inversion.png",
    "fig3_ablation_overview.png", "fig4_shuffle_placebo_distributions.png",
    "fig5_set2_error_attribution.png",
)


def parse_value(value):
    if value in ("True", "False"):
        return value == "True"
    try:
        return float(value)
    except (ValueError, TypeError):
        return value


def main():
    data_dir = SITE / "assets" / "data"
    fig_dir = SITE / "assets" / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    live = ROOT / "results_final"
    archive = None if live.is_dir() else ZipFile(ROOT / "results_final (1).zip")

    def read(name):
        if archive:
            return archive.read("results_final/" + name)
        return (live / name).read_bytes()

    try:
        site_data = {}
        for name in CSV_NAMES:
            raw = read(name + ".csv")
            (data_dir / (name + ".csv")).write_bytes(raw)
            rows = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
            site_data[name] = [
                {key: parse_value(value) for key, value in row.items()} for row in rows
            ]
        for name in ("run_metadata.json", "structure_response_test.json"):
            raw = read(name)
            (data_dir / name).write_bytes(raw)
            site_data[name[:-5]] = json.loads(raw.decode("utf-8-sig"))
        for name in FIGURES:
            (fig_dir / name).write_bytes(read("figures/" + name))
        payload = json.dumps(site_data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        (SITE / "site-data.js").write_text("window.RESEARCH_DATA=" + payload + ";\n", encoding="utf-8")
    finally:
        if archive:
            archive.close()
    print("Updated", SITE)


if __name__ == "__main__":
    main()
