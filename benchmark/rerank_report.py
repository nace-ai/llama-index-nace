"""Compare the rerank results: `python -m benchmark.rerank_report`.

Reads `results/rerank-<dataset>-<system>.json` and `.jsonl.gz`, prints the Markdown tables used in
the README and writes `results/rerank-summary.json`: per-dataset tables, paired bootstrap
intervals of the nDCG@10 difference between Drex and every other system, and Drex's
probability-threshold table.
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
from typing import Any

from . import metrics
from .rerank import SYSTEMS
from .tasks.rerank import DATASETS

RESULTS = Path(__file__).resolve().parent / "results"
THRESHOLDS = (0.3, 0.5, 0.7, 0.9)
EMPTY_AT = 0.5
SEED = 20261219


def _load(dataset: str, system: str) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:
    path = RESULTS / f"rerank-{dataset}-{system}.json"
    if not path.exists():
        return None
    records = path.with_name(path.stem + ".jsonl.gz")
    rows = [json.loads(line) for line in gzip.decompress(records.read_bytes()).splitlines()]
    return json.loads(path.read_text()), rows


def _fmt_ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:,.0f}"


def _fmt_usd(record: dict[str, Any]) -> str:
    if record["price"]["input_per_m"] == 0 and record["price"]["output_per_m"] == 0:
        return "$0 (local)" if record["system"] != "bm25" else "$0"
    return f"${record['usd_per_1k']:.2f}"


def comparisons(drex_rows: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Paired nDCG@10 difference (Drex minus other), its 95% interval, and per-query wins."""
    by_id = {r["id"]: r for r in rows}
    a = [r["ndcg10"] for r in drex_rows]
    b = [by_id[r["id"]]["ndcg10"] for r in drex_rows]
    diff, lo, hi = metrics.paired_bootstrap(a, b, seed=SEED)
    return {
        "diff": diff,
        "ci95": [lo, hi],
        "drex_better": sum(x > y for x, y in zip(a, b, strict=True)),
        "other_better": sum(x < y for x, y in zip(a, b, strict=True)),
        "ties": sum(x == y for x, y in zip(a, b, strict=True)),
    }


def threshold_table(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Precision/recall of "probability >= t means relevant" over every candidate."""
    scored = [
        (score, doc in row["qrels"])
        for row in rows
        if row["scores"] is not None
        for doc, score in zip(row["ranked"], row["scores"], strict=True)
    ]
    table = {}
    for t in THRESHOLDS:
        precision, recall, kept = metrics.threshold_precision_recall(scored, t)
        table[str(t)] = {
            "precision": precision,
            "recall": recall,
            "kept_per_query": kept / len(rows),
        }
    with_relevant = [r for r in rows if any(d in r["qrels"] for d in r["ranked"])]
    empty = [r for r in with_relevant if r["scores"] is not None and max(r["scores"]) < EMPTY_AT]
    without = [r for r in rows if r not in with_relevant and r["scores"] is not None]
    return {
        "thresholds": table,
        "n_candidates": len(scored),
        "n_relevant_candidates": sum(label for _, label in scored),
        "queries_with_relevant_candidate": len(with_relevant),
        "empty_at_0.5_despite_relevant": len(empty) / max(len(with_relevant), 1),
        "queries_without_relevant_candidate": len(without),
        "empty_at_0.5_without_relevant": (
            sum(max(r["scores"]) < EMPTY_AT for r in without) / len(without) if without else None
        ),
    }


def main() -> None:
    """Print the README tables and write `rerank-summary.json`."""
    summary: dict[str, Any] = {"datasets": {}}
    pooled_drex: list[dict[str, Any]] = []
    for dataset in DATASETS:
        loaded = {s: _load(dataset, s) for s in SYSTEMS}
        present = {s: v for s, v in loaded.items() if v is not None}
        if "drex" not in present:
            continue
        drex_record, drex_rows = present["drex"]
        pooled_drex.extend(drex_rows)
        out: dict[str, Any] = {"systems": {}, "vs_drex": {}}
        print(f"\n### {dataset} (n = {drex_record['n']})\n")
        print(
            "| System | Model | nDCG@10 | Recall@10 | MRR@10 | p50 ms | p95 ms | $ / 1k queries |"
        )
        print("|---|---|---:|---:|---:|---:|---:|---:|")
        for system, (record, rows) in present.items():
            out["systems"][system] = {
                k: record[k]
                for k in (
                    "n",
                    "n_errors",
                    "ndcg10",
                    "recall10",
                    "mrr10",
                    "p50_ms",
                    "p95_ms",
                    "usd_per_1k",
                    "input_tokens_mean",
                    "output_tokens_mean",
                    "device",
                )
            }
            lat = (None, None) if system == "bm25" else (record["p50_ms"], record["p95_ms"])
            print(
                f"| `{system}` | {record['model']} | {record['ndcg10']:.3f} | "
                f"{record['recall10']:.3f} | {record['mrr10']:.3f} | {_fmt_ms(lat[0])} | "
                f"{_fmt_ms(lat[1])} | {_fmt_usd(record)} |"
            )
            if system != "drex":
                out["vs_drex"][system] = comparisons(drex_rows, rows)
        print(
            "\nDrex minus each system, nDCG@10 (paired bootstrap 95% interval; per-query wins):\n"
        )
        for system, c in out["vs_drex"].items():
            print(
                f"- vs `{system}`: {c['diff']:+.3f} ({c['ci95'][0]:+.3f} to {c['ci95'][1]:+.3f}); "
                f"Drex better on {c['drex_better']}, worse on {c['other_better']}, "
                f"tied {c['ties']}"
            )
        out["drex_thresholds"] = threshold_table(drex_rows)
        summary["datasets"][dataset] = out

    summary["drex_thresholds_pooled"] = threshold_table(pooled_drex)
    print("\n### Drex thresholds\n")
    print("| Dataset | t | Precision | Recall | Kept per query |")
    print("|---|---:|---:|---:|---:|")
    tables = {d: v["drex_thresholds"] for d, v in summary["datasets"].items()}
    tables["pooled"] = summary["drex_thresholds_pooled"]
    for name, table in tables.items():
        for t, row in table["thresholds"].items():
            p = "n/a" if math.isnan(row["precision"]) else f"{row['precision']:.1%}"
            print(f"| {name} | {t} | {p} | {row['recall']:.1%} | {row['kept_per_query']:.1f} |")
    print("\n| Dataset | Queries with a relevant candidate | Nothing >= 0.5 among them |")
    print("|---|---:|---:|")
    for name, table in tables.items():
        print(
            f"| {name} | {table['queries_with_relevant_candidate']} | "
            f"{table['empty_at_0.5_despite_relevant']:.1%} |"
        )
    (RESULTS / "rerank-summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
