import argparse
import csv
import statistics
import time
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Headless backend for saving PNGs cleanly
import matplotlib.pyplot as plt
import numpy as np


MONGO_URI = "mongodb://localhost:27017"
DB_NAME = "shop"
COLLECTIONS = ["products_10000", "products_100000", "products_500000"]

PAGE_LIMIT = 50 #Data page-limit
RUNS = 6

QUERIES = {
    "Q1": ({"category": "tops"}, None),                                     # equality (~20%)
    "Q2": ({"brand": "Brand30"}, None),                                     # equality (~2%)
    "Q3": ({"price": {"$gte": 50, "$lte": 100}}, None),                     # range
    "Q4": ({"category": "tops", "price": {"$lte": 100}}, None),             # equality + range
    "Q5": ({"category": "tops", "price": {"$lte": 100}}, [("rating", -1)]), # equality + range + sort
}

INDEX_CONFIGS = {
    "no_index": [],
    "single_field": [
        [("category", 1)],
        [("brand", 1)],
        [("price", 1)],
        [("rating", -1)],
    ],
    "compound_esr": [
        [("brand", 1)],
        [("price", 1)],
        [("category", 1), ("price", 1)],                    # for Q1, Q4
        [("category", 1), ("rating", -1), ("price", 1)],    # for Q5 (Equality -> Sort -> Range)
    ],
    # Workload-aware (selective): keeps high-selectivity brand index and one
    # ESR compound index whose prefix also serves Q1/Q4/Q5, pruning redundant
    # indexes to reduce write and storage overhead.
    "workload_aware": [
        [("brand", 1)],
        [("category", 1), ("rating", -1), ("price", 1)],
    ],
}

CONFIG_LABELS = {
    "no_index": "A. No Index",
    "single_field": "B. Single-Field",
    "compound_esr": "C. Compound (ESR)",
    "workload_aware": "D. Workload-Aware",
}

CONFIG_COLORS = {
    "no_index": "#4C566A",       # muted slate
    "single_field": "#5E81AC",   # steel blue
    "compound_esr": "#D08770",   # muted terracotta
    "workload_aware": "#4E9A74", # sage green
}


# ---------------------------------------------------------------------------
# Benchmark Helpers
# ---------------------------------------------------------------------------
def get_plan_stages(plan):
    stages = []
    if not isinstance(plan, dict):
        return stages
    if "stage" in plan:
        stages.append(plan["stage"])
    if "queryPlan" in plan:
        stages.extend(get_plan_stages(plan["queryPlan"]))
    if "inputStage" in plan:
        stages.extend(get_plan_stages(plan["inputStage"]))
    if "inputStages" in plan:
        for sub in plan["inputStages"]:
            stages.extend(get_plan_stages(sub))
    return stages


def build_cursor(collection, query, sort=None, limit=PAGE_LIMIT):
    cursor = collection.find(query)
    if sort:
        cursor = cursor.sort(sort).allow_disk_use(True)
    if limit is not None:
        cursor = cursor.limit(limit)
    return cursor


def time_read(collection, query, sort=None, runs=RUNS, limit=PAGE_LIMIT):
    times = []
    docs = []
    for i in range(runs):
        cursor = build_cursor(collection, query, sort=sort, limit=limit)
        start = time.perf_counter()
        docs = list(cursor)
        ms = (time.perf_counter() - start) * 1000.0
        if i > 0:  # discard warm-up run
            times.append(ms)

    explain_cursor = build_cursor(collection, query, sort=sort, limit=limit)
    explain = explain_cursor.explain()
    stats = explain["executionStats"]
    stages = " -> ".join(get_plan_stages(explain["queryPlanner"]["winningPlan"]))

    avg_ms = statistics.mean(times)
    stdev_ms = statistics.stdev(times) if len(times) > 1 else 0.0

    return {
        "median_ms": round(statistics.median(times), 3),
        "avg_ms": round(avg_ms, 3),
        "stdev_ms": round(stdev_ms, 3),
        "server_ms": stats["executionTimeMillis"],
        "returned": len(docs),
        "docs_examined": stats["totalDocsExamined"],
        "keys_examined": stats["totalKeysExamined"],
        "plan": stages,
    }


def apply_indexes_and_measure_storage(db, collection, index_list):
    """Drops secondary indexes, builds the target configuration, and logs collStats."""
    collection.drop_indexes()

    build_start = time.perf_counter()
    for idx in index_list:
        collection.create_index(idx)
    index_build_ms = (time.perf_counter() - build_start) * 1000.0

    db.command({"planCacheClear": collection.name})

    stats = db.command("collStats", collection.name)
    return {
        "doc_count": stats.get("count", 0),
        "index_count": stats.get("nindexes", 1),
        "data_size_mb": round(stats.get("size", 0) / (1024 * 1024), 3),
        "total_index_size_mb": round(stats.get("totalIndexSize", 0) / (1024 * 1024), 3),
        "index_build_ms": round(index_build_ms, 2),
    }


# ---------------------------------------------------------------------------
# Main Benchmark Runner
# ---------------------------------------------------------------------------
def run_benchmark(
    runs=RUNS,
    limit=PAGE_LIMIT,
    read_csv="read_benchmark_results.csv",
    storage_csv="storage_metrics.csv",
):
    from pymongo import MongoClient

    db = MongoClient(MONGO_URI)[DB_NAME]

    header = (
        f"{'Collection':<16} {'Config':<15} {'Q':<4} "
        f"{'Median(ms)':>10} {'Avg(ms)':>9} {'Std(ms)':>8} {'Srv(ms)':>8} "
        f"{'Ret':>6} {'DocsExam':>10} {'KeysExam':>10}  Plan"
    )
    print(header)
    print("-" * len(header))

    read_rows = []
    storage_rows = []

    for col_name in COLLECTIONS:
        collection = db[col_name]
        for config_name, index_list in INDEX_CONFIGS.items():
            storage_info = apply_indexes_and_measure_storage(db, collection, index_list)
            storage_rows.append({
                "collection": col_name,
                "config": config_name,
                **storage_info,
            })

            for q_name, (query, sort) in QUERIES.items():
                res = time_read(collection, query, sort=sort, runs=runs, limit=limit)
                read_rows.append({
                    "collection": col_name,
                    "config": config_name,
                    "query": q_name,
                    "limit": limit if limit is not None else "ALL",
                    **res,
                })
                print(
                    f"{col_name:<16} {config_name:<15} {q_name:<4} "
                    f"{res['median_ms']:>10.3f} {res['avg_ms']:>9.3f} "
                    f"{res['stdev_ms']:>8.3f} {res['server_ms']:>8} "
                    f"{res['returned']:>6} {res['docs_examined']:>10} "
                    f"{res['keys_examined']:>10}  {res['plan']}"
                )
        print()

    base_dir = Path(__file__).resolve().parent
    read_csv_path = base_dir / read_csv
    storage_csv_path = base_dir / storage_csv

    read_fields = [
        "collection", "config", "query", "limit",
        "median_ms", "avg_ms", "stdev_ms", "server_ms",
        "returned", "docs_examined", "keys_examined", "plan",
    ]
    with read_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=read_fields)
        writer.writeheader()
        writer.writerows(read_rows)

    storage_fields = [
        "collection", "config", "doc_count", "index_count",
        "data_size_mb", "total_index_size_mb", "index_build_ms",
    ]
    with storage_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=storage_fields)
        writer.writeheader()
        writer.writerows(storage_rows)

    print(f"Saved read metrics to:    {read_csv_path}")
    print(f"Saved storage metrics to: {storage_csv_path}")

    return read_csv_path, storage_csv_path


# ---------------------------------------------------------------------------
# IEEE-Style Graph Generation
# ---------------------------------------------------------------------------
def _parse_doc_count(col_name):
    return int(col_name.split("_")[-1])


def _format_scale_label(n):
    return f"{n // 1000}k" if n >= 1000 else str(n)


def generate_graphs(read_csv_path, storage_csv_path, output_dir=None):
    """Generates 4 publication-ready 300 DPI PNG figures from benchmark CSVs."""
    read_csv_path = Path(read_csv_path)
    storage_csv_path = Path(storage_csv_path)
    if output_dir is None:
        output_dir = read_csv_path.parent / "graphs"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with read_csv_path.open("r", encoding="utf-8") as f:
        read_rows = list(csv.DictReader(f))
    with storage_csv_path.open("r", encoding="utf-8") as f:
        storage_rows = list(csv.DictReader(f))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
    })

    configs = [c for c in INDEX_CONFIGS.keys() if any(r["config"] == c for r in read_rows)]
    collections = sorted(
        list({r["collection"] for r in read_rows}),
        key=_parse_doc_count,
    )
    scales = [_parse_doc_count(c) for c in collections]
    scale_labels = [_format_scale_label(s) for s in scales]
    queries = list(QUERIES.keys())
    largest_col = collections[-1]
    largest_label = scale_labels[-1]

    # -----------------------------------------------------------------------
    # Fig 1: Scalability - Mean Read Latency (across Q1-Q5) vs Dataset Size
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(len(collections))
    for cfg in configs:
        means = []
        stds = []
        for col in collections:
            vals = [float(r["avg_ms"]) for r in read_rows if r["collection"] == col and r["config"] == cfg]
            means.append(statistics.mean(vals) if vals else 0.0)
            stds.append(statistics.stdev(vals) if len(vals) > 1 else 0.0)
        ax.errorbar(
            x, means, yerr=stds, marker="o", linewidth=2, capsize=4,
            label=CONFIG_LABELS.get(cfg, cfg),
            color=CONFIG_COLORS.get(cfg),
        )
    ax.set_xticks(x)
    ax.set_xticklabels(scale_labels)
    ax.set_xlabel("Dataset Size (Documents)")
    ax.set_ylabel("Mean Read Latency across Q1–Q5 (ms)")
    ax.set_title("Read Scalability Across Dataset Sizes (Mean ± SD)")
    ax.set_yscale("log")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig1_path = output_dir / "fig1_scalability_latency.png"
    fig.savefig(fig1_path, dpi=300)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Fig 2: Per-Query Read Latency at Largest Scale (500k)
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x = np.arange(len(queries))
    width = 0.8 / max(len(configs), 1)
    for idx, cfg in enumerate(configs):
        vals = []
        errs = []
        for q in queries:
            match = [r for r in read_rows if r["collection"] == largest_col and r["config"] == cfg and r["query"] == q]
            vals.append(float(match[0]["avg_ms"]) if match else 0.0)
            errs.append(float(match[0]["stdev_ms"]) if match else 0.0)
        offset = (idx - (len(configs) - 1) / 2) * width
        bars = ax.bar(
            x + offset, vals, width, yerr=errs, capsize=3,
            label=CONFIG_LABELS.get(cfg, cfg),
            color=CONFIG_COLORS.get(cfg),
            edgecolor="white", linewidth=0.6,
        )
        for bar, v in zip(bars, vals):
            if v > 0:
                ax.annotate(
                    f"{v:.1f}",
                    xy=(bar.get_x() + bar.get_width() / 2, v),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7.5, rotation=90,
                )
    ax.set_xticks(x)
    ax.set_xticklabels(queries)
    ax.set_xlabel("Query Type")
    ax.set_ylabel("Average Read Latency (ms, log scale)")
    ax.set_title(f"Per-Query Read Latency Comparison ({largest_label} Documents)")
    ax.set_yscale("log")
    ax.margins(y=0.22)
    ax.legend(frameon=True, ncol=2)
    fig.tight_layout()
    fig2_path = output_dir / "fig2_query_latency_500k.png"
    fig.savefig(fig2_path, dpi=300)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Fig 3: Index Storage Consumption vs Dataset Size (RO3)
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(len(collections))
    width = 0.8 / max(len(configs), 1)
    for idx, cfg in enumerate(configs):
        sizes = []
        for col in collections:
            match = [r for r in storage_rows if r["collection"] == col and r["config"] == cfg]
            sizes.append(float(match[0]["total_index_size_mb"]) if match else 0.0)
        offset = (idx - (len(configs) - 1) / 2) * width
        bars = ax.bar(
            x + offset, sizes, width,
            label=CONFIG_LABELS.get(cfg, cfg),
            color=CONFIG_COLORS.get(cfg),
            edgecolor="white", linewidth=0.6,
        )
        for bar, s in zip(bars, sizes):
            ax.annotate(
                f"{s:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, s),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=8,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(scale_labels)
    ax.set_xlabel("Dataset Size (Documents)")
    ax.set_ylabel("Total Index Storage Size (MB)")
    ax.set_title("Index Storage Consumption Across Dataset Sizes (RO3)")
    ax.margins(y=0.15)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig3_path = output_dir / "fig3_index_storage.png"
    fig.savefig(fig3_path, dpi=300)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Fig 4: Documents Examined per Query at Largest Scale (Execution Validation)
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    x = np.arange(len(queries))
    width = 0.8 / max(len(configs), 1)
    for idx, cfg in enumerate(configs):
        docs_ex = []
        for q in queries:
            match = [r for r in read_rows if r["collection"] == largest_col and r["config"] == cfg and r["query"] == q]
            # Clamp 0 to 1 for log-scale visibility (covered queries examine 0 docs)
            val = max(int(match[0]["docs_examined"]), 1) if match else 1
            docs_ex.append(val)
        offset = (idx - (len(configs) - 1) / 2) * width
        ax.bar(
            x + offset, docs_ex, width,
            label=CONFIG_LABELS.get(cfg, cfg),
            color=CONFIG_COLORS.get(cfg),
            edgecolor="white", linewidth=0.6,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(queries)
    ax.set_xlabel("Query Type")
    ax.set_ylabel("Documents Examined (log scale)")
    ax.set_title(f"Query Execution Efficiency: Documents Examined ({largest_label} Documents)")
    ax.set_yscale("log")
    ax.legend(frameon=True, ncol=2)
    fig.tight_layout()
    fig4_path = output_dir / "fig4_docs_examined_500k.png"
    fig.savefig(fig4_path, dpi=300)
    plt.close(fig)

    print(f"Generated 4 graphs in: {output_dir}")
    for p in (fig1_path, fig2_path, fig3_path, fig4_path):
        print(f"  - {p.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MongoDB Read & Storage Benchmark")
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Skip MongoDB benchmark and regenerate graphs from existing CSV files.",
    )
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    read_csv_path = base_dir / "read_benchmark_results.csv"
    storage_csv_path = base_dir / "storage_metrics.csv"

    if not args.plot_only:
        read_csv_path, storage_csv_path = run_benchmark(runs=RUNS, limit=PAGE_LIMIT)

    generate_graphs(read_csv_path, storage_csv_path)