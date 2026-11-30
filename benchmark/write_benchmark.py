import argparse
import csv
import random
import statistics
import time
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Headless backend for saving PNGs cleanly
import matplotlib.pyplot as plt
import numpy as np

# Reuse the exact index configurations, labels and colours from the read
# benchmark so both experiments compare identical strategies.
from read_benchmark import (
    MONGO_URI,
    DB_NAME,
    COLLECTIONS,
    INDEX_CONFIGS,
    CONFIG_LABELS,
    CONFIG_COLORS,
    QUERIES,
    _parse_doc_count,
    _format_scale_label,
)


RUNS = 6                # first run is discarded as warm-up
OPS_PER_RUN = 200       # single-document operations per timed run (W1, W3, W5)
BULK_SIZE = 5000        # documents per insert_many batch (W2)
SEED = 2024             # reproducible generated docs / chosen targets
SCRATCH_SUFFIX = "_write_bench"

WRITE_OPS = {
    "W1": "insert_one x{n}",          # single-document inserts
    "W2": "insert_many ({b} docs)",   # bulk insert
    "W3": "update_one x{n} by _id",   # point update of an indexed field (price)
    "W4": "update_many by brand",     # multi-doc update (~2%), filter on brand, sets price
    "W5": "delete_one x{n} by _id",   # point deletes
}

CATEGORIES = ["tops", "bottoms", "shoes", "accessories", "outerwear"]
BRANDS = [f"Brand{i}" for i in range(1, 51)]
TAGS = ["new", "sale", "bestseller", "limited", "eco"]
START_DATE = datetime(2024, 1, 1)


# ---------------------------------------------------------------------------
# Benchmark Helpers
# ---------------------------------------------------------------------------
def make_product(i, rng):
    """Same schema as Data Generator/Generate_Data.py."""
    return {
        "sku": f"SKU{i:07d}",
        "name": f"Product {i}",
        "category": rng.choice(CATEGORIES),
        "brand": rng.choice(BRANDS),
        "price": round(rng.uniform(5, 500), 2),
        "stock": rng.randint(0, 200),
        "rating": round(rng.uniform(1, 5), 1),
        "tags": rng.sample(TAGS, k=rng.randint(0, 3)),
        "created_at": START_DATE + timedelta(days=rng.randint(0, 700)),
    }


class DocFactory:
    """Generates fresh products with SKUs that never collide with the dataset."""

    def __init__(self, seed=SEED, start_id=10_000_000):
        self.rng = random.Random(seed)
        self.next_id = start_id

    def batch(self, n):
        docs = [make_product(self.next_id + k, self.rng) for k in range(n)]
        self.next_id += n
        return docs


def prepare_scratch_collection(db, source_name, index_list):
    """Copies the source dataset into a scratch collection and builds indexes.

    Writes mutate data, so the benchmark never touches the real products_*
    collections. Each config starts from an identical fresh copy.
    """
    scratch_name = source_name + SCRATCH_SUFFIX
    db[scratch_name].drop()
    db[source_name].aggregate([{"$match": {}}, {"$out": scratch_name}])
    scratch = db[scratch_name]

    build_start = time.perf_counter()
    for idx in index_list:
        scratch.create_index(idx)
    index_build_ms = (time.perf_counter() - build_start) * 1000.0
    return scratch, round(index_build_ms, 2)


def collection_storage(db, name):
    # WiredTiger only refreshes on-disk sizes at a checkpoint; force one so
    # before/after index sizes reflect the writes that just happened.
    db.client.admin.command("fsync")
    stats = db.command("collStats", name)
    return {
        "doc_count": stats.get("count", 0),
        "index_count": stats.get("nindexes", 1),
        "data_size_mb": round(stats.get("size", 0) / (1024 * 1024), 3),
        "total_index_size_mb": round(stats.get("totalIndexSize", 0) / (1024 * 1024), 3),
    }


def time_write(op_fn, runs=RUNS):
    """Runs op_fn() `runs` times; op_fn returns the number of docs it affected."""
    times = []
    affected = []
    for i in range(runs):
        start = time.perf_counter()
        n = op_fn(i)
        ms = (time.perf_counter() - start) * 1000.0
        if i > 0:  # discard warm-up run
            times.append(ms)
            affected.append(n)

    median_ms = statistics.median(times)
    docs_per_run = statistics.mean(affected) if affected else 0
    return {
        "median_ms": round(median_ms, 3),
        "avg_ms": round(statistics.mean(times), 3),
        "stdev_ms": round(statistics.stdev(times) if len(times) > 1 else 0.0, 3),
        "docs_per_run": round(docs_per_run, 1),
        "per_doc_us": round(median_ms * 1000.0 / docs_per_run, 3) if docs_per_run else 0.0,
        "throughput_docs_s": round(docs_per_run / (median_ms / 1000.0), 1) if median_ms else 0.0,
    }


def build_ops(collection, factory, rng, runs, ops_per_run, bulk_size):
    """Builds the W1-W5 workload. Targets are pre-sampled outside the timers."""
    all_ids = [d["_id"] for d in collection.find({}, {"_id": 1})]
    needed = 2 * runs * ops_per_run
    if len(all_ids) < needed:
        raise RuntimeError(
            f"{collection.name} has {len(all_ids)} docs; need at least {needed} "
            f"for W3/W5 targets. Load the dataset first."
        )
    sampled = rng.sample(all_ids, needed)
    update_ids = sampled[: runs * ops_per_run]
    delete_ids = sampled[runs * ops_per_run:]
    new_prices = [round(rng.uniform(5, 500), 2) for _ in update_ids]
    update_brands = rng.sample(BRANDS, runs)  # distinct brand per run (~2% each)

    # Pre-generate insert payloads so doc creation isn't timed.
    single_docs = [factory.batch(ops_per_run) for _ in range(runs)]
    bulk_docs = [factory.batch(bulk_size) for _ in range(runs)]

    def w1(run):
        for doc in single_docs[run]:
            collection.insert_one(doc)
        return len(single_docs[run])

    def w2(run):
        return len(collection.insert_many(bulk_docs[run], ordered=False).inserted_ids)

    def w3(run):
        base = run * ops_per_run
        for k in range(ops_per_run):
            collection.update_one(
                {"_id": update_ids[base + k]},
                {"$set": {"price": new_prices[base + k]}},
            )
        return ops_per_run

    def w4(run):
        res = collection.update_many(
            {"brand": update_brands[run]},
            {"$mul": {"price": 1.05}, "$inc": {"stock": -1}},
        )
        return res.modified_count

    def w5(run):
        base = run * ops_per_run
        deleted = 0
        for k in range(ops_per_run):
            deleted += collection.delete_one({"_id": delete_ids[base + k]}).deleted_count
        return deleted

    return {"W1": w1, "W2": w2, "W3": w3, "W4": w4, "W5": w5}


# ---------------------------------------------------------------------------
# Main Benchmark Runner
# ---------------------------------------------------------------------------
def run_benchmark(
    runs=RUNS,
    ops_per_run=OPS_PER_RUN,
    bulk_size=BULK_SIZE,
    write_csv="write_benchmark_results.csv",
    storage_csv="write_storage_metrics.csv",
    keep_scratch=False,
):
    from pymongo import MongoClient

    db = MongoClient(MONGO_URI)[DB_NAME]

    header = (
        f"{'Collection':<16} {'Config':<15} {'Op':<4} "
        f"{'Median(ms)':>10} {'Avg(ms)':>9} {'Std(ms)':>8} "
        f"{'Docs':>7} {'us/doc':>9} {'Docs/s':>10}"
    )
    print(header)
    print("-" * len(header))

    write_rows = []
    storage_rows = []

    for col_name in COLLECTIONS:
        source_count = db[col_name].estimated_document_count()
        if source_count == 0:
            raise RuntimeError(
                f"Source collection '{col_name}' is empty. Run the data generator first."
            )

        for config_name, index_list in INDEX_CONFIGS.items():
            scratch, index_build_ms = prepare_scratch_collection(db, col_name, index_list)
            before = collection_storage(db, scratch.name)

            # Same seed per (collection, config) => identical workload for every config.
            rng = random.Random(f"{SEED}-{col_name}")
            factory = DocFactory(seed=SEED)
            ops = build_ops(scratch, factory, rng, runs, ops_per_run, bulk_size)

            for op_name, op_fn in ops.items():
                res = time_write(op_fn, runs=runs)
                write_rows.append({
                    "collection": col_name,
                    "config": config_name,
                    "op": op_name,
                    "description": WRITE_OPS[op_name].format(n=ops_per_run, b=bulk_size),
                    **res,
                })
                print(
                    f"{col_name:<16} {config_name:<15} {op_name:<4} "
                    f"{res['median_ms']:>10.3f} {res['avg_ms']:>9.3f} "
                    f"{res['stdev_ms']:>8.3f} {res['docs_per_run']:>7.0f} "
                    f"{res['per_doc_us']:>9.2f} {res['throughput_docs_s']:>10.0f}"
                )

            after = collection_storage(db, scratch.name)
            storage_rows.append({
                "collection": col_name,
                "config": config_name,
                "index_count": before["index_count"],
                "index_build_ms": index_build_ms,
                "doc_count_before": before["doc_count"],
                "doc_count_after": after["doc_count"],
                "data_size_mb_after": after["data_size_mb"],
                "index_size_mb_before": before["total_index_size_mb"],
                "index_size_mb_after": after["total_index_size_mb"],
            })

            if not keep_scratch:
                scratch.drop()
        print()

    base_dir = Path(__file__).resolve().parent
    write_csv_path = base_dir / write_csv
    storage_csv_path = base_dir / storage_csv

    write_fields = [
        "collection", "config", "op", "description",
        "median_ms", "avg_ms", "stdev_ms",
        "docs_per_run", "per_doc_us", "throughput_docs_s",
    ]
    with write_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=write_fields)
        writer.writeheader()
        writer.writerows(write_rows)

    storage_fields = [
        "collection", "config", "index_count", "index_build_ms",
        "doc_count_before", "doc_count_after", "data_size_mb_after",
        "index_size_mb_before", "index_size_mb_after",
    ]
    with storage_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=storage_fields)
        writer.writeheader()
        writer.writerows(storage_rows)

    print(f"Saved write metrics to:   {write_csv_path}")
    print(f"Saved storage metrics to: {storage_csv_path}")

    return write_csv_path, storage_csv_path


# ---------------------------------------------------------------------------
# IEEE-Style Graph Generation
# ---------------------------------------------------------------------------
def generate_graphs(write_csv_path, storage_csv_path, read_csv_path=None, output_dir=None):
    """Generates publication-ready 300 DPI PNG figures from write benchmark CSVs."""
    write_csv_path = Path(write_csv_path)
    storage_csv_path = Path(storage_csv_path)
    if output_dir is None:
        output_dir = write_csv_path.parent / "graphs"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with write_csv_path.open("r", encoding="utf-8") as f:
        write_rows = list(csv.DictReader(f))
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

    configs = [c for c in INDEX_CONFIGS.keys() if any(r["config"] == c for r in write_rows)]
    collections = sorted({r["collection"] for r in write_rows}, key=_parse_doc_count)
    scale_labels = [_format_scale_label(_parse_doc_count(c)) for c in collections]
    ops = list(WRITE_OPS.keys())
    largest_col = collections[-1]
    largest_label = scale_labels[-1]

    def lookup(col, cfg, op, field):
        match = [r for r in write_rows
                 if r["collection"] == col and r["config"] == cfg and r["op"] == op]
        return float(match[0][field]) if match else 0.0

    paths = []

    # -----------------------------------------------------------------------
    # Fig W1: Scalability - Mean Per-Document Write Latency vs Dataset Size
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(len(collections))
    for cfg in configs:
        means, stds = [], []
        for col in collections:
            vals = [lookup(col, cfg, op, "per_doc_us") for op in ops]
            means.append(statistics.mean(vals))
            stds.append(statistics.stdev(vals) if len(vals) > 1 else 0.0)
        ax.errorbar(
            x, means, yerr=stds, marker="o", linewidth=2, capsize=4,
            label=CONFIG_LABELS.get(cfg, cfg), color=CONFIG_COLORS.get(cfg),
        )
    ax.set_xticks(x)
    ax.set_xticklabels(scale_labels)
    ax.set_xlabel("Dataset Size (Documents)")
    ax.set_ylabel("Mean Per-Document Write Latency across W1–W5 (µs)")
    ax.set_title("Write Scalability Across Dataset Sizes (Mean ± SD)")
    ax.set_yscale("log")
    ax.legend(frameon=True)
    fig.tight_layout()
    p = output_dir / "write_fig1_scalability_latency.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    paths.append(p)

    # -----------------------------------------------------------------------
    # Fig W2: Per-Operation Write Latency at Largest Scale
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x = np.arange(len(ops))
    width = 0.8 / max(len(configs), 1)
    for idx, cfg in enumerate(configs):
        vals = [lookup(largest_col, cfg, op, "per_doc_us") for op in ops]
        offset = (idx - (len(configs) - 1) / 2) * width
        bars = ax.bar(
            x + offset, vals, width,
            label=CONFIG_LABELS.get(cfg, cfg), color=CONFIG_COLORS.get(cfg),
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
    ax.set_xticklabels(ops)
    ax.set_xlabel("Write Operation")
    ax.set_ylabel("Per-Document Latency (µs, log scale)")
    ax.set_title(f"Per-Operation Write Latency Comparison ({largest_label} Documents)")
    ax.set_yscale("log")
    ax.margins(y=0.22)
    ax.legend(frameon=True, ncol=2)
    fig.tight_layout()
    p = output_dir / f"write_fig2_op_latency_{largest_label}.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    paths.append(p)

    # -----------------------------------------------------------------------
    # Fig W3: Write Throughput at Largest Scale
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for idx, cfg in enumerate(configs):
        vals = [lookup(largest_col, cfg, op, "throughput_docs_s") for op in ops]
        offset = (idx - (len(configs) - 1) / 2) * width
        ax.bar(
            x + offset, vals, width,
            label=CONFIG_LABELS.get(cfg, cfg), color=CONFIG_COLORS.get(cfg),
            edgecolor="white", linewidth=0.6,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(ops)
    ax.set_xlabel("Write Operation")
    ax.set_ylabel("Throughput (documents/s, log scale)")
    ax.set_title(f"Write Throughput by Index Configuration ({largest_label} Documents)")
    ax.set_yscale("log")
    ax.legend(frameon=True, ncol=2)
    fig.tight_layout()
    p = output_dir / f"write_fig3_throughput_{largest_label}.png"
    fig.savefig(p, dpi=300)
    plt.close(fig)
    paths.append(p)

    # -----------------------------------------------------------------------
    # Fig W4: Read/Write Trade-off at Largest Scale (needs read CSV)
    # -----------------------------------------------------------------------
    read_csv_path = Path(read_csv_path) if read_csv_path else None
    if read_csv_path and read_csv_path.exists():
        with read_csv_path.open("r", encoding="utf-8") as f:
            read_rows = list(csv.DictReader(f))
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        for cfg in configs:
            r_vals = [float(r["avg_ms"]) for r in read_rows
                      if r["collection"] == largest_col and r["config"] == cfg
                      and r["query"] in QUERIES]
            w_vals = [lookup(largest_col, cfg, op, "per_doc_us") for op in ops]
            if not r_vals:
                continue
            rx, wy = statistics.mean(r_vals), statistics.mean(w_vals)
            ax.scatter(rx, wy, s=140, color=CONFIG_COLORS.get(cfg),
                       label=CONFIG_LABELS.get(cfg, cfg), edgecolor="black", zorder=3)
            ax.annotate(CONFIG_LABELS.get(cfg, cfg).split(". ")[0],
                        xy=(rx, wy), xytext=(8, 6), textcoords="offset points",
                        fontsize=9, fontweight="bold")
        ax.set_xscale("log")
        ax.set_xlabel("Mean Read Latency across Q1–Q5 (ms, log scale)")
        ax.set_ylabel("Mean Write Latency across W1–W5 (µs/doc)")
        ax.set_title(f"Read vs Write Trade-off per Index Strategy ({largest_label} Documents)")
        ax.legend(frameon=True)
        fig.tight_layout()
        p = output_dir / f"write_fig4_read_write_tradeoff_{largest_label}.png"
        fig.savefig(p, dpi=300)
        plt.close(fig)
        paths.append(p)
    else:
        print("Read CSV not found; skipping read/write trade-off figure.")

    print(f"Generated {len(paths)} graphs in: {output_dir}")
    for p in paths:
        print(f"  - {p.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MongoDB Write & Index-Maintenance Benchmark")
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Skip MongoDB benchmark and regenerate graphs from existing CSV files.",
    )
    parser.add_argument(
        "--keep-scratch",
        action="store_true",
        help="Keep the *_write_bench scratch collections after the run.",
    )
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    write_csv_path = base_dir / "write_benchmark_results.csv"
    storage_csv_path = base_dir / "write_storage_metrics.csv"
    read_csv_path = base_dir / "read_benchmark_results.csv"

    if not args.plot_only:
        write_csv_path, storage_csv_path = run_benchmark(keep_scratch=args.keep_scratch)

    generate_graphs(write_csv_path, storage_csv_path, read_csv_path=read_csv_path)
