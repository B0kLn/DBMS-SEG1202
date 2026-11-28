from pymongo import MongoClient
import csv
from pathlib import Path
import time
import statistics

client = MongoClient("mongodb://localhost:27017")["shop"]
COLLECTIONS = ["products_10000", "products_100000", "products_500000"]

# (query_filter, sort_spec)
QUERIES = {
    "Q1": ({"category": "tops"}, None),                                   # equality (~20%)
    "Q2": ({"brand": "Brand30"}, None),                                   # equality (~2%)
    "Q3": ({"price": {"$gte": 50, "$lte": 100}}, None),                   # range
    "Q4": ({"category": "tops", "price": {"$lte": 100}}, None),           # equality + range
    "Q5": ({"category": "tops", "price": {"$lte": 100}}, [("rating", -1)]),  # equality + range + sort
}

# Each config is a list of index definitions passed to create_index()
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
        [("category", 1), ("price", 1)],                      # for Q1, Q4
        [("category", 1), ("rating", -1), ("price", 1)],      # Q5 (Equality -> Sort -> Range)
    ],
}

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


def time_read(collection, query, sort=None, runs=6):
    times = []
    docs = []
    for i in range(runs):
        cursor = collection.find(query)
        if sort:
            cursor = cursor.sort(sort).allow_disk_use(True)
        start = time.perf_counter()
        docs = list(cursor)                       # actually fetches the data
        ms = (time.perf_counter() - start) * 1000
        if i > 0:                                 # skip run 1 (warm-up)
            times.append(ms)

    explain_cursor = collection.find(query)
    if sort:
        explain_cursor = explain_cursor.sort(sort).allow_disk_use(True)
    explain = explain_cursor.explain()
    stats = explain["executionStats"]
    stages = " -> ".join(get_plan_stages(explain["queryPlanner"]["winningPlan"]))

    return {
        "median_ms": round(statistics.median(times), 2),
        "avg_ms": round(statistics.mean(times), 2),
        "server_ms": stats["executionTimeMillis"],
        "returned": len(docs),
        "docs_examined": stats["totalDocsExamined"],
        "keys_examined": stats["totalKeysExamined"],
        "plan": stages,
    }


def apply_indexes(collection, index_list):
    collection.drop_indexes()
    for idx in index_list:
        collection.create_index(idx)
    client.command({"planCacheClear": collection.name})


def run_benchmark(runs=6, output_csv="read_benchmark_results.csv"):
    header = (
        f"{'Collection':<16} {'Config':<14} {'Q':<4} "
        f"{'Median(ms)':>10} {'Avg(ms)':>9} {'Srv(ms)':>8} "
        f"{'Returned':>9} {'DocsExam':>10} {'KeysExam':>10}  Plan"
    )
    print(header)
    print("-" * len(header))

    rows = []
    for col_name in COLLECTIONS:
        collection = client[col_name]
        for config_name, index_list in INDEX_CONFIGS.items():
            apply_indexes(collection, index_list)
            for q_name, (query, sort) in QUERIES.items():
                res = time_read(collection, query, sort=sort, runs=runs)
                rows.append({
                    "collection": col_name,
                    "config": config_name,
                    "query": q_name,
                    **res,
                })
                print(
                    f"{col_name:<16} {config_name:<14} {q_name:<4} "
                    f"{res['median_ms']:>10.2f} {res['avg_ms']:>9.2f} {res['server_ms']:>8} "
                    f"{res['returned']:>9} {res['docs_examined']:>10} {res['keys_examined']:>10}  "
                    f"{res['plan']}"
                )
        print()

    csv_path = Path(__file__).resolve().parent / output_csv
    fieldnames = [
        "collection",
        "config",
        "query",
        "median_ms",
        "avg_ms",
        "server_ms",
        "returned",
        "docs_examined",
        "keys_examined",
        "plan",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved CSV to: {csv_path}")


if __name__ == "__main__":
    run_benchmark(runs=6)