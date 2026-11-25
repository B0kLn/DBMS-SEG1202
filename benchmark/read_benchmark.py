def time_read(query, sort=None, runs=6):
    times = []
    for i in range(runs):
        cursor = products.find(query)
        if sort:
            cursor = cursor.sort(sort)
        start = time.perf_counter()
        docs = list(cursor)                       # actually fetches the data
        ms = (time.perf_counter() - start) * 1000
        if i > 0:                                 # skip run 1 (warm-up)
            times.append(ms)

    explain_cursor = products.find(query)
    if sort:
        explain_cursor = explain_cursor.sort(sort)
    stats = explain_cursor.explain()["executionStats"]
    return {
        "avg_ms": round(statistics.mean(times), 2),
        "median_ms": round(statistics.median(times), 2),
        "returned": len(docs),
        "docs_examined": stats["totalDocsExamined"],
        "keys_examined": stats["totalKeysExamined"],
    }

print("Q4", time_read({"category": "tops", "price": {"$lte": 100}}))