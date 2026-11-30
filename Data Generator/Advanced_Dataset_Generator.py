"""Generate a reproducible e-commerce products dataset in MongoDB.

Edit the SETTINGS below, then run:
    python generate_data.py
"""
import random
import time
from datetime import datetime, timedelta

# ===================== SETTINGS (edit these) =====================
SIZE = 10_000                    # how many products: 10_000 / 100_000 / 500_000
SEED = 42                        # keep the same so everyone gets identical data
URI = "mongodb://localhost:27017"
DB_NAME = "shop"
COLLECTION_NAME = "products_10000"
# ==================================================================

CATEGORIES = ["tops", "bottoms", "shoes", "accessories", "outerwear"]
BRANDS = [f"Brand{i}" for i in range(1, 51)]
TAGS = ["new", "sale", "bestseller", "limited", "eco"]
START_DATE = datetime(2024, 1, 1)


def make_product(i, rng):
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


def generate_products(n, seed=42, start_id=0, chunk=50_000):
    """Yield products in chunks so large sizes don't fill up RAM."""
    rng = random.Random(seed)
    batch = []
    for i in range(start_id, start_id + n):
        batch.append(make_product(i, rng))
        if len(batch) == chunk:
            yield batch
            batch = []
    if batch:
        yield batch


def load(products, n, seed=42):
    """Wipe the collection (and its indexes), then insert n products."""
    products.drop()
    inserted = 0
    for batch in generate_products(n, seed=seed):
        products.insert_many(batch)
        inserted += len(batch)
        print(f"  inserted {inserted:,} / {n:,}")
    return inserted


def main():
    from pymongo import MongoClient
    products = MongoClient(URI)[DB_NAME][COLLECTION_NAME]

    print(f"Generating {SIZE:,} products (seed {SEED}) into {DB_NAME}.{COLLECTION_NAME}")
    start = time.perf_counter()
    load(products, SIZE, seed=SEED)
    print(f"Done: {products.count_documents({}):,} documents in {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()