import random
from datetime import datetime, timedelta
from pymongo import MongoClient

products_col = [10000,100000,500000]
col_seeds = [42,43,12]

CATEGORIES = ["tops", "bottoms", "shoes", "accessories", "outerwear"]
BRANDS = [f"Brand{i}" for i in range(1, 51)]          # 50 brands
TAGS = ["new", "sale", "bestseller", "limited", "eco"]

def generate_products(n, seed=12):
    random.seed(seed)
    start = datetime(2024, 1, 1)
    docs = []
    for i in range(n):
        docs.append({
            "sku": f"SKU{i:07d}",
            "name": f"Product {i}",
            "category": random.choice(CATEGORIES),
            "brand": random.choice(BRANDS),
            "price": round(random.uniform(5, 500), 2),
            "stock": random.randint(0, 200),
            "rating": round(random.uniform(1, 5), 1),
            "tags": random.sample(TAGS, k=random.randint(0, 3)),
            "created_at": start + timedelta(days=random.randint(0, 700)),
        })
    return docs

for i in range(0,3):
    products = MongoClient("mongodb://localhost:27017")["shop"]["products_" + str(products_col[i])]
    products.delete_many({})                  # start clean
    products.insert_many(generate_products(products_col[i], col_seeds[i]))
    print(products.count_documents({}))   