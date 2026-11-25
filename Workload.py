from pymongo import MongoClient

products = MongoClient("mongodb://localhost:27017")["shop"]["products_10000"]

READS = {
    "Q1": {"category": "tops"},                                  # equality, ~20% match
    "Q2": {"brand": "Brand30"},                                   # equality, ~2% match
    "Q3": {"price": {"$gte": 50, "$lte": 100}},                  # range
    "Q4": {"category": "tops", "price": {"$lte": 100}},          # equality + range
}
Q5 = ({"category": "tops", "price": {"$lte": 100}}, [("rating", -1)])   # + sort

for query_name, query in READS.items():
    print(f"Executing {query_name}: {query}")
    count = products.count_documents(query)
    print(f"Count: {count}")

print(f"Executing Q5: {Q5[0]}")
count = products.count_documents(Q5[0])
print(f"Count: {count}")