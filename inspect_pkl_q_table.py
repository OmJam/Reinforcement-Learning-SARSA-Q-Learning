import pickle

pkl_path = "Q-table-Q-Learning.pkl"

with open(pkl_path, "rb") as f:
    Q = pickle.load(f)

print("Loaded:", pkl_path)
print("Type:", type(Q))
print("Number of entries:", len(Q))

# show a few entries
for i, (k, v) in enumerate(Q.items()):
    print(k, "->", v)
    if i >= 10:
        break
