import glob, os
import pandas as pd
import matplotlib.pyplot as plt

d = "dataset/ml-1m/results"
files = {
    "PopSteer": f"{d}/SASRec_SAE_popsteer_ml-1m-results.csv",
    "FA*IR": f"{d}/SASRec_fair_ml-1m-results.csv",
    "IPR": f"{d}/SASRec_ipr_ml-1m-results.csv",
    "PCT": f"{d}/SASRec_pct_ml-1m-results.csv",
    "P-MMF": f"{d}/SASRec_min_reg_ml-1m-results.csv",
    "DUOR": f"{d}/SASRec_duor_ml-1m-results.csv",
    "Random": f"{d}/SASRec_random_ml-1m-results.csv",
}
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for name, path in files.items():
    if not os.path.exists(path):
        print("missing:", path); continue
    df = pd.read_csv(path)
    ax[0].scatter(df["ndcg"], df["covn@10"], s=14, label=name)
    ax[1].scatter(df["ndcg"], df["gini@10"], s=14, label=name)
ax[0].set(xlabel="nDCG@10", ylabel="Item coverage (↑)")
ax[1].set(xlabel="nDCG@10", ylabel="Gini (↓)")
ax[0].legend()
plt.tight_layout(); plt.savefig("fig2_ml1m.png", dpi=200)