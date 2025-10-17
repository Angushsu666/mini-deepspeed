import pandas as pd, matplotlib.pyplot as plt
df = pd.read_csv("scaling.csv")
t1 = df.loc[df.world==1, "time_ms"].values[0]
df["speedup"] = t1 / df["time_ms"]
df["eff"] = df["speedup"] / df["world"]
plt.plot(df.world, df.speedup, marker="o"); plt.xlabel("#GPUs"); plt.ylabel("Speedup"); plt.grid(); plt.savefig("speedup.png", dpi=200)
plt.figure(); plt.plot(df.world, df.eff, marker="o"); plt.xlabel("#GPUs"); plt.ylabel("Efficiency"); plt.grid(); plt.savefig("efficiency.png", dpi=200)
