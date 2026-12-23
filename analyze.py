from pathlib import Path
import os, numpy as np, pandas as pd

os.chdir(Path(__file__).resolve().parent)
out = Path("results_v2")


def read(name="runs"):
    return pd.read_csv(out / (name + ".csv"))


def save(df, name):
    print(name, df.to_string())
    df.to_csv(out / (name + ".csv"))


a = read()
assert len(a) == 384
for seed, part in a.groupby("seed"):
    z = np.load(out / f"{seed}.npz")
    for i, pts in enumerate(z["x"]):
        r = z["routes"][i]
        assert np.all(np.sort(r) == np.arange(20))
        dist = np.linalg.norm(pts[r] - pts[np.roll(r, 1, axis=1)], axis=-1).sum(1)
        assert np.allclose(dist, part.iloc[i][["pomo", "alns", "multi"]].to_numpy(float))
assert (a.multi <= a.pomo + 1e-8).all()
save(a.groupby("seed")[["pomo", "alns", "multi", "alns_ms", "multi_ms"]].mean(), "seeds")
save(a[["pomo", "alns", "multi", "alns_ms", "multi_ms", "decoder_ms"]].describe().T, "summary")
print("wins/ties vs ALNS", (a.multi < a.alns - 1e-8).sum(), (abs(a.multi - a.alns) < 1e-8).sum())
