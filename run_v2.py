"""Re-use the trained policy. Re-time ALNS and adaptive iterated 2-opt on identical tours."""

from run import Policy, D, torch, np, pd, improve, time, Path
from numba import njit

out = Path("results_v2")
out.mkdir(exist_ok=True)


@njit
def length(r, d):
    s = 0.0
    for i in range(len(r)):
        s += d[r[i - 1], r[i]]
    return s


@njit
def descend(r, d):
    n = len(r)
    while True:
        best = -1.0e-10
        a = b = 0
        for i in range(n - 2):
            x, y = r[i - 1], r[i]
            for j in range(i + 1, n if i else n - 1):
                u, v = r[j], r[(j + 1) % n]
                delta = d[x, u] + d[y, v] - d[x, y] - d[u, v]
                if delta < best:
                    best = delta
                    a = i
                    b = j
        if a == b:
            break
        while a < b:
            r[a], r[b] = r[b], r[a]
            a += 1
            b -= 1
    return r


@njit
def search(tours, d, idx, seed):
    np.random.seed(seed)
    best = descend(tours[idx].copy(), d)
    value = length(best, d)
    n = len(best)
    stale = 0
    for k in range(80):
        if k < len(tours):
            r = tours[k].copy()
        else:
            r = best.copy()
            for _ in range(1 + min(4, stale // 10)):
                i, j = np.random.randint(n), np.random.randint(n)
                r[i], r[j] = r[j], r[i]
        r = descend(r, d)
        v = length(r, d)
        if v < value - 1e-10:
            best = r
            value = v
            stale = 0
        else:
            stale += 1
    return best


def main():
    net = Policy().to(D)
    net.load_state_dict(torch.load("results/policy.pt", map_location=D, weights_only=True))
    net.eval()
    rows = []
    for seed in [2026, 2027, 2028]:
        x = np.random.default_rng(seed).random((128, 20, 2))
        inp = torch.tensor(x, dtype=torch.float32, device=D)
        with torch.no_grad():
            net(inp, 20)[1].cpu()
            t = time.perf_counter()
            tours, c, _ = net(inp, 20)
            tours = tours.cpu().numpy()
            idx = c.cpu().numpy().argmin(1)
            ms = 1000 * (time.perf_counter() - t) / len(x)
        routes = []
        for i, xy in enumerate(x):
            d = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1)
            r = tours[i, idx[i]]
            if i == 0:
                search(tours[i], d, idx[i], i)
                improve(r, d, i)
            rec = dict(seed=seed, case=i, pomo=length(r, d), decoder_ms=ms)
            cand = {}
            for name in ["alns", "multi"][:: (-1) ** i]:
                start = time.perf_counter_ns()
                p = (
                    np.array(improve(r, d, i).r)
                    if name == "alns"
                    else search(tours[i], d, idx[i], i)
                )
                rec[name + "_ms"] = (time.perf_counter_ns() - start) / 1e6
                rec[name] = length(p, d)
                cand[name] = p
                assert sorted(p) == list(range(20)) and rec[name] <= rec["pomo"] + 1e-8
            rows.append(rec)
            routes.append([r, cand["alns"], cand["multi"]])
        np.savez_compressed(out / f"{seed}.npz", x=x, routes=routes, tours=tours)
        print(seed, pd.DataFrame(rows[-128:]).mean())
    pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)


if __name__ == "__main__":
    main()
