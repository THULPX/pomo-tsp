"""Small attention policy and POMO training loop, with upstream ALNS search."""

import os, sys, time, math
from pathlib import Path

os.chdir(Path(__file__).parent)
sys.path.insert(0, "upstream/ALNS")
import torch, numpy as np, pandas as pd
from torch import nn
from alns import ALNS
from alns.accept import HillClimbing
from alns.select import RouletteWheel
from alns.stop import MaxIterations

torch.set_num_threads(4)
D = "cuda" if torch.cuda.is_available() else "cpu"


class Policy(nn.Module):
    def __init__(self, h=64):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(2, h),
            *[nn.TransformerEncoderLayer(h, 4, 128, dropout=0, batch_first=True) for _ in range(2)]
        )
        self.context = nn.Linear(3 * h, h)
        self.key = nn.Linear(h, h)
        self.glimpse = nn.MultiheadAttention(h, 4, batch_first=True)

    def forward(self, x, starts):
        b, n, _ = x.shape
        H = self.enc(x)
        key = self.key(H).transpose(1, 2)
        idx = torch.arange(b, device=D)[:, None]
        cur = torch.arange(starts, device=D).expand(b, -1)
        start = H[idx, cur]
        graph = H.mean(1, keepdim=True).expand_as(start)
        seen = torch.zeros(b, starts, n, dtype=torch.bool, device=D)
        tour = [cur]
        logp = 0
        for _ in range(n - 1):
            seen = seen.scatter(-1, cur.unsqueeze(-1), True)
            q = self.context(torch.cat([start, H[idx, cur], graph], -1))
            z = self.glimpse(q, H, H, attn_mask=seen.repeat_interleave(4, 0), need_weights=False)[0]
            scores = 10 * torch.tanh((z @ key) / math.sqrt(H.size(-1)))
            lp = scores.masked_fill(seen, -torch.inf).log_softmax(-1)
            cur = (
                (lp - torch.empty_like(lp).exponential_().log()).argmax(-1)
                if self.training
                else lp.argmax(-1)
            )
            logp = logp + lp.gather(-1, cur.unsqueeze(-1)).squeeze(-1)
            tour.append(cur)
        tour = torch.stack(tour, -1)
        points = x[idx[:, :, None], tour]
        length = (points - points.roll(1, 2)).norm(dim=-1).sum(-1)
        return tour, length, logp


class Route:
    def __init__(self, r, d):
        self.r = list(r)
        self.d = d

    def objective(self):
        return sum(self.d[a, b] for a, b in zip(self.r, self.r[1:] + self.r[:1]))


def random_remove(s, rng):
    return cut(s, rng.choice(s.r, 5, replace=False))


def cut(s, ids):
    return Route([a for a in s.r if a not in ids], s.d)


def nearby(s, rng):
    return cut(s, s.d[rng.choice(s.r)].argsort()[:5])


def repair(s, rng):
    r = s.r.copy()
    d = s.d
    for c in rng.permutation(sorted(set(range(len(d))) - set(r))):
        k = min(range(len(r)), key=lambda i: d[r[i - 1], c] + d[c, r[i]] - d[r[i - 1], r[i]])
        r.insert(k, c)
    return Route(r, d)


def improve(route, d, seed):
    a = ALNS(np.random.default_rng(seed))
    for fn in [random_remove, nearby]:
        a.add_destroy_operator(fn)
    a.add_repair_operator(repair)
    return a.iterate(
        Route(route, d), RouletteWheel([6, 3, 1, 0.1], 0.8, 2, 1), HillClimbing(), MaxIterations(80)
    ).best_state


def main():
    torch.manual_seed(13)
    net = Policy().to(D)
    opt = torch.optim.Adam(net.parameters(), lr=0.0005)
    t = time.perf_counter()
    history = []
    for step in range(501):
        x = torch.rand(96, 20, 2, device=D)
        _, c, p = net(x, 8)
        loss = ((c - c.mean(1, keepdim=True)) * p).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1)
        opt.step()
        if step % 25 == 0:
            history.append([step, c.mean().item(), time.perf_counter() - t])
            print(D, history[-1], flush=True)
    pd.DataFrame(history, columns=["step", "length", "seconds"]).to_csv(
        "results/training.csv", index=False
    )
    torch.save(net.state_dict(), "results/policy.pt")
    net.eval()
    x = np.random.default_rng(2026).random((128, 20, 2))
    t = time.perf_counter()
    with torch.no_grad():
        tours, c, _ = net(torch.tensor(x, dtype=torch.float32, device=D), 20)
        tours = tours.cpu().numpy()
        c = c.cpu().numpy()
    batch_s = time.perf_counter() - t
    rows = []
    paths = []
    for i, xy in enumerate(x):
        d = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1)
        r = tours[i, c[i].argmin()]
        start = time.perf_counter()
        sol = improve(r, d, i)
        ms = (time.perf_counter() - start) * 1000
        assert sorted(sol.r) == sorted(r) == list(range(20))
        cost = Route(r, d).objective()
        assert sol.objective() <= cost + 1e-8 and abs(cost - c[i].min()) < 1e-4
        paths.append(sol.r)
        rows.append(
            dict(
                case=i,
                single=Route(tours[i, 0], d).objective(),
                pomo=cost,
                alns=sol.objective(),
                batch_ms_per_case=batch_s * 1000 / len(x),
                extra_ms=ms,
            )
        )
    np.savez("results/routes.npz", x=x, tours=tours, chosen=c.argmin(1), alns=paths)
    out = pd.DataFrame(rows)
    out.to_csv("results/runs.csv", index=False)
    print(out.mean())


if __name__ == "__main__":
    main()
