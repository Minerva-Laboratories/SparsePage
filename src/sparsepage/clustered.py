"""Clustered pages (research): after the prefill, the keys of the summarized region (pages 1 .. npg-1; page 0 keeps the
attention sinks) are grouped per KV head into balanced clusters of exactly PAGE tokens, in the query metric
E[q q^T]^(1/2) from the prefill's own queries, and K/V are stored permuted so that each cluster is one page. Keys are
post-RoPE, so attention does not depend on the storage order. Decode is unchanged (same score, select, paged pass and
merge kernels); pages that leave the window after the prefill stay contiguous.

Balanced clustering: k-means (k = #pages), then capacity-constrained assignment (unassigned tokens propose to their
nearest cluster with room, each cluster accepts its closest proposers), a few rounds of centroid update + reassignment."""
import torch

from .cache import SparsePageCache
from .summaries import PAGE, summarize


def balanced_kmeans(X, k, cap, iters=8, rounds=4, seed=0):
    """X (N, D), N = k * cap -> labels (N,) with exactly cap tokens per cluster."""
    N = X.shape[0]
    g = torch.Generator(device=X.device).manual_seed(seed)
    C = X[torch.randperm(N, generator=g, device=X.device)[:k]].clone()
    x2 = (X * X).sum(-1, keepdim=True)

    def dist(C):
        return x2 - 2 * X @ C.T + (C * C).sum(-1)[None]

    for _ in range(iters):                                  # plain k-means for the centroids
        lab = dist(C).argmin(-1)
        S = torch.zeros_like(C).index_add_(0, lab, X)
        cnt = torch.bincount(lab, minlength=k).float()
        keep = cnt > 0
        C[keep] = S[keep] / cnt[keep, None]
    for _ in range(rounds):                                 # balanced assignment + centroid update
        d = dist(C)
        lab = torch.full((N,), -1, dtype=torch.long, device=X.device)
        room = torch.full((k,), cap, dtype=torch.long, device=X.device)
        while (lab < 0).any():                              # unassigned tokens propose to their nearest open cluster;
            un = (lab < 0).nonzero()[:, 0]                  # each cluster accepts its closest proposers up to its room
            du = d[un].masked_fill((room == 0)[None], float("inf"))
            dm, ch = du.min(-1)
            o = torch.argsort(ch.double() * 1e12 + dm.double().clamp(-1e11, 1e11))  # by cluster, then distance
            un, ch = un[o], ch[o]
            start = torch.searchsorted(ch, ch)
            rank = torch.arange(len(ch), device=X.device) - start
            ok = rank < room[ch]
            lab[un[ok]] = ch[ok]
            room -= torch.bincount(ch[ok], minlength=k)
        C = torch.zeros_like(C).index_add_(0, lab, X) / cap
    assert (torch.bincount(lab, minlength=k) == cap).all()
    return lab


class ClusteredPageCache(SparsePageCache):
    def after_prefill(self, qm):
        if self.npg < 3:
            return
        a, b = PAGE, self.npg * PAGE                        # region: pages 1 .. npg-1
        P = self.npg - 1
        for h in range(self.Hkv):
            w, U = torch.linalg.eigh(qm[h].float())
            QM = U @ torch.diag(w.clamp_min(0).sqrt()) @ U.T
            X = self.k[h, a:b].float() @ QM
            lab = balanced_kmeans(X, P, PAGE, seed=h)
            perm = torch.argsort(lab, stable=True) + a
            self.k[h, a:b] = self.k[h, perm]
            self.v[h, a:b] = self.v[h, perm]
        s = summarize(self.k[:, a:b].transpose(0, 1))
        self.mu[:, 1:self.npg], self.U[:, 1:self.npg] = s["mu"].half(), s["U"].half()
        self.lamres[:, 1:self.npg] = s["lamres"]
        self.mx[:, 1:self.npg], self.mn[:, 1:self.npg] = s["mx"].half(), s["mn"].half()
