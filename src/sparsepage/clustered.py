"""Clustered pages (part of the final read; SparsePageCache(pages="clustered"), its default): after the prefill, the
keys of the summarized region (page 0 keeps the attention sinks) are grouped per KV head into balanced clusters of
exactly PAGE tokens, in the query metric E[q q^T]^(1/2) from the prefill's own queries, and K/V are stored permuted so
that each cluster is one page. Keys are post-RoPE, so attention does not depend on the storage order. The score, select,
paged pass and merge are unchanged.

Balanced clustering: k-means (k = #pages), then capacity-constrained assignment (unassigned tokens propose to their
nearest cluster with room, each cluster accepts its closest proposers), a few rounds of centroid update + reassignment."""
import torch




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


def balanced_kmeans_batched(X, k, cap, iters=2, rounds=2, seed=0):
    """All KV heads at once: X (H, N, D), N = k * cap -> labels (H, N) with exactly cap tokens per cluster and head.
    Same algorithm as balanced_kmeans; one launch sequence for every head instead of a Python loop per head."""
    H, N, D = X.shape
    g = torch.Generator(device=X.device).manual_seed(seed)
    C = torch.stack([X[h, torch.randperm(N, generator=g, device=X.device)[:k]] for h in range(H)])
    x2 = (X * X).sum(-1, keepdim=True)
    off = (torch.arange(H, device=X.device) * k)[:, None]

    def dist(C):
        return x2 - 2 * X @ C.transpose(1, 2) + (C * C).sum(-1)[:, None]

    def centroids(lab, C):
        S = torch.zeros(H * k, D, device=X.device).index_add_(0, (lab + off).flatten(), X.reshape(-1, D))
        cnt = torch.bincount((lab + off).flatten(), minlength=H * k).float()
        Cn = C.reshape(-1, D).clone()
        keep = cnt > 0
        Cn[keep] = S[keep] / cnt[keep, None]
        return Cn.view(H, k, D)

    for _ in range(iters):
        C = centroids(dist(C).argmin(-1), C)
    for _ in range(max(rounds, 1)):
        d = dist(C).reshape(H * N, k)
        hidx = torch.arange(H, device=X.device).repeat_interleave(N)
        lab = torch.full((H * N,), -1, dtype=torch.long, device=X.device)
        room = torch.full((H * k,), cap, dtype=torch.long, device=X.device)
        while (lab < 0).any():
            un = (lab < 0).nonzero()[:, 0]
            du = d[un].masked_fill(room.view(H, k)[hidx[un]] == 0, float("inf"))
            dm, ch = du.min(-1)
            gch = ch + hidx[un] * k
            o = torch.argsort(gch.double() * 1e12 + dm.double().clamp(-1e11, 1e11))
            un, ch, gch = un[o], ch[o], gch[o]
            start = torch.searchsorted(gch, gch)
            ok = (torch.arange(len(gch), device=X.device) - start) < room[gch]
            lab[un[ok]] = ch[ok]
            room -= torch.bincount(gch[ok], minlength=H * k)
        lab = lab.view(H, N)
        C = centroids(lab, C)
    assert (torch.stack([torch.bincount(lab[h], minlength=k) for h in range(H)]) == cap).all()
    return lab


def balanced_kmeans_lean(X, k, cap, iters=8, rounds=4, seed=0, chunk=8192, m=16):
    """balanced_kmeans without the (N, k) distance matrix (2 GB per head at 256K tokens): same algorithm, same seeded
    initialisation; distances in token chunks. The balanced assignment keeps each token's m nearest clusters; a token
    whose m candidates are all full gets its full distance row recomputed, so every proposal still goes to the nearest
    cluster with room (identical to balanced_kmeans up to floating-point ties)."""
    N = X.shape[0]
    g = torch.Generator(device=X.device).manual_seed(seed)
    C = X[torch.randperm(N, generator=g, device=X.device)[:k]].clone()
    x2 = (X * X).sum(-1, keepdim=True)
    m = min(m, k)

    def dist(C, idx):
        return x2[idx] - 2 * X[idx] @ C.T + (C * C).sum(-1)[None]

    def chunks():
        for c0 in range(0, N, chunk):
            yield slice(c0, min(N, c0 + chunk))

    for _ in range(iters):
        lab = torch.cat([dist(C, s).argmin(-1) for s in chunks()])
        S = torch.zeros_like(C).index_add_(0, lab, X)
        cnt = torch.bincount(lab, minlength=k).float()
        keep = cnt > 0
        C[keep] = S[keep] / cnt[keep, None]
    for _ in range(rounds):
        tops = [dist(C, s).topk(m, -1, largest=False) for s in chunks()]
        dm_all = torch.cat([t_.values for t_ in tops]); ci_all = torch.cat([t_.indices for t_ in tops])
        del tops
        lab = torch.full((N,), -1, dtype=torch.long, device=X.device)
        room = torch.full((k,), cap, dtype=torch.long, device=X.device)
        while (lab < 0).any():
            un = (lab < 0).nonzero()[:, 0]
            ci = ci_all[un]
            du = dm_all[un].masked_fill(room[ci] == 0, float("inf"))
            dm, j = du.min(-1)
            ch = ci.gather(1, j[:, None])[:, 0]
            ex = torch.isinf(dm).nonzero()[:, 0]              # all m candidates full: nearest open cluster, full row
            for c0 in range(0, len(ex), chunk):
                e_ = ex[c0:c0 + chunk]
                d_ = dist(C, un[e_]).masked_fill((room == 0)[None], float("inf"))
                dm[e_], ch[e_] = d_.min(-1)
            o = torch.argsort(ch.double() * 1e12 + dm.double().clamp(-1e11, 1e11))
            un, ch = un[o], ch[o]
            start = torch.searchsorted(ch, ch)
            rank = torch.arange(len(ch), device=X.device) - start
            ok = rank < room[ch]
            lab[un[ok]] = ch[ok]
            room -= torch.bincount(ch[ok], minlength=k)
        C = torch.zeros_like(C).index_add_(0, lab, X) / cap
    assert (torch.bincount(lab, minlength=k) == cap).all()
    return lab


def _head_order(head_map, Hkv):
    """Validate the static query-to-KV mapping once, before any device work."""
    if not isinstance(head_map, (tuple, list)) or not head_map:
        raise ValueError("head_map must list one KV index for every query head")
    buckets = [[] for _ in range(Hkv)]
    for query, kv in enumerate(head_map):
        if type(kv) is not int or not 0 <= kv < Hkv:
            raise ValueError("invalid KV head in head_map")
        buckets[kv].append(query)
    if any(len(group) != len(buckets[0]) for group in buckets):
        raise ValueError("head_map requires equal group sizes")
    return [i for bucket in buckets for i in bucket]


def query_metric(q, Hkv, stride=4, *, head_map=None):
    """prefill queries (Hkv * G, T, D) post-RoPE -> E[q q^T] per KV head (Hkv, D, D), from every stride-th position,
    averaged over the KV head's query group: the argument of SparsePageCache.after_prefill."""
    if type(stride) is not int or stride <= 0 or type(Hkv) is not int or Hkv <= 0:
        raise ValueError("stride and Hkv must be positive integers")
    if q.ndim != 3 or not q.numel() or q.shape[0] % Hkv or not q.is_floating_point():
        raise ValueError("expected floating queries (Hkv * group_size, tokens, head_dim)")
    x = q[:, ::stride]
    if head_map is not None:
        order = _head_order(head_map, Hkv)
        if len(order) != q.size(0):
            raise ValueError("query count disagrees with head_map")
        x = x.index_select(0, torch.tensor(order, device=q.device))
    x = x.float().reshape(Hkv, -1, q.shape[-1])
    return x.transpose(1, 2) @ x / x.shape[1]


def __getattr__(name):                      # ClusteredPageCache lives in cache.py (which imports this module)
    if name == "ClusteredPageCache":
        from .cache import ClusteredPageCache
        return ClusteredPageCache
    raise AttributeError(name)
