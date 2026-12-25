"""Beat the slime mould entry: 2-edge-connected peak core + connected greedy coverage.

Params: target_det=1.30, target_cov=0.77 (practice score 72.7, 5/5 cities beaten).

Reads city.json (people, peaks) -> writes network.json (nodes, links, peaks).
"""

import sys, json, math, time, heapq
import numpy as np
import networkx as nx
from scipy.spatial import Delaunay, cKDTree


def _delaunay_edges(P):
    try:
        tri = Delaunay(P)
    except Exception:  # degenerate (e.g. collinear) peaks: jitter a copy until Qhull succeeds
        rng = np.random.default_rng(7)
        Q = np.asarray(P, float).copy()
        for _ in range(8):
            try:
                tri = Delaunay(Q); break
            except Exception:
                Q += rng.normal(0, 1e-3, Q.shape)
        else:
            return [(i, i + 1) for i in range(len(P) - 1)]
    es = set()
    for s in tri.simplices:
        for a, b in ((s[0], s[1]), (s[1], s[2]), (s[2], s[0])):
            es.add((min(int(a), int(b)), max(int(a), int(b))))
    return sorted(es)


def _fw(adj):
    D = adj.copy()
    for k in range(len(D)):
        D = np.minimum(D, D[:, [k]] + D[[k], :])
    return D


def _det_mean(D, EUC, iu):
    return float(np.mean(D[iu] / EUC[iu]))


def _all_peaks_2ec(n, links):
    G = nx.Graph(); G.add_nodes_from(range(n)); G.add_edges_from(links)
    if not nx.is_connected(G):
        return False
    br = list(nx.bridges(G))
    if not br:
        return True
    H = G.copy(); H.remove_edges_from(br)
    for c in nx.connected_components(H):
        if len(c) == n:
            return True
    return False


def peak_core(P, target_det=1.30, verbose=True, tries=6, seed=12345, topk=3):
    """Delaunay over peaks; multi-start randomized greedy prune (6 tries) + 1-for-1 swap local search.
    Keeps all peaks 2-edge-connected and mean peak detour <= target_det."""
    n = len(P); P = np.asarray(P, float)
    EUC = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    iu = np.triu_indices(n, 1)
    base = _delaunay_edges(P)
    rng = np.random.default_rng(seed)
    best = None
    for tr in range(tries):
        links = set(base)
        adj = np.full((n, n), np.inf); np.fill_diagonal(adj, 0.0)
        for a, b in links: adj[a, b] = adj[b, a] = EUC[a, b]
        D = _fw(adj); cur = _det_mean(D, EUC, iu)
        while True:
            cands = []
            for e in list(links):
                links.discard(e)
                if _all_peaks_2ec(n, links):
                    A2 = adj.copy(); A2[e[0], e[1]] = A2[e[1], e[0]] = np.inf
                    d = _det_mean(_fw(A2), EUC, iu)
                    if d <= target_det:
                        cands.append(((d - cur) / EUC[e[0], e[1]], e, d, A2))
                links.add(e)
            if not cands: break
            cands.sort(key=lambda x: x[0])
            k = min(topk if tr > 0 else 1, len(cands))
            g, e, d, A2 = cands[int(rng.integers(k))]
            links.discard(e); adj = A2; cur = d
        L = float(sum(EUC[a, b] for a, b in links))
        if best is None or L < best[0]: best = [L, set(links), cur]
    cand_f = [tuple(e) for e in base]
    for _ in range(3):
        improved = False
        for e in sorted(best[1], key=lambda x: -EUC[x]):
            if e not in best[1]: continue
            le = EUC[e]
            for f in cand_f:
                if f in best[1] or EUC[f] >= le - 1e-9: continue
                trial = (best[1] - {e}) | {f}
                if not _all_peaks_2ec(n, trial): continue
                adj2 = np.full((n, n), np.inf); np.fill_diagonal(adj2, 0.0)
                for a, b in trial: adj2[a, b] = adj2[b, a] = EUC[a, b]
                d = _det_mean(_fw(adj2), EUC, iu)
                if d <= target_det:
                    best = [float(sum(EUC[a, b] for a, b in trial)), trial, d]; improved = True; break
            if improved: break
        if not improved: break
    links = sorted(best[1])
    if verbose: print(f'  core pruned: {len(links)} edges {best[0]:.0f} km det {best[2]:.3f}', flush=True)
    return links, best[2]


def seg_pt_samples(nodes_xy, links, step=0.04):
    pts = []
    for a, b in links:
        p, q = nodes_xy[a], nodes_xy[b]
        L = math.hypot(*(q - p))
        m = max(2, int(L / step) + 1)
        pts.append(p + (q - p) * np.linspace(0, 1, m)[:, None])
    return np.vstack(pts) if pts else np.zeros((0, 2))


def pick_anchors(cells, peaks, rmin=1.15, cap=320):
    """greedy: densest cells, at least rmin away from peaks and other anchors"""
    order = np.argsort(-cells[:, 2], kind="stable")
    base = [np.asarray(peaks, float)]
    chosen = []
    pts = [np.asarray(peaks, float)]
    for i in order:
        if len(chosen) >= cap:
            break
        x = cells[i, :2]
        allp = np.vstack(pts)
        if np.hypot(*(allp - x).T).min() >= rmin:
            pts.append(x[None, :]); chosen.append(i)
    return np.array(chosen, dtype=int)


def solve(city, target_det=1.30, target_cov=0.85, anchor_cap=1200, anchor_r=0.7, lmax=2.0, verbose=True, prune=True):
    t0 = time.time()
    X = np.asarray(city["people"], float); P = np.asarray(city["peaks"], float)
    pop = X[:, 2]; TOTAL = pop.sum()
    nP = len(P)
    core_links, core_det = peak_core(P, target_det, verbose)

    # ---- coverage anchors + candidate edges
    ai = pick_anchors(X, P, anchor_r, anchor_cap)
    S = np.vstack([P, X[ai, :2]]); nS = len(S)
    if verbose: print(f'  anchors: {len(ai)} (total pts {nS}) t={time.time()-t0:.0f}s', flush=True)
    tri = Delaunay(S); es = set()
    for s in tri.simplices:
        for a, b in ((s[0], s[1]), (s[1], s[2]), (s[2], s[0])):
            es.add((min(int(a), int(b)), max(int(a), int(b))))
    SEUC = np.hypot(S[:, None, 0] - S[None, :, 0], S[:, None, 1] - S[None, :, 1])
    cand = sorted(e for e in es if SEUC[e] <= lmax and e[0] >= nP)

    celltree = cKDTree(X[:, :2])
    samp = seg_pt_samples(P, core_links, 0.04)
    st = cKDTree(samp)
    covered = st.query(X[:, :2])[0] <= 1.0
    covw = float(pop[covered].sum())
    if verbose: print(f'  core coverage {covw/TOTAL:.3f} t={time.time()-t0:.0f}s', flush=True)

    def edge_cells(a, b):
        p, q = S[a], S[b]; L = SEUC[a, b]
        mid = (p + q) / 2
        ids = celltree.query_ball_point(mid, 1.0 + L / 2 + 0.05)
        if not ids: return np.zeros(0, dtype=int)
        ids = np.asarray(ids); C = X[ids, :2]
        v = q - p; tt = np.clip(((C - p) @ v) / max(L * L, 1e-12), 0, 1)
        proj = p + tt[:, None] * v
        d = np.hypot(C[:, 0] - proj[:, 0], C[:, 1] - proj[:, 1])
        return ids[d <= 1.0]

    ecells = {}
    for e in cand:
        ecells[e] = edge_cells(*e)

    # active: peaks always; anchors within 0.55 km of a core edge are spliced in when used
    active = np.zeros(nS, bool); active[:nP] = True
    attach = {}   # S-index -> (core_edge_idx, t, distance, proj point)
    if len(samp):
        dn, _ = st.query(S[nP:])
        for j in np.where(dn <= 0.55)[0]:
            a = nP + j; pt = S[a]
            best = None
            for ei, (u, v) in enumerate(core_links):
                pu, pv = P[u], P[v]; vv = pv - pu; L2 = float(vv @ vv)
                t = float(np.clip(((pt - pu) @ vv) / L2, 0, 1)); pr = pu + t * vv
                d = float(np.hypot(*(pt - pr)))
                if best is None or d < best[2]: best = (ei, t, d, pr)
            if best is not None and best[2] <= 0.60:
                attach[a] = best; active[a] = True

    inc = {i: [] for i in range(nS)}
    for e in cand:
        inc[e[0]].append(e); inc[e[1]].append(e)
    heap = []; pushed = set()
    def push_from(u):
        for e in inc[u]:
            if e not in pushed:
                pushed.add(e)
                w = float(pop[ecells[e]].sum())
                if w > 0:
                    heapq.heappush(heap, (-w / SEUC[e], e))
    for i in range(nP): push_from(i)
    for a in attach: push_from(a)
    chosen = []
    while heap and covw / TOTAL < target_cov:
        neg, e = heapq.heappop(heap)
        a, b = e
        cl = ecells[e]
        gain = float(pop[cl][~covered[cl]].sum())
        if gain <= 0:
            continue
        g2 = gain / SEUC[e]
        if heap and g2 < -heap[0][0] - 1e-12:
            heapq.heappush(heap, (-g2, e)); continue
        chosen.append(e)
        for x in e:
            if not active[x]:
                active[x] = True; push_from(x)
        covered[cl] = True; covw += gain
    if verbose: print(f'  coverage reached {covw/TOTAL:.3f} with {len(chosen)} spur edges t={time.time()-t0:.0f}s', flush=True)

    # ---- assemble: peaks + used anchors + splice points on core edges
    used = sorted({x for e in chosen for x in e})
    nodes = [(float(p[0]), float(p[1])) for p in P]; remap = {}
    for a in used:
        remap[a] = len(nodes); nodes.append((float(S[a][0]), float(S[a][1])))
    splits = {}
    for a in used:
        if a in attach:
            ei, t, d, pr = attach[a]
            splits.setdefault(ei, []).append((t, a, pr))
    links = []
    for ei, (u, v) in enumerate(core_links):
        if ei not in splits:
            links.append((u, v)); continue
        pts = sorted(splits[ei], key=lambda x: x[0])
        prev = u
        for t, a, pr in pts:
            pid = len(nodes); nodes.append((float(pr[0]), float(pr[1])))
            links.append((prev, pid)); prev = pid
            links.append((pid, remap[a]))
        links.append((prev, v))
    for a, b in chosen:
        links.append((remap[a], remap[b]))

    # ---------- prune pass: drop spare edges while coverage >= target and peaks stay 2-edge-connected
    if prune:
        links_arr = [tuple(l) for l in links]
        def cov_of(ls):
            pts = seg_pt_samples(np.array(nodes), ls, 0.05)
            if len(pts) == 0: return 0.0
            covered = cKDTree(pts).query(X[:, :2])[0] <= 1.0
            return float(pop[covered].sum()) / TOTAL
        cur_cov = cov_of(links_arr)
        ncore = len(links) - len(chosen)
        order = list(range(len(links_arr) - 1, ncore - 1, -1))
        changed = True
        while changed:
            changed = False
            for ei in order:
                if ei >= len(links_arr): continue
                cand_list = links_arr[:ei] + links_arr[ei+1:]
                if not _all_peaks_2ec(len(nodes), cand_list):
                    continue
                c = cov_of(cand_list)
                if c >= target_cov - 1e-9:
                    links_arr = cand_list; cur_cov = c; changed = True
                    order = [x for x in order if x != ei]
                    break
        links = links_arr
        if verbose: print(f'  after prune: {len(links)} links cov {cur_cov:.3f} t={time.time()-t0:.0f}s', flush=True)
    return {"nodes": nodes, "links": [[int(a), int(b)] for a, b in links], "peaks": list(range(nP))}


if __name__ == "__main__":
    import sys
    city = json.load(open(sys.argv[1]))
    net = solve({"people": city["people"], "peaks": city["peaks"]},
                target_det=1.30, target_cov=0.77, anchor_cap=1200, anchor_r=0.7, lmax=2.0, verbose=False, prune=True)
    json.dump(net, open(sys.argv[2], "w"))
