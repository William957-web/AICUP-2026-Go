#!/usr/bin/env python3
"""Sparse ("keyword") matching features for the reverse-lookup verifier (remote CPU).

Everything the reverse lookup has used so far is a dense style vector. Search engines get a lot from the opposite kind
of evidence: exact matches of RARE terms. Here a "document" is one player's side of one game and the terms are
  open_loc      (ordinal of the player's move < 12, point)            absolute opening habits
  open_prefix   the player's first k points as one term, k = 2..8
  reply_abs     (point of the opponent's previous move, point played), the player's first 40 moves
  own_bigram    (point, next own point), first 40 moves
  shape12       (radius-2 pattern before the move, line)              first 100 moves
  reply_shape   (offset to the opponent's previous move, 3x3 pattern, line)
  shape_bigram  (radius-2 pattern, next radius-2 pattern)
  move_rel      (offset to own previous move, offset to the opponent's previous move)
Version 2 (sp_feats.py was the first probe: tf-idf cosine only, +0.001-0.002 in the verifier). Per family, for a
candidate document d (opponent side of a training game) and a question X (own side of its N games):
  cos_mean, cos_max   tf-idf cosine (1 + log tf, idf over the candidate documents) with each game of X
  llr_a, llr_b        query likelihood with a Dirichlet prior (mu = 100 / 1000): sum over the terms t of d of
                      log[(c_X(t) + mu p_bg(t)) / ((n_X + mu) p_bg(t))] - evidence accumulates over many weak matches and a
                      rare shared term counts a lot; p_bg = share of the term among all candidate documents
  pos_norm            the positive part of llr_a per term of d
  others_top10/max    tf-idf cosine with the other candidates of the list (true appearances are one player's games)
Families run in parallel processes. Output sp2_feats_<tag>.npz / sp2_feats_official_<tag>.npz: F [questions, K, 56].
Usage: sp_feats2.py <emb dir> <data dir> [tag=seqe5] [K=100] [processes=8]"""
import os, sys, time, numpy as np, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import goseq
W = sys.argv[1]; DATA = sys.argv[2]; tag = sys.argv[3] if len(sys.argv) > 3 else "seqe5"; K = int(sys.argv[4]) if len(sys.argv) > 4 else 100; t0 = time.time(); M = 100; V = 1 << 22
aux = np.load(f"{W}/aux.npz"); qc = np.load(f"{W}/qcache_r2k2.npz"); c = np.load(f"{W}/matches_{tag}.npz"); cv_rows = c["rows"][:, :K]; om = np.load(f"{W}/official_matches_{tag}.npz"); off_rows = om["rowsO" if "rowsO" in om else "rows_s"][:, :K]; qu = om["qu"].astype(str)
need = np.unique(np.concatenate([cv_rows.ravel(), off_rows.ravel()])); print(f"candidate documents {len(need)} [{time.time()-t0:.0f}s]", flush=True)
FIELDS = ("loc", "c8", "c12", "relopp", "relown", "ploc", "misc")
def side_feats(moves, lens, take_black):
    """per game the chosen side's features: dict of [n, M] arrays + counts"""
    offs = np.r_[0, np.cumsum(lens)].astype(np.int64); n = len(lens); out = {f: np.zeros((n, M), np.uint32) for f in FIELDS}; cnt = np.zeros(n, np.int32)
    for a in range(0, n, 20000):
        b = min(a + 20000, n); fb, fw, nb, nw = goseq.features(moves[offs[a]:offs[b]], offs[a:b + 1] - offs[a], maxm=M); tb = take_black[a:b]
        for f in FIELDS: out[f][a:b] = np.where(tb[:, None], fb[f], fw[f])
        cnt[a:b] = np.where(tb, nb, nw)
    return out, np.minimum(cnt, M)
mt = np.load(f"{DATA}/moves_train.npz"); lens_all = mt["lens"].astype(np.int64); offs_all = np.r_[0, np.cumsum(lens_all)]; mv = mt["moves"]
sel_moves = np.concatenate([mv[offs_all[r]:offs_all[r + 1]] for r in need]); Fd, nd = side_feats(sel_moves, lens_all[need], (aux["color"] != "B")[need]); del sel_moves, mv; print(f"candidate sides ready [{time.time()-t0:.0f}s]", flush=True)
me = np.load(f"{DATA}/moves_eval.npz")
def eval_side(job, colors):
    return side_feats(me[f"{job}_moves"], me[f"{job}_lens"].astype(np.int64), colors == "B")
# cached CV rows: (job, row_id) -> position in the job's eval set
job = qc["row_job"]; rid = qc["row_id"]; Fq = {f: np.zeros((len(job), M), np.uint32) for f in FIELDS}; nq = np.zeros(len(job), np.int32)
for s in ("cohort20", "calib0", "calib1", "calib2", "calib3"):
    Fs, ns = eval_side(s, aux[f"{s}_color"]); pos = {int(r): i for i, r in enumerate(aux[f"{s}_row_id"])}; m = job == s; ix = np.array([pos[int(r)] for r in rid[m]])
    for f in FIELDS: Fq[f][m] = Fs[f][ix]
    nq[m] = ns[ix]
Fo, no = eval_side("official", aux["official_color"]); print(f"question sides ready [{time.time()-t0:.0f}s]", flush=True)
P = np.array([1000003, 998244353, 1000000007, 19260817, 2654435761], np.uint64)
def terms(F, n, fam):
    """(document index, hashed term) of one family"""
    nd_, _ = F["loc"].shape; ar = np.arange(M)[None, :]; valid = ar < n[:, None]; L = F["loc"].astype(np.uint64); line = (F["misc"].astype(np.uint64) >> np.uint64(8))
    def emit(h, mask):       # final mixing (murmur3 fmix64): the multipliers alone leave the low bits almost untouched (998244353 = 119 * 2^23 + 1)
        d, _ = np.nonzero(mask); x = h[mask]; x ^= x >> np.uint64(33); x *= np.uint64(0xff51afd7ed558ccd); x ^= x >> np.uint64(33); x *= np.uint64(0xc4ceb9fe1a85ec53); x ^= x >> np.uint64(33); return d.astype(np.int32), (x % np.uint64(V)).astype(np.int32)
    if fam == "open_loc": return emit(ar.astype(np.uint64) * P[0] + L, valid & (ar < 12))
    if fam == "open_prefix":
        h = np.zeros((nd_, M), np.uint64); acc = np.zeros(nd_, np.uint64)
        for k in range(8): acc = acc * P[1] + L[:, k] + np.uint64(1); h[:, k] = acc
        return emit(h, valid & (ar >= 1) & (ar < 8))
    if fam == "reply_abs": return emit(F["ploc"].astype(np.uint64) * P[0] + L, valid & (ar < 40))
    if fam == "own_bigram":
        h = np.zeros((nd_, M), np.uint64); h[:, :-1] = L[:, :-1] * P[0] + L[:, 1:]; return emit(h, (ar + 1 < n[:, None]) & (ar < 40))
    if fam == "shape12": return emit(F["c12"].astype(np.uint64) * P[2] + line, valid)
    if fam == "reply_shape": return emit(F["relopp"].astype(np.uint64) * P[0] + F["c8"].astype(np.uint64) * P[3] + line, valid)
    if fam == "shape_bigram":
        h = np.zeros((nd_, M), np.uint64); c12 = F["c12"].astype(np.uint64); h[:, :-1] = c12[:, :-1] * P[2] + c12[:, 1:] * P[4]; return emit(h, ar + 1 < n[:, None])
    if fam == "move_rel": return emit(F["relown"].astype(np.uint64) * P[0] + F["relopp"].astype(np.uint64), valid)
FAMS = ["open_loc", "open_prefix", "reply_abs", "own_bigram", "shape12", "reply_shape", "shape_bigram", "move_rel"]; SUB = ["cos_mean", "cos_max", "llr_a", "llr_b", "pos_norm", "others_top10", "others_max"]; MU = (100.0, 1000.0)
pos_need = np.full(len(lens_all), -1, np.int64); pos_need[need] = np.arange(len(need)); gl_cv = [g[g >= 0] for g in qc["games"]]; op = aux["official_player"]; gl_of = [np.flatnonzero(op == q) for q in qu]
def counts(F, n, fam): d, h = terms(F, n, fam); m = sp.csr_matrix((np.ones(len(d), np.float32), (d, h)), shape=(len(n), V)); m.sum_duplicates(); return m
def norm(m): nr = np.sqrt(np.asarray(m.multiply(m).sum(1)).ravel()); return (sp.diags(1.0 / np.maximum(nr, 1e-9)) @ m).tocsr()
def tfidf(T, idf): L = T.copy(); L.data = 1 + np.log(L.data); return norm(L @ sp.diags(idf))
def work(fam):
    t1 = time.time(); Td = counts(Fd, nd, fam); cf = np.asarray(Td.sum(0)).ravel().astype(np.float64); df = np.bincount(Td.indices, minlength=V); pbg = (cf + 0.5) / (cf.sum() + 0.5 * max(int((df > 0).sum()), 1)); idf = np.log((len(nd) + 1.0) / (df + 1.0)).astype(np.float32)
    Md = tfidf(Td, idf); lend = np.asarray(Td.sum(1)).ravel(); res = []
    for gl, rows, F_, n_ in ((gl_cv, cv_rows, Fq, nq), (gl_of, off_rows, Fo, no)):
        T = counts(F_, n_, fam); Mx = tfidf(T, idf); out = np.zeros((len(gl), K, len(SUB)), np.float32)
        for i in range(len(gl)):
            r = pos_need[rows[i]]; C = Md[r]; S = (C @ Mx[gl[i]].T).toarray(); out[i, :, 0] = S.mean(1); out[i, :, 1] = S.max(1)
            sub = T[gl[i]].tocoo(); u, inv = np.unique(sub.col, return_inverse=True); cu = np.bincount(inv, weights=sub.data); nX = cu.sum(); Tr = Td[r]; ln = lend[r]
            for j, mu in enumerate(MU):
                wv = sp.csr_matrix((np.log1p(cu / (mu * pbg[u])).astype(np.float32), (np.zeros(len(u), np.int32), u)), shape=(1, V)); pos = (Tr @ wv.T).toarray().ravel(); out[i, :, 2 + j] = pos + ln * np.log(mu / (nX + mu))
                if j == 0: out[i, :, 4] = pos / np.maximum(ln, 1)
            CC = (C @ C.T).toarray(); np.fill_diagonal(CC, np.nan); out[i, :, 5] = np.nanmean(CC[:, :11], 1); out[i, :, 6] = np.nanmax(CC, 1)
        res.append(out.astype(np.float16))
    print(f"   {fam}: distinct terms {int((df > 0).sum())}, terms per candidate document {lend.mean():.1f} [{time.time()-t1:.0f}s]", flush=True); return res
if __name__ == "__main__":
    import multiprocessing as mp
    NP = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    with mp.get_context("fork").Pool(NP) as pool: R = pool.map(work, FAMS, chunksize=1)
    names = np.array([f"{f}_{s_}" for f in FAMS for s_ in SUB]); Fcv = np.concatenate([r[0] for r in R], 2); Fof = np.concatenate([r[1] for r in R], 2)
    np.savez(f"{W}/sp2_feats_{tag}.npz", F=Fcv, names=names); np.savez(f"{W}/sp2_feats_official_{tag}.npz", F=Fof, names=names, qu=qu); print(f"written sp2_feats_{tag}.npz {Fcv.shape}, sp2_feats_official_{tag}.npz {Fof.shape} [{time.time()-t0:.0f}s]")
