#!/usr/bin/env python3
"""Bag-of-n-grams identifier (fastText style, CPU only) - a member of a DIFFERENT kind for the identity ensemble.

The Transformer identifiers read a game as a sequence and generalise; what they are comparatively bad at is remembering
exact rare patterns. The sparse matching features of sp_feats.py (same terms) added to the reverse-lookup verifier
although every dense model was already in it, so the same terms are tried here for the main channel:
    one game side -> hashed terms (8 families, see below) -> mean of their embeddings * sqrt(n) -> linear layer -> player
Terms of a player's side of a game (first 100 moves of that player):
  open_loc (ordinal < 12, point) | open_prefix (first k points, k = 2..8) | reply_abs (opponent's previous point, point; 40)
  own_bigram (point, next own point; 40) | shape12 (radius-2 pattern, line) | reply_shape (offset to the opponent's
  previous move, 3x3 pattern, line) | shape_bigram (pattern, next pattern) | move_rel (offset to own / opponent's previous)
Outputs in the format mlread.py expects from any identifier: <emb>/classes_<tag>.npy, <emb>/e_<tag>.npz (own / opp
vectors of the scanned sets), <emb>/train_opp_<tag>.npy, <models>/model_<tag>.pt (out.weight, out.bias).
Usage: ngram_id.py --data data --emb emb --models models --tag ngc [--held calib|none] [--d 256] [--vbits 21] [--epochs 8]"""
import os, sys, time, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import goseq
ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data"); ap.add_argument("--emb", default="emb"); ap.add_argument("--models", default="models"); ap.add_argument("--tag", default="ngc")
ap.add_argument("--held", default="calib"); ap.add_argument("--held-file", default=""); ap.add_argument("--d", type=int, default=256); ap.add_argument("--vbits", type=int, default=21); ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--bs", type=int, default=1024); ap.add_argument("--threads", type=int, default=8); ap.add_argument("--lr-emb", type=float, default=0.1); ap.add_argument("--lr-out", type=float, default=2e-3)
ap.add_argument("--tokdrop", type=float, default=0.2); ap.add_argument("--smooth", type=float, default=0.1); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--scratch", default="", help="folder for memory-mapped token files (removed at the end)")
args = ap.parse_args(); torch.set_num_threads(args.threads); torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed); t0 = time.time(); M = 100; V = 1 << args.vbits
FIELDS = ("loc", "c8", "c12", "relopp", "relown", "ploc", "misc"); P = np.array([1000003, 998244353, 1000000007, 19260817, 2654435761], np.uint64); EVAL = ["cohort20", "official", "calib0", "calib1", "calib2", "calib3"]


def fmix(x):
    x = x.copy(); x ^= x >> np.uint64(33); x *= np.uint64(0xff51afd7ed558ccd); x ^= x >> np.uint64(33); x *= np.uint64(0xc4ceb9fe1a85ec53); x ^= x >> np.uint64(33); return x


def side_tokens(moves, lens, take_black, path=None):
    """tokens of the chosen side of every game: (flat int32 array, int64 pointers [n + 1]). path: keep the tokens in a
    memory-mapped file instead of process memory (the account's memory limit on the workstation is shared with other jobs)"""
    offs = np.r_[0, np.cumsum(lens)].astype(np.int64); n = len(lens); toks, cnts = [], []; ar = np.arange(M)[None, :]; mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.int32, shape=(n * 498,)) if path else None; w = 0
    for a in range(0, n, 50000):
        b = min(a + 50000, n); fb, fw, nb, nw = goseq.features(moves[offs[a]:offs[b]], offs[a:b + 1] - offs[a], maxm=M); tb = take_black[a:b]; F = {f: np.where(tb[:, None], fb[f], fw[f]).astype(np.uint64) for f in FIELDS}; cnt = np.minimum(np.where(tb, nb, nw), M)
        valid = ar < cnt[:, None]; nxt = ar + 1 < cnt[:, None]; L = F["loc"]; line = F["misc"] >> np.uint64(8); z = np.zeros_like(L); fams = []
        fams.append((ar.astype(np.uint64) * P[0] + L, valid & (ar < 12)))
        h = z.copy(); acc = np.zeros(b - a, np.uint64)
        for k in range(8): acc = acc * P[1] + L[:, k] + np.uint64(1); h[:, k] = acc
        fams.append((h, valid & (ar >= 1) & (ar < 8)))
        fams.append((F["ploc"] * P[0] + L, valid & (ar < 40)))
        h = z.copy(); h[:, :-1] = L[:, :-1] * P[0] + L[:, 1:]; fams.append((h, nxt & (ar < 40)))
        fams.append((F["c12"] * P[2] + line, valid))
        fams.append((F["relopp"] * P[0] + F["c8"] * P[3] + line, valid))
        h = z.copy(); h[:, :-1] = F["c12"][:, :-1] * P[2] + F["c12"][:, 1:] * P[4]; fams.append((h, nxt))
        fams.append((F["relown"] * P[0] + F["relopp"], valid))
        H = np.concatenate([fmix(h_ + np.uint64(0x9E3779B97F4A7C15) * np.uint64(i + 1)) % np.uint64(V) for i, (h_, _) in enumerate(fams)], 1); K_ = np.concatenate([m_ for _, m_ in fams], 1)
        t_ = H[K_].astype(np.int32); cnts.append(K_.sum(1))
        if mm is None: toks.append(t_)
        else: mm[w:w + len(t_)] = t_; w += len(t_)
    if mm is not None: mm.flush()
    return (np.concatenate(toks) if mm is None else mm), np.r_[0, np.cumsum(np.concatenate(cnts))].astype(np.int64)


aux = np.load(os.path.join(args.data, "aux.npz")); mt = np.load(os.path.join(args.data, "moves_train.npz")); moves = mt["moves"]; lens = mt["lens"].astype(np.int64); pl = aux["player"]; col = aux["color"]
if args.limit: keep = np.sort(rng.choice(len(lens), args.limit, replace=False)); o_ = np.r_[0, np.cumsum(lens)]; moves = np.concatenate([moves[o_[i]:o_[i + 1]] for i in keep]); lens, pl, col = lens[keep], pl[keep], col[keep]
SCR = (lambda nm: os.path.join(args.scratch, f"tok_{args.tag}_{nm}.npy")) if args.scratch else (lambda nm: None)
if args.scratch: os.makedirs(args.scratch, exist_ok=True)
own_t, own_p = side_tokens(moves, lens, col == "B", SCR("own")); print(f"own sides: {len(lens)} games, {len(own_t) / len(lens):.0f} terms per game [{time.time()-t0:.0f}s]", flush=True)
held = np.unique(np.concatenate([aux[f"{n}_player"] for n in EVAL if n != "official"])) if args.held == "calib" else np.array([], dtype=str)
if args.held_file: held = np.load(args.held_file)
rows = np.flatnonzero(~np.isin(pl, held)); uniq, cls, counts = np.unique(pl[rows], return_inverse=True, return_counts=True); ok = counts[cls] >= 4; rows, cls = rows[ok], cls[ok]; kept, cls = np.unique(cls, return_inverse=True); class_player = uniq[kept]; C = len(kept)
os.makedirs(args.emb, exist_ok=True); np.save(os.path.join(args.emb, f"classes_{args.tag}.npy"), class_player); perm = rng.permutation(len(rows)); rows, cls = rows[perm], cls[perm]; nval = min(20000, len(rows) // 10); va_r, va_c, tr_r, tr_c = rows[:nval], cls[:nval], rows[nval:], cls[nval:]
print(f"classes {C}, training games {len(tr_r)}, validation games {nval}, vocabulary 2^{args.vbits}, d {args.d}", flush=True)
bag = torch.nn.EmbeddingBag(V, args.d, mode="mean", sparse=True); torch.nn.init.normal_(bag.weight, std=0.1); out = torch.nn.Linear(args.d, C)
o1 = torch.optim.Adagrad(bag.parameters(), lr=args.lr_emb); o2 = torch.optim.Adam(out.parameters(), lr=args.lr_out); steps = args.epochs * (len(tr_r) // args.bs); sched = torch.optim.lr_scheduler.LambdaLR(o2, lambda s: max(1 - s / steps, 0.05)); sched1 = torch.optim.lr_scheduler.LambdaLR(o1, lambda s: max(1 - s / steps, 0.05))      # both decay linearly: the bag model memorises quickly (best validation loss after about two epochs at a constant rate)


def embed(tok, ptr, idx, train=False):
    ln = ptr[idx + 1] - ptr[idx]; flat = np.concatenate([tok[ptr[i]:ptr[i + 1]] for i in idx]) if len(idx) else np.zeros(0, np.int32); off = np.r_[0, np.cumsum(ln)[:-1]]
    if train and args.tokdrop > 0:
        k = rng.random(len(flat)) >= args.tokdrop; doc = np.repeat(np.arange(len(idx)), ln); k[off[ln > 0]] = True; flat = flat[k]; ln = np.bincount(doc[k], minlength=len(idx)); off = np.r_[0, np.cumsum(ln)[:-1]]
    return bag(torch.from_numpy(flat.astype(np.int64)), torch.from_numpy(off.astype(np.int64))) * torch.from_numpy(np.sqrt(np.maximum(ln, 1)).astype(np.float32))[:, None]


def evaluate():
    hit1 = hit5 = 0; nll = 0.0
    with torch.no_grad():
        for i0 in range(0, nval, 4096):
            lg = out(embed(own_t, own_p, va_r[i0:i0 + 4096])); y = torch.from_numpy(va_c[i0:i0 + 4096]); t5 = lg.topk(5, 1).indices; hit1 += int((t5[:, 0] == y).sum()); hit5 += int((t5 == y[:, None]).any(1).sum()); nll += float(torch.nn.functional.cross_entropy(lg, y, reduction="sum"))
    return hit1 / nval, hit5 / nval, nll / nval


step = 0
for ep in range(1, args.epochs + 1):
    order = rng.permutation(len(tr_r)); tl = 0.0; nb_ = 0; te = time.time()
    for i0 in range(0, len(order) - args.bs + 1, args.bs):
        b = order[i0:i0 + args.bs]; lg = out(torch.nn.functional.dropout(embed(own_t, own_p, tr_r[b], train=True), 0.1)); loss = torch.nn.functional.cross_entropy(lg, torch.from_numpy(tr_c[b]), label_smoothing=args.smooth)
        o1.zero_grad(); o2.zero_grad(); loss.backward(); o1.step(); o2.step(); sched.step(); sched1.step(); tl += float(loss.detach()); nb_ += 1; step += 1
        if nb_ % 200 == 0: print(f"   epoch {ep} step {nb_}/{len(order) // args.bs} loss {tl / nb_:.3f} {time.time()-t0:.0f}s", flush=True)
    v1, v5, vn = evaluate(); print(f"[{args.tag}] epoch {ep} loss {tl / max(nb_, 1):.3f} {time.time()-t0:.0f}s ({time.time()-te:.0f}s/epoch) | val top1 {v1:.3f} top5 {v5:.3f} nll {vn:.2f}", flush=True)
os.makedirs(args.models, exist_ok=True); torch.save({"out.weight": out.weight.detach().clone(), "out.bias": out.bias.detach().clone()}, os.path.join(args.models, f"model_{args.tag}.pt"))


def vectors(tok, ptr):
    res = np.zeros((len(ptr) - 1, args.d), np.float16)
    with torch.no_grad():
        for i0 in range(0, len(res), 8192): res[i0:i0 + 8192] = embed(tok, ptr, np.arange(i0, min(i0 + 8192, len(res)))).numpy().astype(np.float16)
    return res


del own_t, own_p
if not args.limit:
    opp_t, opp_p = side_tokens(moves, lens, col != "B", SCR("opp")); np.save(os.path.join(args.emb, f"train_opp_{args.tag}.npy"), vectors(opp_t, opp_p)); del opp_t, opp_p; print(f"opponent sides written [{time.time()-t0:.0f}s]", flush=True)
    me = np.load(os.path.join(args.data, "moves_eval.npz")); q = {}
    for n in EVAL:
        ec = aux[f"{n}_color"] == "B"; mv_, ln_ = me[f"{n}_moves"], me[f"{n}_lens"].astype(np.int64); q[f"{n}_row_id"] = aux[f"{n}_row_id"]; q[f"{n}_own"] = vectors(*side_tokens(mv_, ln_, ec)); q[f"{n}_opp"] = vectors(*side_tokens(mv_, ln_, ~ec))
    np.savez(os.path.join(args.emb, f"e_{args.tag}.npz"), **q)
if args.scratch: [os.remove(SCR(nm)) for nm in ("own", "opp") if os.path.exists(SCR(nm))]
print(f"[{args.tag}] done {time.time()-t0:.0f}s", flush=True)
