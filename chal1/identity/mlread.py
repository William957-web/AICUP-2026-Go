#!/usr/bin/env python3
"""Maximum-likelihood read-out of the identity channel (GPU, self-contained for the remote machine).

The first read-out (idread.py) built the opponent -> rank tables from the 11-14% of training games whose opponent is
recognised with p >= 0.9 and shrank everything else to a label-level table. Here the same model
    P(owner label = L | opponent's moves x, game type h)  ~  share_h(L) * (u + sum_k P(k|x) q_{k,h}(L) / share_h(L))
is FITTED by maximum likelihood on every training game (the owner's label is known there):
  P(k|x)   softmax(logits / T + beta_k) over ALL classes; T and the per-account offsets beta learned (beta = how often
           an account is met as an opponent, which the identifier, trained on owned games, cannot know)
  q_{k,h}  softmax_L(G_h[label of k, L] + delta_k), ridge penalty lambda on delta: accounts with little evidence stay
           at the learned label-level table G. tie=1: one delta per account on the axis of ITS OWN displayed rank,
           shared by the three game types (owner label = displayed rank of the opponent - shift of the game type)
  weights  a training game counts (games of its owner)^-alpha; alpha=0.5 moves the fit from "per game" towards "per
           player" (a test question is one player); label shares use the same weights
The opponent side of a training game is new to the identifier, exactly like a test game, so the fit is honest; games
owned by calibration players are left out when the model is a conservative one (its class layer has no calibration players).

  mlread.py <dir> <tag[+tag...]> [device=cuda:0] [lambdas=3] [alpha=0.5] [beta=1] [tie=0] [probe=0] [energy=0] [half=-1] [mask=tag:share] [bs=8192] [exclude=players.npy] [dbcpu=0] [ow=0|1|2|3|4] [soft=0] [named=0] [bag=0] [tscale=] [suffix=]
Several tags joined by '+' = their logits are averaged before the read-out, one learned temperature each. The first
tag fixes the class set; a later tag may be a conservative model inside an all-player ensemble (it does not know the
calibration players): it then acts as a partial expert on the classes it knows. mask=tag:0.69 hides a random 31% of a
model's classes to test that rule in CV.
<dir>: aux.npz, e_<tag>.npz, train_opp_<tag>.npy, model_<tag>.pt (or ../models/), qcache_r2k2.npz (CV mode).
Writes terms_ml_<tags joined by '-'>_l<lambda><suffix>.npz : A[row, L] likelihood ratios per question game (cohort rows
of the question cache; for all-player models: official games in e_<tag>.npz order) and the fitted u, T."""
import os, sys, time
import numpy as np, torch
F = torch.nn.functional
W = sys.argv[1]; tags = sys.argv[2].split("+"); dev = torch.device(sys.argv[3] if len(sys.argv) > 3 else "cuda:0"); LAMS = [float(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "3").split(",")]
OPT = dict(kv.split("=") for kv in sys.argv[5:]); ALPHA = float(OPT.get("alpha", 0.5)); PROBE = int(OPT.get("probe", 0)); BETA = int(OPT.get("beta", 1)); TIE = int(OPT.get("tie", 0)); ENERGY = int(OPT.get("energy", 0)); SUF = OPT.get("suffix", ""); EP = int(OPT.get("epochs", 12))
t0 = time.time(); torch.manual_seed(0); CAL = ["cohort20", "calib0", "calib1", "calib2", "calib3"]; name = "-".join(tags)
aux = np.load(f"{W}/aux.npz"); pl = aux["player"]; rk = aux["rank"].astype(np.int64); typ = np.where(aux["hd"] == 0, 0, np.where(aux["color"] == "B", 1, 2)); SHIFT = torch.tensor([0, 1, -1], device=dev)
OW = int(OPT.get("ow", 0)); OWF, OWC = {0: ("", 1), 1: ("lastown", 2), 2: ("resown", 2), 3: ("res3own", 3), 4: ("resmixown", 2)}[OW]; NT = 3 * OWC
# ow=1: six game types = the three above x "the owner made the last recorded move" (winner proxy, lastown.py); the per-account tables stay shared
# ow=2: the same with "the owner is ahead in the final position" (result network, result_cnn.py); ow=3: nine types, behind / close / ahead (res3own.npz, values 0-2); ow=4: as ow=2 but the scanned games use the engine's own verdict (test of how much a more accurate result would add)
if OW: LO = np.load(f"{W}/{OWF}.npz"); typ = typ + 3 * LO["train"].astype(np.int64); assert not int(OPT.get("tie", 0))
calp = np.unique(np.concatenate([aux[f"{n}_player"] for n in CAL])); is_cal = np.isin(pl, calp)
def model_path(t): return f"{W}/model_{t}.pt" if os.path.exists(f"{W}/model_{t}.pt") else f"{W}/../models/model_{t}.pt"
def classes(cons):
    rows = np.flatnonzero(~is_cal) if cons else np.arange(len(pl)); uniq, cls, counts = np.unique(pl[rows], return_inverse=True, return_counts=True)
    ok = counts[cls] >= 4; r2, c2 = rows[ok], cls[ok]; kept, c2 = np.unique(c2, return_inverse=True); return uniq[kept]
def class_list(t):
    """the players a model knows, in the order of its class layer: saved by seq_id3.py, else inferred for the older models"""
    if os.path.exists(f"{W}/classes_{t}.npy"): return np.load(f"{W}/classes_{t}.npy")
    n = torch.load(model_path(t), map_location="cpu")["out.weight"].shape[0]; c = classes(True); return c if n == len(c) else classes(False)
class_player = class_list(tags[0]); C = len(class_player)
# owners whose labels may not be used (the CV targets): given, or all calibration players when the first model does not know them
EXCL = np.load(OPT["exclude"]) if "exclude" in OPT else (calp if not np.isin(calp, class_player).any() else np.array([], dtype=str)); conservative = len(EXCL) > 0
rows = np.flatnonzero(~np.isin(pl, EXCL)); first = {}; [first.setdefault(p, r) for p, r in zip(pl.tolist(), rk.tolist())]; class_rank = np.array([first[p] for p in class_player.tolist()], dtype=np.int64)
DBDEV = torch.device("cpu") if int(OPT.get("dbcpu", 0)) else dev      # dbcpu=1: keep the embeddings of the training games in host memory (many models next to a training job on the same card)
Wc, bc, D, KNOWN = [], [], [], []           # KNOWN[m]: None = the model knows every class; else LongTensor of the classes (in the full order) it knows
MASK = dict((kv.split(":")[0], float(kv.split(":")[1])) for kv in OPT.get("mask", "").split(",") if kv)        # simulation: tag:share of classes a model keeps
for t in tags:
    mp = model_path(t); sd = torch.load(mp, map_location="cpu"); nt = sd["out.weight"].shape[0]; wt, bt = sd["out.weight"].float(), sd["out.bias"].float(); known = None; cl = class_list(t); assert len(cl) == nt, (t, nt, len(cl))
    if not np.array_equal(cl, class_player):  # a model that knows fewer players than the first one: a partial expert on the classes it knows
        known = np.searchsorted(class_player, cl); assert known.max() < C and np.array_equal(class_player[known], cl), f"{t}: its classes are not a subset of those of {tags[0]}"
    if t in MASK:                            # hide a random part of a model's classes to test the partial-expert rule in CV
        keep = np.sort(np.random.default_rng(7).choice(nt, int(MASK[t] * nt), replace=False)); wt, bt = wt[keep], bt[keep]; known = keep if known is None else known[keep]
    Wc.append(wt.to(dev)); bc.append(bt.to(dev)); D.append(torch.from_numpy(np.load(f"{W}/train_opp_{t}.npy")).to(DBDEV)); KNOWN.append(None if known is None else torch.from_numpy(known).to(dev))          # float16 on the GPU
assert KNOWN[0] is None, "the first tag must know every class"; NFULL = sum(k is None for k in KNOWN)
own_cls = np.full(len(pl), -1, np.int64); pos = {p: i for i, p in enumerate(class_player)}; own_cls[rows] = np.array([pos.get(p, -1) for p in pl[rows]])
HALF = int(OPT.get("half", -1))            # fit only on the games of this half (half.npy): for students taught on the other half (teacher_soft.py)
fit_rows = rows if HALF < 0 else rows[np.load(f"{W}/half.npy")[rows] == HALF]; BAG = int(OPT.get("bag", 0))
if BAG: fit_rows = fit_rows[np.random.default_rng(1000 + BAG).random(len(fit_rows)) < 0.8]; torch.manual_seed(BAG)      # bag=k: a random 80% of the games and another initial seed; several such fits are averaged (two fits of one ensemble disagree on ~5% of the questions)
rng = np.random.default_rng(BAG); owners = np.unique(pl[fit_rows]); val_owner = set(rng.choice(owners, len(owners) // 10, replace=False).tolist()); is_val = np.array([p in val_owner for p in pl[fit_rows]])
tr = torch.from_numpy(fit_rows[~is_val]).to(dev); va = torch.from_numpy(fit_rows[is_val]).to(dev)
cnt_owner = dict(zip(*np.unique(pl, return_counts=True))); wgt = np.array([cnt_owner[p] for p in pl], dtype=np.float64) ** (-ALPHA); wgt_t = torch.from_numpy(wgt / wgt[fit_rows].mean()).float().to(dev)
share = np.array([np.bincount(rk[fit_rows][typ[fit_rows] == h], weights=wgt[fit_rows][typ[fit_rows] == h], minlength=10) for h in range(NT)]); share /= share.sum(1, keepdims=True); share_t = torch.tensor(np.maximum(share, 1e-4), dtype=torch.float32, device=dev)
rk_t = torch.from_numpy(rk).to(dev); typ_t = torch.from_numpy(typ).to(dev); own_t = torch.from_numpy(own_cls).to(dev); cr_t = torch.from_numpy(class_rank).to(dev)
print(f"[{name}] alpha {ALPHA} beta {BETA} tie {TIE} probe {PROBE} | classes {C}, fit games {len(tr)}, validation games {len(va)} (owners {len(val_owner)}), conservative {conservative} [{time.time()-t0:.0f}s]", flush=True)

class Read(torch.nn.Module):
    def __init__(s):
        super().__init__(); s.logT = torch.nn.Parameter(torch.full((len(tags),), float(np.log(0.8)))); s.u_raw = torch.nn.Parameter(torch.tensor(-2.0))
        s.G = torch.nn.Parameter(torch.zeros(NT, 10, 10)); s.delta = torch.nn.Parameter(torch.zeros(C, 12) if TIE else torch.zeros(3, C, 10)); s.beta = torch.nn.Parameter(torch.zeros(C))
        s.V = torch.nn.Parameter(torch.zeros(NT, 256 * len(tags), 10)); s.c = torch.nn.Parameter(torch.zeros(NT, 10)); s.ub = torch.nn.Parameter(torch.zeros(2))
    def u(s): return F.softplus(s.u_raw)
    def ratio(s):
        d = torch.stack([s.delta[:, torch.arange(10, device=dev) + SHIFT[h] + 1] for h in range(3)]) if TIE else s.delta
        return torch.softmax(s.G[:, cr_t, :] + d.repeat(NT // 3, 1, 1), -1) / share_t[:, None, :]                     # [NT, C, 10]
    def terms(s, Es, h, own=None):
        lgs = [E.float() @ w.T + b for E, w, b in zip(Es, Wc, bc)]; Ts = s.logT.exp()                  # several identifiers: logits averaged, one learned temperature each
        full = sum(l / t for l, t, k in zip(lgs, Ts, KNOWN) if k is None) / NFULL; lg = full
        if NFULL < len(Es):                  # partial experts: their log-probabilities over the classes they know, scaled to the mass the full models give to those classes
            lf = torch.log_softmax(full, 1); tot = lf * NFULL; cnt = torch.full((1, lf.shape[1]), float(NFULL), device=lf.device)
            for l, t, k in zip(lgs, Ts, KNOWN):
                if k is None: continue
                lp = torch.log_softmax(l / t, 1) + torch.logsumexp(lf[:, k], 1, keepdim=True); tot = tot.index_add(1, k, lp); cnt = cnt.index_add(1, k, torch.ones(1, len(k), device=lf.device))
            full = tot / cnt
        p = torch.softmax(full + (s.beta if BETA else 0.0), 1)
        if ENERGY:                           # the floor depends on how well ANY known account explains the game (log-sum-exp of the logits) and on the best probability
            en = torch.logsumexp(lg, 1); uu = F.softplus(s.u_raw + s.ub[0] * (en - 12.0) + s.ub[1] * (torch.log(p.max(1).values + 1e-6) + 1.0))
        if own is not None:
            m = own >= 0; p = p.clone(); p[m, own[m]] = 0.0                                                             # the opponent cannot be the owner himself
        if h is None: return p               # identity posterior only (teacher mode)
        R = s.ratio(); A = torch.zeros(len(h), 10, device=dev)
        for t in range(NT):
            m = h == t
            if m.any():
                A[m] = p[m] @ R[t]
                if ENERGY: A[m] = A[m] + uu[m, None]
                if PROBE: A[m] = A[m] + s.u() * torch.softmax(torch.cat([E[m].float() for E in Es], 1) @ s.V[t] + s.c[t] + torch.log(share_t[t]), 1) / share_t[t]
        return A
    def nll(s, r):
        rc = r.to(DBDEV); h = typ_t[r]; A = s.terms([d[rc].to(dev) for d in D], h, own_t[r]); lik = share_t[h] * ((0.0 if PROBE or ENERGY else s.u()) + A); w = wgt_t[r]
        return -((torch.log(lik[torch.arange(len(r)), rk_t[r]]) - torch.log(lik.sum(1))) * w).sum() / w.sum()

def evaluate(m, r, bs=int(OPT.get("bs", 8192))):
    tot = 0.0
    with torch.no_grad():
        for i0 in range(0, len(r), bs): tot += m.nll(r[i0:i0 + bs]).item() * wgt_t[r[i0:i0 + bs]].sum().item()
    return tot / wgt_t[r].sum().item()
prior_nll = float(-(torch.log(share_t[typ_t[va], rk_t[va]]) * wgt_t[va]).sum() / wgt_t[va].sum()); out = {}
for lam in LAMS:
    m = Read().to(dev); opt = torch.optim.Adam([{"params": [m.G, m.delta, m.beta], "lr": 0.03}, {"params": [m.logT, m.u_raw, m.V, m.c, m.ub], "lr": 0.01}]); bs = int(OPT.get("bs", 8192)); steps = EP * (len(tr) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[0.03, 0.01], total_steps=steps, pct_start=0.15); best = (9e9, None)
    for ep in range(EP):
        perm = tr[torch.randperm(len(tr), device=dev)]
        for i0 in range(0, len(perm) - bs + 1, bs):
            loss = m.nll(perm[i0:i0 + bs]) + (lam * (m.delta ** 2).sum() + lam * (m.beta ** 2).sum() + 10.0 * (m.V ** 2).sum()) / len(tr); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        v = evaluate(m, va)
        if v < best[0]: best = (v, {k: p.detach().clone() for k, p in m.state_dict().items()})
    m.load_state_dict(best[1]); out[lam] = (best[0], m); print(f"[{name}] lambda {lam}: validation NLL {best[0]:.4f} (label shares alone {prior_nll:.4f}) T {m.logT.exp().detach().cpu().numpy().round(3)} u {m.u().item():.3f} ub {m.ub.detach().cpu().numpy().round(3)} [{time.time()-t0:.0f}s]", flush=True)
es = [np.load(f"{W}/e_{t}.npz") for t in tags]
def game_terms(m, Es, h):
    res = []
    with torch.no_grad():
        for i0 in range(0, len(h), 4096): res.append(m.terms([torch.from_numpy(E[i0:i0 + 4096]).to(dev) for E in Es], torch.from_numpy(h[i0:i0 + 4096]).to(dev)).cpu().numpy())
    return np.vstack(res)
for lam, (v, m) in out.items():
    u = float(m.u().detach()); T = float(m.logT.exp().detach().mean()); G = torch.softmax(m.G, -1).detach().cpu().numpy()
    if conservative:
        qc = np.load(f"{W}/qcache_r2k2.npz"); Es = []
        for e in es:
            pos = {}; blocks = []; off = 0
            for s in CAL:
                blocks.append(e[f"{s}_opp"]); pos.update({(s, int(r)): off + i for i, r in enumerate(e[f"{s}_row_id"])}); off += len(blocks[-1])
            Es.append(np.vstack(blocks)[np.array([pos[(j, int(r))] for j, r in zip(qc["row_job"], qc["row_id"])])])
        h = np.where(qc["row_hd"] == 0, 0, np.where(qc["row_black"], 1, 2)); rid = np.zeros(1)
        if OW: lo = {(s_, int(r)): bool(v) for s_ in CAL for r, v in zip(aux[f"{s_}_row_id"], LO[s_])}; h = h + 3 * np.array([lo[(j, int(r))] for j, r in zip(qc["row_job"], qc["row_id"])], dtype=np.int64)
    else:
        Es = [e["official_opp"] for e in es]; h = np.where(aux["official_hd"] == 0, 0, np.where(aux["official_color"] == "B", 1, 2)); rid = es[0]["official_row_id"]
        if OW: assert np.array_equal(rid, aux["official_row_id"]); h = h + 3 * LO["official"].astype(np.int64)
    torch.save({"state": {k: p.detach().cpu() for k, p in m.state_dict().items()}, "class_player": class_player, "class_rank": class_rank, "share": share, "opt": dict(alpha=ALPHA, beta=BETA, tie=TIE, probe=PROBE), "tags": tags}, f"{W}/mlstate_{name}_l{lam:g}{SUF}.pt")
    A = game_terms(m, Es, h); np.savez(f"{W}/terms_ml_{name}_l{lam:g}{SUF}.npz", A=A.astype(np.float32), u=(0.0 if PROBE or ENERGY else u), T=T, val_nll=v, G=G, row_id=rid)
    for ts in [float(x) for x in OPT.get("tscale", "").split(",") if x]:      # tscale=0.7,1.3: the same fit with every identity temperature multiplied by ts (sharper / flatter identity posteriors), written as ..._ts<ts>.npz - is the per-game ML sharpness also the best one for whole questions?
        with torch.no_grad(): m.logT += float(np.log(ts))
        A2 = game_terms(m, Es, h); np.savez(f"{W}/terms_ml_{name}_l{lam:g}{SUF}_ts{ts:g}.npz", A=A2.astype(np.float32), u=(0.0 if PROBE or ENERGY else u), T=T * ts, val_nll=v, G=G, row_id=rid)
        with torch.no_grad(): m.logT -= float(np.log(ts))
if int(OPT.get("soft", 0)):                  # teacher mode: soft identity labels for the opponent side of the training games (for seq_id3.py --soft)
    # responsibilities r_k ~ P(k|x) * q_{k,h}(L_owner)/share_h(L_owner): the identity posterior sharpened by the owner's label. Games of the
    # excluded owners (CV targets) get NO soft label: a student must not learn anything that depends on their labels.
    lam, (v, m) = next(iter(out.items())); KT = 16; idx = np.zeros((len(pl), KT), np.int32); prob = np.zeros((len(pl), KT), np.float16); allr = torch.from_numpy(rows).to(dev)
    with torch.no_grad():
        Rt = m.ratio()
        for i0 in range(0, len(allr), 8192):
            r = allr[i0:i0 + 8192]; p = m.terms([d[r.to(DBDEV)].to(dev) for d in D], None, own_t[r]); num = torch.zeros_like(p); hh = typ_t[r]; ll = rk_t[r]
            for t in range(NT):
                mk = hh == t
                if mk.any(): num[mk] = p[mk] * Rt[t].T[ll[mk]]
            resp = num / num.sum(1, keepdim=True).clamp(min=1e-12); vv, aa = resp.topk(KT, 1); idx[r.cpu().numpy()] = aa.cpu().numpy(); prob[r.cpu().numpy()] = vv.cpu().numpy()
    top = prob[rows, 0].astype(np.float32); print(f"[{name}] teacher: best responsibility >= 0.5 for {np.mean(top >= 0.5):.3f} of the games, >= 0.8 {np.mean(top >= 0.8):.3f}, >= 0.95 {np.mean(top >= 0.95):.3f}; games without a soft label (excluded owners) {len(pl) - len(rows)}")
    hp = f"{W}/half.npy"
    if not os.path.exists(hp): np.save(hp, np.random.default_rng(2026).integers(0, 2, len(pl)).astype(np.int8))
    np.savez(f"{W}/soft_{name}_l{lam:g}{SUF}.npz", idx=idx, prob=prob, class_player=class_player)
if int(OPT.get("named", 0)):                 # who does the ensemble call the opponent of every training game? (pure identity posterior, no owner label involved)
    lam, (v, m) = next(iter(out.items())); ncls = np.zeros(len(pl), np.int32); nprob = np.zeros(len(pl), np.float16); allr = torch.arange(len(pl), device=dev)
    with torch.no_grad():
        for i0 in range(0, len(allr), 8192):
            r = allr[i0:i0 + 8192]; p = m.terms([d[r.to(DBDEV)].to(dev) for d in D], None, own_t[r]); vv, aa = p.max(1); ncls[i0:i0 + len(r)] = aa.cpu().numpy(); nprob[i0:i0 + len(r)] = vv.cpu().numpy()
    np.savez(f"{W}/named_{name}_l{lam:g}{SUF}.npz", cls=ncls, prob=nprob, class_player=class_player); print(f"[{name}] named: p >= 0.5 for {np.mean(nprob.astype(np.float32) >= 0.5):.3f} of the games, >= 0.9 {np.mean(nprob.astype(np.float32) >= 0.9):.3f}")
print(f"[{name}] done {time.time()-t0:.0f}s")
