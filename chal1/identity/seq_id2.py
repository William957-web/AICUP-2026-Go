#!/usr/bin/env python3
"""Player identification from the moves of ONE player in ONE game (transformer over per-move features).

Each token is one move of the player: location, local stone patterns before the move (3x3 and radius-2, colours
relative to the mover, symmetry-canonical), liberties / captures, distance and offset to the previous move and to his
own previous move, location of the previous move, move number. The model is trained to recognise the known training
players from their own games; it is then applied to the OPPONENT side of other games (who is the opponent?).

Outputs (same layout for every identity model in this folder):
  ev_<tag>.npz    both sides of every scanned game (calibration cohorts + official test): top-5 identities, their
                  probabilities at several temperatures, rank-summed posterior
  bank_<tag>.npz  the opponent side of every training game: top-5 identities (to build the opponent->rank tables)

  python3 seq_id.py --data DIR --out DIR --tag seqc --held calib --epochs 10

seq_id2.py (2026-11-16) = seq_id.py plus the two additions that chal2's "family B" found useful for the same network
(chal2/player_v2_famb_train.py, run fb5_hyb_mask): --board adds the tactical board codes of seqboard.py (a copy of
chal2/player_v2_seq_board.py: captures, liberties, atari, saving, connection, cut, group size, distance to the nearest
stones, ko; needs numba) and --mask-prob hides a share of the player's moves and makes the model predict where they
were played (auxiliary loss). Outputs have the same layout as seq_id.py.

  python3 seq_id2.py --data DIR --out DIR --tag seqd --held calib --epochs 10 --board --mask-prob 0.15 --drop 0.05
"""
import argparse, json, math, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="."); ap.add_argument("--out", default="out"); ap.add_argument("--tag", default="seq")
ap.add_argument("--held", default="calib", help="calib = hold out every calibration player (honest CV); none = all players")
ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--d", type=int, default=256); ap.add_argument("--layers", type=int, default=6)
ap.add_argument("--heads", type=int, default=8); ap.add_argument("--maxm", type=int, default=160); ap.add_argument("--bs", type=int, default=512)
ap.add_argument("--lr", type=float, default=5e-4); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--drop", type=float, default=0.15)
ap.add_argument("--smooth", type=float, default=0.1); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--no-bank", action="store_true")
ap.add_argument("--threads", type=int, default=0); ap.add_argument("--save-model", action="store_true"); ap.add_argument("--snap", default="", help="comma list of epochs after which outputs are also written")
ap.add_argument("--init", default="", help="model_<tag>.pt to start from (same --held, same data -> same classes)")
ap.add_argument("--pseudo", default="", help="npz from id_pseudo.py: opponent-side training games with a pseudo identity, used as extra training examples")
ap.add_argument("--warm", type=int, default=1000)
ap.add_argument("--splice", type=float, default=0.0, help="probability of splicing a training game with another game of the same player and colour (first c moves of one, the rest of the other)")
ap.add_argument("--splice-min", type=int, default=20)
ap.add_argument("--board", action="store_true", help="add the tactical board codes of seqboard.py")
ap.add_argument("--mask-prob", type=float, default=0.0, help="share of the player's moves hidden and predicted back (auxiliary objective)")
ap.add_argument("--mask-weight", type=float, default=0.5)
args = ap.parse_args()
if args.threads: torch.set_num_threads(args.threads)
torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed); t0 = time.time()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); amp = dev.type == "cuda"
if amp:
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import goseq
if args.board: import seqboard
os.makedirs(args.out, exist_ok=True)
EVAL = ["cohort20", "calib0", "calib1", "calib2", "calib3", "official"]; TEMPS = (1.0, 0.7, 0.5, 0.35)
aux = np.load(os.path.join(args.data, "aux.npz")); M = args.maxm

def side_tensors(moves, lens, colour_is_black):
    """per-move features of the requested colour (first) and of the other colour (second) for every game, on `dev`"""
    offs = np.concatenate([[0], np.cumsum(lens.astype(np.int64))]); fb, fw, nb, nw = goseq.features(moves, offs, M)
    out = []
    if args.board:      # per-ply codes of the whole game; a move's ply (feature idx) addresses them
        tb = time.time(); tok = (moves & 0x1ff).astype(np.int32) + 361 * (moves >> 15).astype(np.int32)
        code, _, code2, _, bad = seqboard.board_features(tok, offs); assert int(bad.sum()) == 0, f"illegal moves in the replay: {bad.sum(0)}"
        last = (offs[1:] - offs[:-1] - 1).clip(min=0); print(f"   board codes for {len(lens)} games in {time.time()-tb:.0f}s", flush=True)
    for own in (True, False):
        pick_b = colour_is_black if own else ~colour_is_black
        f = np.where(pick_b[:, None], fb, fw); n = np.where(pick_b, nb, nw)
        t = {"loc": torch.from_numpy(f["loc"].astype(np.int16)), "c8": torch.from_numpy(f["c8"].astype(np.int32)), "c12": torch.from_numpy((f["c12"] % 131071).astype(np.int32)),
             "misc": torch.from_numpy(f["misc"].astype(np.int16)), "ro": torch.from_numpy(f["relopp"].astype(np.int16)), "rw": torch.from_numpy(f["relown"].astype(np.int16)),
             "idx": torch.from_numpy(f["idx"].astype(np.int16)), "ploc": torch.from_numpy(f["ploc"].astype(np.int16)), "n": torch.from_numpy(n.astype(np.int16)), "black": torch.from_numpy(pick_b)}
        if args.board:
            where = offs[:-1, None] + np.minimum(f["idx"].astype(np.int64), last[:, None])
            t["bcode"] = torch.from_numpy(code[where].astype(np.int16)); t["bcode2"] = torch.from_numpy(code2[where].astype(np.int16))
        out.append({k: v.to(dev) for k, v in t.items()}); del f
    return out

z = np.load(os.path.join(args.data, "moves_train.npz")); lens = z["lens"]; moves = z["moves"]
pl, rk, col, hd = aux["player"], aux["rank"].astype(np.int64), aux["color"], aux["hd"]
if args.limit:
    keep = np.sort(rng.choice(len(lens), args.limit, replace=False)); offs = np.concatenate([[0], np.cumsum(lens.astype(np.int64))])
    moves = np.concatenate([moves[offs[i]:offs[i + 1]] for i in keep]); lens = lens[keep]; pl, rk, col, hd = pl[keep], rk[keep], col[keep], hd[keep]
own, opp = side_tensors(moves, lens, col == "B"); hd_t = torch.from_numpy(hd.astype(np.int64)).to(dev); del moves
print(f"features ready: {len(lens)} games, {time.time()-t0:.0f}s, device {dev}", flush=True)
held = np.unique(np.concatenate([aux[f"{n}_player"] for n in EVAL if n != "official"])) if args.held == "calib" else np.array([], dtype=str)
rows = np.flatnonzero(~np.isin(pl, held)); uniq, cls, counts = np.unique(pl[rows], return_inverse=True, return_counts=True)
ok = counts[cls] >= 4; rows, cls = rows[ok], cls[ok]; kept, cls = np.unique(cls, return_inverse=True)
class_player = uniq[kept]; class_rank = np.zeros(len(kept), dtype=np.int64); class_rank[cls] = rk[rows]; C = len(kept)
perm = rng.permutation(len(rows)); rows, cls = rows[perm], cls[perm]; nval = min(20000, len(rows) // 10)
v_rows, v_cls = torch.from_numpy(rows[:nval]).to(dev), torch.from_numpy(cls[:nval]).to(dev); rows_t, cls_t = torch.from_numpy(rows[nval:]).to(dev), torch.from_numpy(cls[nval:]).to(dev)
class_size = np.bincount(cls[nval:], minlength=C)          # own games per class (pseudo-labelled games not counted)
n_own = len(rows_t); is_opp = torch.zeros(n_own, dtype=torch.bool, device=dev)
if args.pseudo:
    zp = np.load(args.pseudo); cidx = {p: i for i, p in enumerate(class_player)}; okp = np.array([p in cidx for p in zp["player"]])
    assert not args.limit, "pseudo-labels index the full training set"
    p_rows = torch.from_numpy(zp["row"][okp]).to(dev); p_cls = torch.from_numpy(np.array([cidx[p] for p in zp["player"][okp]], dtype=np.int64)).to(dev)
    rows_t = torch.cat([rows_t, p_rows]); cls_t = torch.cat([cls_t, p_cls]); is_opp = torch.cat([is_opp, torch.ones(len(p_rows), dtype=torch.bool, device=dev)])
    print(f"[{args.tag}] + {len(p_rows)} pseudo-labelled opponent-side games", flush=True)
print(f"[{args.tag}] classes {C} train games {len(rows_t)} val {nval} held-out players {len(held)} | d {args.d} layers {args.layers} maxm {M} bs {args.bs} epochs {args.epochs} lr {args.lr} drop {args.drop} splice {args.splice} seed {args.seed} board {args.board} mask {args.mask_prob}", flush=True)

class Net(nn.Module):
    def __init__(s, d, layers, heads, C):
        super().__init__()
        E = lambda n: nn.Embedding(n, d)
        s.loc, s.c8, s.c12, s.nl, s.cap, s.dl, s.line, s.ro, s.rw, s.idx, s.pos, s.glob, s.ploc = E(362), E(65536), E(131072), E(8), E(4), E(8), E(8), E(291), E(291), E(400), E(M), E(4), E(363)
        if args.board:
            s.b_cap, s.b_lib, s.b_own, s.b_opp, s.b_atari, s.b_save = E(4), E(4), E(3), E(3), E(2), E(2)
            s.c_ko, s.c_dopp, s.c_down, s.c_minopp, s.c_cut, s.c_conn, s.c_gsize = E(2), E(5), E(5), E(4), E(3), E(3), E(4)
        for m in s.modules():
            if isinstance(m, nn.Embedding): nn.init.normal_(m.weight, std=0.02)
        s.mask_token = nn.Parameter(torch.zeros(d)) if args.mask_prob > 0 else None
        s.move_head = nn.Linear(d, 361) if args.mask_prob > 0 else None
        s.inorm = nn.LayerNorm(d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True, activation="gelu")
        s.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False); s.norm = nn.LayerNorm(d); s.out = nn.Linear(d, C)
    def embed(s, b, train=False, drop=0.0, hide=None):
        n = b["n"].long(); L_ = int(n.max().clamp(min=1)); B = len(n); ar = torch.arange(L_, device=n.device)[None, :]
        pad = ar >= n[:, None]
        if train and drop > 0: pad = pad | ((torch.rand(B, L_, device=n.device) < drop) & (ar >= 2))
        misc = b["misc"][:, :L_].long(); rw = b["rw"][:, :L_].long()
        if hide is not None:                 # the offset from a hidden move to the player's next move would reveal it
            nxt = hide.roll(1, 1); nxt[:, 0] = False; rw = torch.where(nxt, torch.zeros_like(rw), rw)
        x = (s.loc(b["loc"][:, :L_].long()) + s.c8(b["c8"][:, :L_].long()) + s.c12(b["c12"][:, :L_].long()) + s.nl(misc & 7) + s.cap((misc >> 3) & 3) + s.dl((misc >> 5) & 7)
             + s.line((misc >> 8) & 7) + s.ro(b["ro"][:, :L_].long()) + s.rw(rw) + s.idx(b["idx"][:, :L_].long()) + s.ploc(b["ploc"][:, :L_].long()) + s.pos(ar.expand(B, L_)))
        if args.board:
            c1 = b["bcode"][:, :L_].long() & 0xFFFF; c2 = b["bcode2"][:, :L_].long() & 0xFFFF
            x = x + (s.b_save(c1 % 2) + s.b_atari((c1 // 2) % 2) + s.b_opp((c1 // 4) % 3) + s.b_own((c1 // 12) % 3) + s.b_lib((c1 // 36) % 4) + s.b_cap((c1 // 144) % 4)
                     + s.c_ko(c2 % 2) + s.c_dopp((c2 // 2) % 5) + s.c_down((c2 // 10) % 5) + s.c_minopp((c2 // 50) % 4) + s.c_cut((c2 // 200) % 3) + s.c_conn((c2 // 600) % 3) + s.c_gsize((c2 // 1800) % 4))
        if hide is not None:                 # a hidden move keeps only its move number, the previous move's location and its position
            x = torch.where(hide[..., None], s.mask_token.to(x.dtype) + s.idx(b["idx"][:, :L_].long()) + s.ploc(b["ploc"][:, :L_].long()) + s.pos(ar.expand(B, L_)), x)
        g = s.glob(b["black"].long() * 2 + b["hd"].clamp(max=1))[:, None, :]
        x = s.inorm(torch.cat([g, x], 1)); pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=n.device), pad], 1)
        st = s.enc(x, src_key_padding_mask=pad)
        return (s.norm(st[:, 0]), st[:, 1:]) if hide is not None else s.norm(st[:, 0])
    def forward(s, b, train=False, drop=0.0): return s.out(s.embed(b, train, drop))

def take(side, hd_all, idx):
    b = {k: v[idx] for k, v in side.items()}; b["hd"] = hd_all[idx]; return b
def take_mixed(ix):
    """training batch: own side of ordinary rows, opponent side of pseudo-labelled rows"""
    r = rows_t[ix]; o = is_opp[ix]
    if not bool(o.any()): return take(own, hd_t, r)
    a, b = take(own, hd_t, r[~o]), take(opp, hd_t, r[o])
    return {k: torch.cat([a[k], b[k]]) for k in a}, torch.cat([cls_t[ix][~o], cls_t[ix][o]])
if args.splice > 0:
    assert not args.pseudo
    gkey = cls_t * 2 + own["black"][rows_t].long(); order_g = torch.argsort(gkey, stable=True); sorted_rows = rows_t[order_g]
    g_count = torch.bincount(gkey, minlength=2 * C); g_start = torch.cumsum(g_count, 0) - g_count; FIELDS = ("loc", "c8", "c12", "misc", "ro", "rw", "idx", "ploc") + (("bcode", "bcode2") if args.board else ())
def splice(batch, ix):
    """same player, same colour: keep the first c moves of this game and continue with another of his games from move c on.
    The model can no longer recognise a training game as a whole; it has to rely on how the player moves."""
    B = len(ix); g = gkey[ix]; partner = sorted_rows[g_start[g] + (torch.rand(B, device=dev) * g_count[g]).long().clamp(max=int(g_count.max()) - 1).minimum(g_count[g] - 1)]
    b2 = take(own, hd_t, partner); n1, n2 = batch["n"].long(), b2["n"].long(); short = torch.minimum(n1, n2)
    ok = (torch.rand(B, device=dev) < args.splice) & (short > 2 * args.splice_min)
    c = args.splice_min + (torch.rand(B, device=dev) * (short - 2 * args.splice_min).clamp(min=1)).long()
    use2 = ok[:, None] & (torch.arange(M, device=dev)[None, :] >= c[:, None]); out = dict(batch)
    for k in FIELDS: out[k] = torch.where(use2, b2[k], batch[k])
    out["n"] = torch.where(ok, b2["n"], batch["n"]); return out
net = Net(args.d, args.layers, args.heads, C).to(dev)
if args.init: net.load_state_dict(torch.load(args.init, map_location=dev)); print(f"[{args.tag}] initialised from {args.init}", flush=True)
print(f"parameters {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M", flush=True)
steps_per_epoch = len(rows_t) // args.bs; total = steps_per_epoch * args.epochs; warm = min(args.warm, max(total // 10, 1))
opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
scaler = torch.amp.GradScaler(enabled=amp)
def run(side, hd_all, idx_all, bs=2048):
    net.eval(); outs = []
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
        for i0 in range(0, len(idx_all), bs): outs.append(net(take(side, hd_all, idx_all[i0:i0 + bs])).float())
    net.train(); return torch.cat(outs)
def validate():
    lg = run(own, hd_t, v_rows); p = torch.softmax(lg, 1); mx, top = p.max(1); hit = (top == v_cls).cpu().numpy(); mx = mx.cpu().numpy()
    nll = F.cross_entropy(lg, v_cls).item(); top5 = (lg.topk(5, 1).indices == v_cls[:, None]).any(1).float().mean().item()
    sz = class_size[v_cls.cpu().numpy()]; by = " ".join(f"{a}-{b}:{hit[(sz >= a) & (sz < b)].mean():.2f}/{(mx[(sz >= a) & (sz < b)] >= .9).mean():.2f}" for a, b in ((0, 50), (50, 200), (200, 400), (400, 99999)) if ((sz >= a) & (sz < b)).any())
    return {"top1": float(hit.mean()), "top5": top5, "nll": nll, "conf90": float((mx >= .9).mean()), "prec90": float(hit[mx >= .9].mean()) if (mx >= .9).any() else 0.0,
            "conf50": float((mx >= .5).mean()), "prec50": float(hit[mx >= .5].mean()) if (mx >= .5).any() else 0.0, "by_size": by}
R1 = torch.zeros(C, 10, device=dev); R1[torch.arange(C, device=dev), torch.from_numpy(class_rank).to(dev)] = 1.0
def summarise(lg, want_post):
    t = lg.topk(5, 1); probs = [torch.softmax(lg / T, 1) for T in TEMPS]
    post = torch.stack([p @ R1 for p in probs], 1).cpu().numpy().astype(np.float32) if want_post else None
    p5T = torch.stack([p.gather(1, t.indices) for p in probs], 1).cpu().numpy().astype(np.float32)
    return post, torch.logsumexp(lg, 1).cpu().numpy(), t.indices.cpu().numpy().astype(np.int32), t.values.cpu().numpy(), p5T
ze = np.load(os.path.join(args.data, "moves_eval.npz")); ev_sides = {}
def write_outputs(tag):
    res = {"class_player": class_player, "class_rank": class_rank, "class_size": class_size, "temps": np.array(TEMPS)}
    for n in EVAL:
        if n not in ev_sides:
            e_hd = torch.from_numpy(aux[f"{n}_hd"].astype(np.int64)).to(dev); ev_sides[n] = (side_tensors(ze[f"{n}_moves"], ze[f"{n}_lens"], aux[f"{n}_color"] == "B"), e_hd)
        (e_own, e_opp), e_hd = ev_sides[n]; res[f"{n}_row_id"] = aux[f"{n}_row_id"]; allidx = torch.arange(len(e_hd), device=dev)
        for side, T in (("own", e_own), ("opp", e_opp)):
            post, lse, top, toplg, p5T = summarise(run(T, e_hd, allidx), True)
            res.update({f"{n}_{side}_post": post, f"{n}_{side}_lse": lse, f"{n}_{side}_top": top, f"{n}_{side}_toplg": toplg, f"{n}_{side}_p5T": p5T})
    np.savez(os.path.join(args.out, f"ev_{tag}.npz"), **res)
    if not args.no_bank:
        lses, tops, toplgs, p5s = [], [], [], []; allidx = torch.arange(len(hd_t), device=dev)
        for i0 in range(0, len(allidx), 65536):
            _, lse, top, toplg, p5T = summarise(run(opp, hd_t, allidx[i0:i0 + 65536]), False); lses.append(lse); tops.append(top); toplgs.append(toplg); p5s.append(p5T[:, 0])
        np.savez(os.path.join(args.out, f"bank_{tag}.npz"), lse=np.concatenate(lses), top=np.vstack(tops)[:, 0], toplg=np.vstack(toplgs)[:, 0], top5=np.vstack(tops), top5lg=np.vstack(toplgs), p5=np.vstack(p5s),
                 owner=pl, owner_rank=rk.astype(np.int8), owner_color=col, hd=hd)
    print(f"[{args.tag}] outputs {tag} written {time.time()-t0:.0f}s", flush=True)
snaps = {int(e) for e in args.snap.split(",") if e}
log = []; step = 0; net.train()
for epoch in range(1, args.epochs + 1):
    order = torch.randperm(len(rows_t), device=dev); tot = 0.0; te = time.time()
    for b in range(steps_per_epoch):
        ix = order[b * args.bs:(b + 1) * args.bs]
        mb = take_mixed(ix); batch, target = mb if isinstance(mb, tuple) else (mb, cls_t[ix])
        if args.splice > 0: batch = splice(batch, ix)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            if args.mask_prob > 0:
                cnt = batch["n"].long(); span = int(cnt.max().clamp(min=1)); wh = torch.arange(span, device=dev)[None, :]
                hide = (torch.rand(len(ix), span, device=dev) < args.mask_prob) & (wh < cnt[:, None]) & (wh >= 2)
                summ, states = net.embed(batch, True, args.drop, hide=hide)
                loss = F.cross_entropy(net.out(summ).float(), target, label_smoothing=args.smooth)
                if bool(hide.any()): loss = loss + args.mask_weight * F.cross_entropy(net.move_head(states[hide]).float(), batch["loc"][:, :span].long()[hide])
            else:
                loss = F.cross_entropy(net(batch, True, args.drop).float(), target, label_smoothing=args.smooth)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step(); tot += loss.item(); step += 1
        if b % 200 == 0: print(f"   epoch {epoch} step {b}/{steps_per_epoch} loss {tot / (b + 1):.3f} {time.time()-t0:.0f}s", flush=True)
        if not math.isfinite(tot): raise SystemExit("loss is not finite")
    v = validate(); v.update(epoch=epoch, train_loss=tot / steps_per_epoch, seconds=time.time() - t0); log.append(v)
    print(f"[{args.tag}] epoch {epoch} loss {v['train_loss']:.3f} {v['seconds']:.0f}s ({time.time()-te:.0f}s/epoch) | val top1 {v['top1']:.3f} top5 {v['top5']:.3f} nll {v['nll']:.2f} | p>=0.9: {v['conf90']:.3f} (precision {v['prec90']:.2f}) p>=0.5: {v['conf50']:.3f} ({v['prec50']:.2f}) | by class size top1/conf {v['by_size']}", flush=True)
    json.dump(log, open(os.path.join(args.out, f"log_{args.tag}.json"), "w"))
    if epoch in snaps and epoch != args.epochs: write_outputs(f"{args.tag}e{epoch}")
if args.save_model: torch.save(net.state_dict(), os.path.join(args.out, f"model_{args.tag}.pt"))
write_outputs(args.tag)
print(f"[{args.tag}] done {time.time()-t0:.0f}s", flush=True)
