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
ap.add_argument("--context", action="store_true", help="also show the OTHER player's moves of the same game (a second group of tokens with a role flag)")
ap.add_argument("--sym", action="store_true", help="training: every game is shown under a random one of the 8 board symmetries")
ap.add_argument("--tta", action="store_true", help="outputs: average the vector before the class layer over the 8 board symmetries")
ap.add_argument("--soft", default="", help="npz from teacher_soft.py: soft identity labels for the opponent side of the training games (a second batch per step)")
ap.add_argument("--soft-half", type=int, default=-1, help="use only the games of this half (half.npy next to the soft file); -1 = all")
ap.add_argument("--soft-weight", type=float, default=1.0)
ap.add_argument("--prefix", type=float, default=0.0, help="training: with this probability only a random opening part of the game is shown (at least 30 of the player's moves)")
ap.add_argument("--dropout", type=float, default=0.1); ap.add_argument("--wd", type=float, default=0.01)
ap.add_argument("--resume", action="store_true", help="continue from <out>/ckpt_<tag>.pt if it exists (written after every epoch, removed at the end)")
ap.add_argument("--held-file", default="", help="npy with the player ids to hold out (overrides --held); used for the fold models of the official-like CV")
ap.add_argument("--lean", action="store_true", help="keep only the owners' side on the GPU while training (about 3.7 GB less); the opponents' side is built for the outputs at the end")
ap.add_argument("--gpu-frac", type=float, default=0.0, help="cap this process at this share of the GPU memory (a shared card): it fails itself instead of starving a neighbour")
ap.add_argument("--bucket", action="store_true", help="training batches hold games of similar length (sorted inside blocks of 64 batches, batch order shuffled): less padding, faster epochs")
ap.add_argument("--own-only", action="store_true", help="write train_own_<tag>.npy (owners' side vectors of all training games) from the --init model and stop")
ap.add_argument("--emb-out", default="", help="directory for the embeddings mlread.py needs: e_<tag>.npz (both sides of the scanned sets) and train_opp_<tag>.npy")
args = ap.parse_args()
if args.threads: torch.set_num_threads(args.threads)
assert not (args.context and (args.pseudo or args.splice > 0)), "--context cannot be combined with --pseudo / --splice"
assert not (args.lean and (args.context or args.soft or args.pseudo or args.snap)), "--lean needs a model that trains on the owners' side only"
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

def side_tensors(moves, lens, colour_is_black, sides=(True, False)):
    """per-move features of the requested colour (first) and of the other colour (second) for every game, on `dev`.
    Built in chunks of 100,000 games that go to the device at once: the host needs ~3 GB instead of ~15 GB."""
    offs = np.concatenate([[0], np.cumsum(lens.astype(np.int64))]); G = len(lens); CH = int(os.environ.get("SEQ_CH", 100000)); out = [None, None]
    if args.board:      # per-ply codes of the whole game; a move's ply (feature idx) addresses them
        tb = time.time(); tok = (moves & 0x1ff).astype(np.int32) + 361 * (moves >> 15).astype(np.int32)
        code, _, code2, _, bad = seqboard.board_features(tok, offs); assert int(bad.sum()) == 0, f"illegal moves in the replay: {bad.sum(0)}"; del tok
        last = (offs[1:] - offs[:-1] - 1).clip(min=0); print(f"   board codes for {len(lens)} games in {time.time()-tb:.0f}s", flush=True)
    for c0 in range(0, G, CH):
        c1 = min(c0 + CH, G); fb, fw, nb, nw = goseq.features(moves[offs[c0]:offs[c1]], offs[c0:c1 + 1] - offs[c0], M)
        for own in sides:
            si = 0 if own else 1; pick_b = colour_is_black[c0:c1] if own else ~colour_is_black[c0:c1]
            f = np.where(pick_b[:, None], fb, fw); n = np.where(pick_b, nb, nw)
            t = {"loc": torch.from_numpy(f["loc"].astype(np.int16)), "c8": torch.from_numpy(f["c8"].astype(np.int32)), "c12": torch.from_numpy((f["c12"] % 131071).astype(np.int32)),
                 "misc": torch.from_numpy(f["misc"].astype(np.int16)), "ro": torch.from_numpy(f["relopp"].astype(np.int16)), "rw": torch.from_numpy(f["relown"].astype(np.int16)),
                 "idx": torch.from_numpy(f["idx"].astype(np.int16)), "ploc": torch.from_numpy(f["ploc"].astype(np.int16)), "n": torch.from_numpy(n.astype(np.int16)), "black": torch.from_numpy(pick_b)}
            if args.board:
                where = offs[c0:c1, None] + np.minimum(f["idx"].astype(np.int64), last[c0:c1, None])
                t["bcode"] = torch.from_numpy(code[where].astype(np.int16)); t["bcode2"] = torch.from_numpy(code2[where].astype(np.int16)); del where
            if out[si] is None: out[si] = {k: torch.empty((G,) + tuple(v.shape[1:]), dtype=v.dtype, device=dev) for k, v in t.items()}
            for k, v in t.items(): out[si][k][c0:c1] = v.to(dev)
            del f, t
        del fb, fw
    return out

z = np.load(os.path.join(args.data, "moves_train.npz")); lens = z["lens"]; moves = z["moves"]
pl, rk, col, hd = aux["player"], aux["rank"].astype(np.int64), aux["color"], aux["hd"]
if args.limit:
    keep = np.sort(rng.choice(len(lens), args.limit, replace=False)); offs = np.concatenate([[0], np.cumsum(lens.astype(np.int64))])
    moves = np.concatenate([moves[offs[i]:offs[i + 1]] for i in keep]); lens = lens[keep]; pl, rk, col, hd = pl[keep], rk[keep], col[keep], hd[keep]
if args.gpu_frac > 0 and dev.type == "cuda": torch.cuda.set_per_process_memory_fraction(args.gpu_frac, 0)
own, opp = side_tensors(moves, lens, col == "B", sides=(True,) if args.lean else (True, False)); hd_t = torch.from_numpy(hd.astype(np.int64)).to(dev)
if not args.lean: del moves
print(f"features ready: {len(lens)} games, {time.time()-t0:.0f}s, device {dev}", flush=True)
held = np.unique(np.concatenate([aux[f"{n}_player"] for n in EVAL if n != "official"])) if args.held == "calib" else np.array([], dtype=str)
if args.held_file: held = np.load(args.held_file)
rows = np.flatnonzero(~np.isin(pl, held)); uniq, cls, counts = np.unique(pl[rows], return_inverse=True, return_counts=True)
ok = counts[cls] >= 4; rows, cls = rows[ok], cls[ok]; kept, cls = np.unique(cls, return_inverse=True)
class_player = uniq[kept]; class_rank = np.zeros(len(kept), dtype=np.int64); class_rank[cls] = rk[rows]; C = len(kept)
if args.emb_out: os.makedirs(args.emb_out, exist_ok=True); np.save(os.path.join(args.emb_out, f"classes_{args.tag}.npy"), class_player)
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

def _sym_tables():
    """index maps for the 8 board symmetries: location, previous-move location (+1, 0 = none), clipped offsets (0 = none)"""
    def tr(s, x, y, n):                      # same 8 maps as goseq.c; n = 18 for board points (reflection about the centre), 0 for offsets
        if s == 0: return x, y
        if s == 1: return n - x, y
        if s == 2: return x, n - y
        if s == 3: return n - x, n - y
        if s == 4: return y, x
        if s == 5: return n - y, x
        if s == 6: return y, n - x
        return n - y, n - x
    LOC = np.zeros((8, 362), np.int64); PL = np.zeros((8, 363), np.int64); REL = np.zeros((8, 291), np.int64)
    for s in range(8):
        LOC[s, 361] = 361
        for x in range(19):
            for y in range(19):
                a, b = tr(s, x, y, 18); LOC[s, x * 19 + y] = a * 19 + b; PL[s, x * 19 + y + 1] = a * 19 + b + 1
        PL[s, 362] = 362
        for cx in range(-8, 9):
            for cy in range(-8, 9):
                a, b = tr(s, cx, cy, 0); REL[s, (cx + 8) * 17 + cy + 8 + 1] = (a + 8) * 17 + b + 8 + 1
        REL[s, 290] = 290
    return torch.from_numpy(LOC).to(dev), torch.from_numpy(PL).to(dev), torch.from_numpy(REL).to(dev)
LOC8, PL8, REL8 = _sym_tables()
def symm(b, s):
    """the same games seen under board symmetry s[i] (LongTensor [B]); pattern, liberty and board codes do not depend on orientation"""
    out = dict(b); s2 = s[:, None]
    out["loc"] = LOC8[s2, b["loc"].long()]; out["ploc"] = PL8[s2, b["ploc"].long()]; out["ro"] = REL8[s2, b["ro"].long()]; out["rw"] = REL8[s2, b["rw"].long()]
    return out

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
        s.role = nn.Parameter(torch.zeros(2, d)) if args.context else None
        s.mask_token = nn.Parameter(torch.zeros(d)) if args.mask_prob > 0 else None
        s.move_head = nn.Linear(d, 361) if args.mask_prob > 0 else None
        s.inorm = nn.LayerNorm(d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=args.dropout, batch_first=True, norm_first=True, activation="gelu")
        s.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False); s.norm = nn.LayerNorm(d); s.out = nn.Linear(d, C)
    def tok(s, b, L_, rw=None, blind=None):
        """blind: tokens that directly answer a hidden move; where that move was (previous-move location, offset to it) is removed"""
        B = len(b["n"]); ar = torch.arange(L_, device=b["n"].device)[None, :]; misc = b["misc"][:, :L_].long(); rw = b["rw"][:, :L_].long() if rw is None else rw
        ro = b["ro"][:, :L_].long(); pl = b["ploc"][:, :L_].long(); dl = (misc >> 5) & 7
        if blind is not None: ro = torch.where(blind, torch.zeros_like(ro), ro); pl = torch.where(blind, torch.zeros_like(pl), pl); dl = torch.where(blind, torch.full_like(dl, 7), dl)
        x = (s.loc(b["loc"][:, :L_].long()) + s.c8(b["c8"][:, :L_].long()) + s.c12(b["c12"][:, :L_].long()) + s.nl(misc & 7) + s.cap((misc >> 3) & 3) + s.dl(dl)
             + s.line((misc >> 8) & 7) + s.ro(ro) + s.rw(rw) + s.idx(b["idx"][:, :L_].long()) + s.ploc(pl) + s.pos(ar.expand(B, L_)))
        if args.board:
            c1 = b["bcode"][:, :L_].long() & 0xFFFF; c2 = b["bcode2"][:, :L_].long() & 0xFFFF
            x = x + (s.b_save(c1 % 2) + s.b_atari((c1 // 2) % 2) + s.b_opp((c1 // 4) % 3) + s.b_own((c1 // 12) % 3) + s.b_lib((c1 // 36) % 4) + s.b_cap((c1 // 144) % 4)
                     + s.c_ko(c2 % 2) + s.c_dopp((c2 // 2) % 5) + s.c_down((c2 // 10) % 5) + s.c_minopp((c2 // 50) % 4) + s.c_cut((c2 // 200) % 3) + s.c_conn((c2 // 600) % 3) + s.c_gsize((c2 // 1800) % 4))
        return x
    def embed(s, b, train=False, drop=0.0, hide=None, ctx=None):
        n = b["n"].long(); L_ = int(n.max().clamp(min=1)); B = len(n); ar = torch.arange(L_, device=n.device)[None, :]
        pad = ar >= n[:, None]
        if train and drop > 0: pad = pad | ((torch.rand(B, L_, device=n.device) < drop) & (ar >= 2))
        rw = b["rw"][:, :L_].long()
        if hide is not None:                 # the offset from a hidden move to the player's next move would reveal it
            nxt = hide.roll(1, 1); nxt[:, 0] = False; rw = torch.where(nxt, torch.zeros_like(rw), rw)
        x = s.tok(b, L_, rw)
        if hide is not None:                 # a hidden move keeps only its move number, the previous move's location and its position
            x = torch.where(hide[..., None], s.mask_token.to(x.dtype) + s.idx(b["idx"][:, :L_].long()) + s.ploc(b["ploc"][:, :L_].long()) + s.pos(ar.expand(B, L_)), x)
        g = s.glob(b["black"].long() * 2 + b["hd"].clamp(max=1))[:, None, :]; xs = [g, x]; pads = [torch.zeros(B, 1, dtype=torch.bool, device=n.device), pad]
        if ctx is not None:                  # the other player's moves: same token features, role flag 1
            n2 = ctx["n"].long(); L2 = int(n2.max().clamp(min=1)); ar2 = torch.arange(L2, device=n.device)[None, :]; pad2 = ar2 >= n2[:, None]
            if train and drop > 0: pad2 = pad2 | ((torch.rand(B, L2, device=n.device) < drop) & (ar2 >= 2))
            blind = None
            if hide is not None:             # the other player's answer to a hidden move would give its location away
                ply = torch.zeros(B, 402, dtype=torch.bool, device=n.device); ply.scatter_(1, (b["idx"][:, :L_].long() + 1).clamp(max=401), hide); blind = ply.gather(1, ctx["idx"][:, :L2].long().clamp(max=401))
            xs[1] = x + s.role[0].to(x.dtype); xs.append(s.tok(ctx, L2, blind=blind) + s.role[1].to(x.dtype)); pads.append(pad2)
        st = s.enc(s.inorm(torch.cat(xs, 1)), src_key_padding_mask=torch.cat(pads, 1))
        return (s.norm(st[:, 0]), st[:, 1:1 + L_]) if hide is not None else s.norm(st[:, 0])
    def forward(s, b, train=False, drop=0.0, ctx=None): return s.out(s.embed(b, train, drop, ctx=ctx))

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
if args.soft:
    zs = np.load(args.soft); assert np.array_equal(zs["class_player"], class_player), "the teacher must have the same classes"
    s_rows = np.arange(len(hd_t)) if args.soft_half < 0 else np.flatnonzero(np.load(os.path.join(os.path.dirname(args.soft), "half.npy")) == args.soft_half)
    s_rows = s_rows[zs["prob"][s_rows, 0] > 0]           # games without a soft label (owned by CV targets: the teacher may not use their labels) are left out
    s_rows_t = torch.from_numpy(s_rows).to(dev)
    if args.bucket: s_rows_t = s_rows_t[opp["n"][s_rows_t].long().argsort()]          # sorted by length: a random contiguous block is a batch of similar games
    s_idx = torch.from_numpy(zs["idx"].astype(np.int64)).to(dev); s_prob = torch.from_numpy(zs["prob"].astype(np.float32)).to(dev)
    print(f"[{args.tag}] + soft labels on the opponent side of {len(s_rows)} games (weight {args.soft_weight})", flush=True)
net = Net(args.d, args.layers, args.heads, C).to(dev)
if args.init: net.load_state_dict(torch.load(args.init, map_location=dev)); print(f"[{args.tag}] initialised from {args.init}", flush=True)
print(f"parameters {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M", flush=True)
steps_per_epoch = len(rows_t) // args.bs; total = steps_per_epoch * args.epochs; warm = min(args.warm, max(total // 10, 1))
opt = torch.optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=args.wd)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
scaler = torch.amp.GradScaler(enabled=amp)
def run(side, hd_all, idx_all, other=None, bs=2048, emb=False):
    """logits (or, emb=True, the vectors before the class layer) of the listed games; `other` = the other player's tokens (context models)"""
    net.eval(); outs = []; bs = bs // 2 if args.context else bs
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
        for i0 in range(0, len(idx_all), bs):
            ix = idx_all[i0:i0 + bs]; b = take(side, hd_all, ix); c = take(other, hd_all, ix) if args.context else None
            if args.tta:
                e = 0.0
                for k in range(8):
                    sk = torch.full((len(ix),), k, dtype=torch.long, device=dev); e = e + net.embed(symm(b, sk), ctx=symm(c, sk) if c is not None else None).float() / 8
            else: e = net.embed(b, ctx=c).float()
            outs.append(e if emb else net.out(e).float())
    net.train(); return torch.cat(outs)
def validate():
    lg = run(own, hd_t, v_rows, opp); p = torch.softmax(lg, 1); mx, top = p.max(1); hit = (top == v_cls).cpu().numpy(); mx = mx.cpu().numpy()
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
        for side, T, O in (("own", e_own, e_opp), ("opp", e_opp, e_own)):
            post, lse, top, toplg, p5T = summarise(run(T, e_hd, allidx, O), True)
            res.update({f"{n}_{side}_post": post, f"{n}_{side}_lse": lse, f"{n}_{side}_top": top, f"{n}_{side}_toplg": toplg, f"{n}_{side}_p5T": p5T})
    np.savez(os.path.join(args.out, f"ev_{tag}.npz"), **res)
    if not args.no_bank:
        lses, tops, toplgs, p5s = [], [], [], []; allidx = torch.arange(len(hd_t), device=dev)
        for i0 in range(0, len(allidx), 65536):
            _, lse, top, toplg, p5T = summarise(run(opp, hd_t, allidx[i0:i0 + 65536], own), False); lses.append(lse); tops.append(top); toplgs.append(toplg); p5s.append(p5T[:, 0])
        np.savez(os.path.join(args.out, f"bank_{tag}.npz"), lse=np.concatenate(lses), top=np.vstack(tops)[:, 0], toplg=np.vstack(toplgs)[:, 0], top5=np.vstack(tops), top5lg=np.vstack(toplgs), p5=np.vstack(p5s),
                 owner=pl, owner_rank=rk.astype(np.int8), owner_color=col, hd=hd)
    if args.emb_out and tag == args.tag:
        os.makedirs(args.emb_out, exist_ok=True); q = {}
        for n in EVAL:
            (e_own, e_opp), e_hd = ev_sides[n]; allidx = torch.arange(len(e_hd), device=dev); q[f"{n}_row_id"] = aux[f"{n}_row_id"]
            q[f"{n}_own"] = run(e_own, e_hd, allidx, e_opp, emb=True).cpu().numpy().astype(np.float16); q[f"{n}_opp"] = run(e_opp, e_hd, allidx, e_own, emb=True).cpu().numpy().astype(np.float16)
        np.savez(os.path.join(args.emb_out, f"e_{tag}.npz"), **q); allidx = torch.arange(len(hd_t), device=dev)
        E = np.lib.format.open_memmap(os.path.join(args.emb_out, f"train_opp_{tag}.npy"), mode="w+", dtype=np.float16, shape=(len(hd_t), args.d))
        for i0 in range(0, len(allidx), 65536): E[i0:i0 + 65536] = run(opp, hd_t, allidx[i0:i0 + 65536], own, emb=True).cpu().numpy().astype(np.float16)
        E.flush(); del E
    print(f"[{args.tag}] outputs {tag} written {time.time()-t0:.0f}s", flush=True)
snaps = {int(e) for e in args.snap.split(",") if e}
if args.own_only:                            # no training: vectors of the OWNERS' side of every training game from the loaded model (needs --init, --emb-out)
    os.makedirs(args.emb_out, exist_ok=True); allidx = torch.arange(len(hd_t), device=dev); E = np.lib.format.open_memmap(os.path.join(args.emb_out, f"train_own_{args.tag}.npy"), mode="w+", dtype=np.float16, shape=(len(hd_t), args.d))
    for i0 in range(0, len(allidx), 65536): E[i0:i0 + 65536] = run(own, hd_t, allidx[i0:i0 + 65536], opp, emb=True).cpu().numpy().astype(np.float16)
    E.flush(); del E; print(f"[{args.tag}] owners' side vectors of {len(hd_t)} training games written {time.time()-t0:.0f}s", flush=True); sys.exit(0)
log = []; step = 0; net.train(); first = 1; ckpt = os.path.join(args.out, f"ckpt_{args.tag}.pt")
if args.resume and os.path.exists(ckpt):
    ck = torch.load(ckpt, map_location=dev, weights_only=False); net.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
    log = ck["log"]; step = ck["step"]; first = ck["epoch"] + 1; torch.manual_seed(args.seed + 1000 * first); print(f"[{args.tag}] resumed after epoch {ck['epoch']}", flush=True); del ck
for epoch in range(first, args.epochs + 1):
    order = torch.randperm(len(rows_t), device=dev); tot = 0.0; te = time.time()
    if args.bucket:
        ch = args.bs * 64; nbk = len(order) // ch
        if nbk:
            head = order[:nbk * ch].view(nbk, ch); head = head.gather(1, own["n"][rows_t[head]].long().argsort(1)); bt = head.reshape(-1, args.bs); order = torch.cat([bt[torch.randperm(len(bt), device=dev)].reshape(-1), order[nbk * ch:]])
    for b in range(steps_per_epoch):
        ix = order[b * args.bs:(b + 1) * args.bs]
        mb = take_mixed(ix); batch, target = mb if isinstance(mb, tuple) else (mb, cls_t[ix]); ctxb = take(opp, hd_t, rows_t[ix]) if args.context else None
        if args.splice > 0: batch = splice(batch, ix)
        if args.sym:
            sk = torch.randint(0, 8, (len(ix),), device=dev); batch = symm(batch, sk); ctxb = symm(ctxb, sk) if ctxb is not None else None
        if args.prefix > 0:                  # show only an opening part of some games (the other player's tokens are cut at the same point)
            n0 = batch["n"].long(); cut = torch.where((torch.rand(len(ix), device=dev) < args.prefix) & (n0 > 40), 30 + (torch.rand(len(ix), device=dev) * (n0 - 30).clamp(min=1)).long(), n0); batch = dict(batch); batch["n"] = cut.to(batch["n"].dtype)
            if ctxb is not None: ctxb = dict(ctxb); ctxb["n"] = torch.minimum(ctxb["n"].long(), cut + 1).to(ctxb["n"].dtype)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            if args.mask_prob > 0:
                cnt = batch["n"].long(); span = int(cnt.max().clamp(min=1)); wh = torch.arange(span, device=dev)[None, :]
                hide = (torch.rand(len(ix), span, device=dev) < args.mask_prob) & (wh < cnt[:, None]) & (wh >= 2)
                summ, states = net.embed(batch, True, args.drop, hide=hide, ctx=ctxb)
                loss = F.cross_entropy(net.out(summ).float(), target, label_smoothing=args.smooth)
                if bool(hide.any()): loss = loss + args.mask_weight * F.cross_entropy(net.move_head(states[hide]).float(), batch["loc"][:, :span].long()[hide])
            else:
                loss = F.cross_entropy(net(batch, True, args.drop, ctx=ctxb).float(), target, label_smoothing=args.smooth)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
        if args.soft:                        # second batch: opponent sides with the teacher's soft identity labels
            r2 = s_rows_t[torch.randint(0, len(s_rows_t), (len(ix),), device=dev)] if not args.bucket else s_rows_t[(int(torch.randint(0, max(len(s_rows_t) - len(ix), 1), (1,)).item()) + torch.arange(len(ix), device=dev)).clamp(max=len(s_rows_t) - 1)]; b2 = take(opp, hd_t, r2); c2 = take(own, hd_t, r2) if args.context else None
            if args.sym: sk2 = torch.randint(0, 8, (len(r2),), device=dev); b2 = symm(b2, sk2); c2 = symm(c2, sk2) if c2 is not None else None
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                lp2 = torch.log_softmax(net(b2, True, args.drop, ctx=c2).float(), 1); tp = s_prob[r2]; wgt2 = (tp[:, 0] / 0.5).clamp(max=1.0); tp = tp / tp.sum(1, keepdim=True).clamp(min=1e-6)
                loss2 = args.soft_weight * (-(tp * lp2.gather(1, s_idx[r2])).sum(1) * wgt2).mean()
            scaler.scale(loss2).backward(); loss = loss + loss2.detach()
        scaler.unscale_(opt); nn.utils.clip_grad_norm_(net.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step(); tot += loss.item(); step += 1
        if b % 200 == 0: print(f"   epoch {epoch} step {b}/{steps_per_epoch} loss {tot / (b + 1):.3f} {time.time()-t0:.0f}s", flush=True)
        if not math.isfinite(tot): raise SystemExit("loss is not finite")
    v = validate(); v.update(epoch=epoch, train_loss=tot / steps_per_epoch, seconds=time.time() - t0); log.append(v)
    print(f"[{args.tag}] epoch {epoch} loss {v['train_loss']:.3f} {v['seconds']:.0f}s ({time.time()-te:.0f}s/epoch) | val top1 {v['top1']:.3f} top5 {v['top5']:.3f} nll {v['nll']:.2f} | p>=0.9: {v['conf90']:.3f} (precision {v['prec90']:.2f}) p>=0.5: {v['conf50']:.3f} ({v['prec50']:.2f}) | by class size top1/conf {v['by_size']}", flush=True)
    json.dump(log, open(os.path.join(args.out, f"log_{args.tag}.json"), "w"))
    torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(), "log": log, "step": step, "epoch": epoch}, ckpt + ".tmp"); os.replace(ckpt + ".tmp", ckpt)
    if epoch in snaps and epoch != args.epochs: write_outputs(f"{args.tag}e{epoch}")
    if epoch < args.epochs and os.path.exists(os.path.join(args.out, "PAUSE")):       # the queue asks to leave the card (shared GPU quota); the checkpoint above is complete
        print(f"[{args.tag}] paused after epoch {epoch}", flush=True); sys.exit(75)
if args.save_model: torch.save(net.state_dict(), os.path.join(args.out, f"model_{args.tag}.pt"))
if args.lean:                                # swap the sides on the device: outputs need the opponents' side of every training game
    del own, opt, scaler; own = None; torch.cuda.empty_cache() if dev.type == "cuda" else None
    opp = side_tensors(moves, lens, col == "B", sides=(False,))[1]; del moves
write_outputs(args.tag)
if os.path.exists(ckpt): os.remove(ckpt)
print(f"[{args.tag}] done {time.time()-t0:.0f}s", flush=True)
