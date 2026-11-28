"""Read-out of the identity channel as a per-game likelihood over the target's label.

For a game whose opponent appearance x has identity posterior P(k | x) over known players:
    l(L) = u + sum_k P(k|x) * q_{k,h}(L) / share_h(L)
  q_{k,h}(L)  distribution of the OWNER's label in training games (type h: hd0 / hd1 owner black / hd1 owner white) in
              which player k was confidently recognised as the opponent, shrunk towards the label-level table
  share_h(L)  share of type-h training games whose owner has label L
Identity mass outside the stored top-5 is handled at label level.
Files: ev_<tag>.npz and bank_<tag>.npz written by an identity model (seq_id.py)."""
from pathlib import Path
import numpy as np

import os
OUT = Path(os.environ.get("CHAL1_OUT", os.path.join(os.environ.get("CHAL1_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "artifacts/20261112-identity/out")))   # CHAL1_OUT: another folder with ev_/bank_ files
LEVELS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
L = {r: i for i, r in enumerate(LEVELS)}
CALIB = ["cohort20", "calib0", "calib1", "calib2", "calib3"]


def game_type(hd, black):
    return np.where(hd == 0, 0, np.where(black, 1, 2))


class Readout:
    def __init__(self, tag, exclude_owners=(), alpha=10.0, pmin_kernel=0.99, pmin_table=0.9, bank=None, ev=None):
        bk = np.load(OUT / f"bank_{tag}.npz") if bank is None else bank
        ev = np.load(OUT / f"ev_{tag}.npz") if ev is None else ev
        self.cr = ev["class_rank"]; C = len(self.cr)
        keep = ~np.isin(bk["owner"], np.asarray(list(exclude_owners))) if len(exclude_owners) else np.ones(len(bk["owner"]), bool)
        keep &= bk["owner"] != ev["class_player"][bk["top"]]              # an opponent cannot be the owner himself
        Lo = bk["owner_rank"].astype(int)[keep]; typ = game_type(bk["hd"][keep], bk["owner_color"][keep] == "B")
        top = bk["top"][keep].astype(np.int64); p1 = np.exp(bk["toplg"][keep] - bk["lse"][keep])
        conf = p1 >= pmin_kernel
        self.M = np.zeros((3, 10, 10))                       # M[h, L, r] = P(label of identified opponent = r | owner label L)
        for h in range(3):
            m = conf & (typ == h); c = np.zeros((10, 10)); np.add.at(c, (Lo[m], self.cr[top[m]]), 1.0); c += 0.5
            self.M[h] = c / c.sum(1, keepdims=True)
        self.share = np.array([np.bincount(Lo[typ == h], minlength=10) / max((typ == h).sum(), 1) for h in range(3)])
        G = self.M * self.share[:, :, None]; G = np.transpose(G, (0, 2, 1)); self.G = G / G.sum(2, keepdims=True)      # G[h, r, L]
        cnt = np.zeros((3, C, 10)); m = p1 >= pmin_table
        np.add.at(cnt, (typ[m], top[m], Lo[m]), 1.0)
        self.cnt = cnt; self.n_conf = int(m.sum()); self.n_bank = int(keep.sum())
        self.set_alpha(alpha)

    def set_alpha(self, alpha):
        base = self.G[:, self.cr, :]
        self.q = (self.cnt + alpha * base) / (self.cnt.sum(2, keepdims=True) + alpha)
        self.ratio_k = self.q / self.share[:, None, :]
        self.ratio_r = self.G / self.share[:, None, :]

    def game_terms(self, top5, p5, post, hd, black):
        """A[g, L] with l_g(L) = u + A[g, L]. top5/p5: identities and probabilities, post: rank-summed posterior [g, 10]."""
        typ = game_type(hd, black); A = np.zeros((len(typ), 10)); rest = post.astype(np.float64).copy()
        for j in range(top5.shape[1]):
            k = top5[:, j]; pj = p5[:, j].astype(np.float64)
            A += pj[:, None] * self.ratio_k[typ, k]
            np.add.at(rest, (np.arange(len(typ)), self.cr[k]), -pj)
        A += np.einsum("gr,grl->gl", np.clip(rest, 0.0, None), self.ratio_r[typ])
        return A


def load_games(ev, names, side="opp"):
    """concatenate the per-game identity outputs of several scanned sets, in file order"""
    top = np.vstack([ev[f"{n}_{side}_top"] for n in names]).astype(np.int64)
    p5T = np.vstack([ev[f"{n}_{side}_p5T"] for n in names]); post = np.vstack([ev[f"{n}_{side}_post"] for n in names])
    row_id = np.concatenate([ev[f"{n}_row_id"] for n in names]); job = np.concatenate([np.full(len(ev[f"{n}_row_id"]), n) for n in names])
    return top, p5T, post, row_id, job
