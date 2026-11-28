"""The sequence identifier network (same definition as in seq_id.py), importable for local probes."""
import torch, torch.nn as nn

class Net(nn.Module):
    def __init__(s, d, layers, heads, C, M=160):
        super().__init__()
        E = lambda n: nn.Embedding(n, d)
        s.loc, s.c8, s.c12, s.nl, s.cap, s.dl, s.line, s.ro, s.rw, s.idx, s.pos, s.glob, s.ploc = E(362), E(65536), E(131072), E(8), E(4), E(8), E(8), E(291), E(291), E(400), E(M), E(4), E(363)
        s.inorm = nn.LayerNorm(d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True, activation="gelu")
        s.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False); s.norm = nn.LayerNorm(d); s.out = nn.Linear(d, C)
    def embed(s, b):
        n = b["n"].long(); L_ = int(n.max().clamp(min=1)); B = len(n); ar = torch.arange(L_, device=n.device)[None, :]
        pad = ar >= n[:, None]; misc = b["misc"][:, :L_].long()
        x = (s.loc(b["loc"][:, :L_].long()) + s.c8(b["c8"][:, :L_].long()) + s.c12(b["c12"][:, :L_].long()) + s.nl(misc & 7) + s.cap((misc >> 3) & 3) + s.dl((misc >> 5) & 7)
             + s.line((misc >> 8) & 7) + s.ro(b["ro"][:, :L_].long()) + s.rw(b["rw"][:, :L_].long()) + s.idx(b["idx"][:, :L_].long()) + s.ploc(b["ploc"][:, :L_].long()) + s.pos(ar.expand(B, L_)))
        g = s.glob(b["black"].long() * 2 + b["hd"].clamp(max=1))[:, None, :]
        x = s.inorm(torch.cat([g, x], 1)); pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=n.device), pad], 1)
        return s.norm(s.enc(x, src_key_padding_mask=pad)[:, 0])
