// Per-move features of both players of a Go game (19x19, no handicap stones): board replay with captures.
// For every move: location, canonical 3x3 pattern (8 cells) and radius-2 diamond pattern (12 cells) around the point
// before the stone is played (colours relative to the mover, min over the 8 board symmetries), liberties of the
// mover's group after the move (capped at 4), stones captured (capped at 2), Chebyshev distance to the previous move
// (capped at 4), line (capped at 4), offsets to the previous move and to the mover's own previous move,
// location of the previous move.
#include <stdint.h>
#include <string.h>
#define PW 23
#define NB (PW*PW)
static const int OFF[12][2] = {{-1,-1},{-1,0},{-1,1},{0,-1},{0,1},{1,-1},{1,0},{1,1},{-2,0},{2,0},{0,-2},{0,2}};
static int D12[12];
static int PERM[8][12];
static int ready = 0;
static void sym(int s, int x, int y, int *ox, int *oy) {
    switch (s) {
        case 0: *ox = x;  *oy = y;  break;  case 1: *ox = -x; *oy = y;  break;
        case 2: *ox = x;  *oy = -y; break;  case 3: *ox = -x; *oy = -y; break;
        case 4: *ox = y;  *oy = x;  break;  case 5: *ox = -y; *oy = x;  break;
        case 6: *ox = y;  *oy = -x; break;  default: *ox = -y; *oy = -x; break;
    }
}
static void init(void) {
    for (int i = 0; i < 12; i++) D12[i] = OFF[i][0] * PW + OFF[i][1];
    for (int s = 0; s < 8; s++) for (int i = 0; i < 12; i++) {
        int ox, oy; sym(s, OFF[i][0], OFF[i][1], &ox, &oy);
        for (int j = 0; j < 12; j++) if (OFF[j][0] == ox && OFF[j][1] == oy) PERM[s][i] = j;
    }
    ready = 1;
}
typedef struct { uint16_t loc, c8, misc, relopp, relown, idx; uint32_t c12; uint16_t ploc, pad; } feat_t;   // 20 bytes
// moves: n entries, bit15 = colour (0 black, 1 white), low bits = x*19+y.  out_b / out_w: up to maxm features each.
void game_features(const uint16_t *moves, int n, feat_t *out_b, feat_t *out_w, int maxm, int *nb, int *nw) {
    if (!ready) init();
    uint8_t board[NB]; int stamp[NB]; int stack[400]; int cur = 0;
    memset(stamp, 0, sizeof(stamp));
    for (int i = 0; i < NB; i++) board[i] = 3;
    for (int x = 0; x < 19; x++) for (int y = 0; y < 19; y++) board[(x + 2) * PW + y + 2] = 0;
    static const int NEI[4] = {-PW, PW, -1, 1};
    int cnt[2] = {0, 0}; int lastx = -1, lasty = -1; int ownx[2] = {-1, -1}, owny[2] = {-1, -1};
    for (int m = 0; m < n; m++) {
        int col = moves[m] >> 15, loc = moves[m] & 0x1ff; int x = loc / 19, y = loc % 19;
        if (loc > 360) break;
        int p = (x + 2) * PW + y + 2; int me = col + 1, opp = 2 - col;
        if (board[p] != 0) break;
        int d[12];
        for (int i = 0; i < 12; i++) { int v = board[p + D12[i]]; d[i] = (v == 0 || v == 3) ? v : (v == me ? 1 : 2); }
        uint32_t c8 = 0xffffffffu, c12 = 0xffffffffu;
        for (int s = 0; s < 8; s++) {
            uint32_t a = 0, b = 0;
            for (int i = 0; i < 8; i++) a |= (uint32_t)d[i] << (2 * PERM[s][i]);
            b = a; for (int i = 8; i < 12; i++) b |= (uint32_t)d[i] << (2 * PERM[s][i]);
            if (a < c8) c8 = a; if (b < c12) c12 = b;
        }
        board[p] = me; int ncap = 0;
        for (int k = 0; k < 4; k++) {
            int q = p + NEI[k];
            if (board[q] != opp) continue;
            cur++; int sp = 0, top = 0, alive = 0; int grp[400]; stack[sp++] = q; stamp[q] = cur; grp[top++] = q;
            while (sp && !alive) {
                int s = stack[--sp];
                for (int e = 0; e < 4; e++) { int t = s + NEI[e]; int v = board[t];
                    if (v == 0) { alive = 1; break; }
                    if (v == opp && stamp[t] != cur) { stamp[t] = cur; stack[sp++] = t; grp[top++] = t; } }
            }
            if (!alive) { ncap += top; for (int i = 0; i < top; i++) board[grp[i]] = 0; }
        }
        cur++; int libs = 0; { int sp = 0; stack[sp++] = p; stamp[p] = cur;
            while (sp && libs < 4) { int s = stack[--sp];
                for (int e = 0; e < 4; e++) { int t = s + NEI[e]; int v = board[t];
                    if (v == 0) { if (stamp[t] != cur) { stamp[t] = cur; libs++; } }
                    else if (v == me && stamp[t] != cur) { stamp[t] = cur; stack[sp++] = t; } } } }
        if (libs > 4) libs = 4;
        int dl = 4, relopp = 0, relown = 0;
        if (lastx >= 0) { int ax = x - lastx, ay = y - lasty; int a1 = ax < 0 ? -ax : ax, a2 = ay < 0 ? -ay : ay; dl = a1 > a2 ? a1 : a2; if (dl > 3) dl = 4;
            int cx = ax < -8 ? -8 : (ax > 8 ? 8 : ax), cy = ay < -8 ? -8 : (ay > 8 ? 8 : ay); relopp = (cx + 8) * 17 + (cy + 8) + 1; }
        if (ownx[col] >= 0) { int ax = x - ownx[col], ay = y - owny[col]; int cx = ax < -8 ? -8 : (ax > 8 ? 8 : ax), cy = ay < -8 ? -8 : (ay > 8 ? 8 : ay); relown = (cx + 8) * 17 + (cy + 8) + 1; }
        int line = x; if (y < line) line = y; if (18 - x < line) line = 18 - x; if (18 - y < line) line = 18 - y; if (line > 4) line = 4;
        if (cnt[col] < maxm) {
            feat_t *f = (col == 0 ? out_b : out_w) + cnt[col];
            f->loc = (uint16_t)loc; f->c8 = (uint16_t)c8; f->c12 = c12; f->misc = (uint16_t)(libs | ((ncap > 2 ? 2 : ncap) << 3) | (dl << 5) | (line << 8));
            f->relopp = (uint16_t)relopp; f->relown = (uint16_t)relown; f->idx = (uint16_t)(m > 399 ? 399 : m);
            f->ploc = (uint16_t)(lastx >= 0 ? lastx * 19 + lasty + 1 : 0); f->pad = 0;
        }
        cnt[col]++; lastx = x; lasty = y; ownx[col] = x; owny[col] = y;
    }
    *nb = cnt[0] < maxm ? cnt[0] : maxm; *nw = cnt[1] < maxm ? cnt[1] : maxm;
}
// batch driver: games concatenated; offs[g]..offs[g+1] delimit game g. Output arrays [ngames, maxm] for each colour.
void batch_features(const uint16_t *moves, const int64_t *offs, int ngames, feat_t *out_b, feat_t *out_w, int maxm, int32_t *nb, int32_t *nw) {
    for (int g = 0; g < ngames; g++) {
        int a, b; game_features(moves + offs[g], (int)(offs[g + 1] - offs[g]), out_b + (int64_t)g * maxm, out_w + (int64_t)g * maxm, maxm, &a, &b);
        nb[g] = a; nw[g] = b;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Added for chal2 (2026-11-15): the whole board before each of a player's first K moves, for a per-move CNN.
// One board = 361 cells in loc order (x*19+y), two bits per cell (0 empty, 1 the mover's stone, 2 the opponent's),
// packed four cells per byte -> 91 bytes. Same replay (captures) as game_features.
#define BOARD_BYTES 91
static void pack_board(const uint8_t *board, int me, uint8_t *out) {
    memset(out, 0, BOARD_BYTES);
    for (int x = 0; x < 19; x++) for (int y = 0; y < 19; y++) {
        int v = board[(x + 2) * PW + y + 2]; int code = v == 0 ? 0 : (v == me ? 1 : 2); int i = x * 19 + y;
        out[i >> 2] |= (uint8_t)(code << ((i & 3) * 2));
    }
}
void game_boards(const uint16_t *moves, int n, uint8_t *out_b, uint8_t *out_w, int maxk) {
    if (!ready) init();
    uint8_t board[NB]; int stamp[NB]; int stack[400]; int cur = 0;
    memset(stamp, 0, sizeof(stamp));
    for (int i = 0; i < NB; i++) board[i] = 3;
    for (int x = 0; x < 19; x++) for (int y = 0; y < 19; y++) board[(x + 2) * PW + y + 2] = 0;
    static const int NEI[4] = {-PW, PW, -1, 1};
    int cnt[2] = {0, 0};
    for (int m = 0; m < n; m++) {
        int col = moves[m] >> 15, loc = moves[m] & 0x1ff; int x = loc / 19, y = loc % 19;
        if (loc > 360) break;
        int p = (x + 2) * PW + y + 2; int me = col + 1, opp = 2 - col;
        if (board[p] != 0) break;
        if (cnt[col] < maxk) pack_board(board, me, (col == 0 ? out_b : out_w) + (int64_t)cnt[col] * BOARD_BYTES);
        cnt[col]++;
        if (cnt[0] >= maxk && cnt[1] >= maxk) break;
        board[p] = me;
        for (int k = 0; k < 4; k++) {
            int q = p + NEI[k];
            if (board[q] != opp) continue;
            cur++; int sp = 0, top = 0, alive = 0; int grp[400]; stack[sp++] = q; stamp[q] = cur; grp[top++] = q;
            while (sp && !alive) {
                int s = stack[--sp];
                for (int e = 0; e < 4; e++) { int t = s + NEI[e]; int v = board[t];
                    if (v == 0) { alive = 1; break; }
                    if (v == opp && stamp[t] != cur) { stamp[t] = cur; stack[sp++] = t; grp[top++] = t; } }
            }
            if (!alive) for (int i = 0; i < top; i++) board[grp[i]] = 0;
        }
    }
}
void batch_boards(const uint16_t *moves, const int64_t *offs, int ngames, uint8_t *out_b, uint8_t *out_w, int maxk) {
    for (int g = 0; g < ngames; g++)
        game_boards(moves + offs[g], (int)(offs[g + 1] - offs[g]), out_b + (int64_t)g * maxk * BOARD_BYTES, out_w + (int64_t)g * maxk * BOARD_BYTES, maxk);
}
