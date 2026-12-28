// Connect Four (7x6) and Othello (6x6): exact result of every move, PPO and AlphaZero-style training, PUCT search.
//
// Compile (code/two_games.py does this)
//   gcc -O3 -march=native -ffast-math -DGAME=1 -DHIDDEN=128 -o connect4_128 two_games.c -lm
//   GAME: 1 Connect Four, 2 Othello.  HIDDEN: units in each of the two hidden layers (128 or 256)
//
// Commands
//   train ppo SEED MOVES ENTROPY RANDOM OUT.net      train an agent with PPO
//   train az SEED MOVES VISITS RANDOM OUT.net        train an AlphaZero-style agent
//   draw OUT.set SEED COUNT MIN MAX [NET RANDOM]     draw positions from random play or from a network's own games
//   search NET SET OUT VISITS                        the network's probabilities; visits and mean value of every move
//   search-wins NET SET OUT VISITS                   the same with the win check (Connect Four)
//   search-equal NET SET OUT VISITS                  the same with equal probabilities for all moves
//   matched NET SET OUT VISITS LEVEL...              the same with the mean top probability set to each LEVEL
//   separate NET SET OUT VISITS                      value of every move after a separate search
//   match A.net B.net STARTS SEED RANDOM             direct games without search: won, drawn, lost by A
//
// RANDOM: most random moves at the start of a game. SET: a file of positions (see the struct Record). OUT: 32-bit
// floats, one row per position. The three search commands take several VISITS and then search once for each.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint64_t u64;
#ifndef HIDDEN
#define HIDDEN 128
#endif
#define COUNT_BITS __builtin_popcountll
#define LOWEST_BIT __builtin_ctzll

// ---------------------------------------------------------------- random numbers

static u64 rng;
static inline u64 random_bits(void) {
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    return rng * 2685821657736338717ULL;
}
static inline double uniform(void) { return (random_bits() >> 11) * (1.0 / 9007199254740992.0); }
static double normal(void) { return sqrt(-2 * log(uniform() + 1e-300)) * cos(6.283185307179586 * uniform()); }
static void seed_rng(u64 s) {
    rng = 88172645463325252ULL ^ ((s + 1) * 0x9E3779B97F4A7C15ULL);
    for (int i = 0; i < 20; i++) random_bits();
}

// ---------------------------------------------------------------- positions and rules

typedef struct {
    u64 me, opp; // stones of the side to move and of the opponent
} Position;

// table of the alpha-beta search that finds exact results
typedef struct {
    u64 key;
    int8_t low, high;
} Entry;
static Entry *table;

static inline u64 hash(u64 a, u64 b) {
    u64 h = (a * 0x9E3779B97F4A7C15ULL) ^ (b * 0xC2B2AE3D27D4EB4FULL);
    h ^= h >> 31;
    h *= 0xD6E8FEB86659FD93ULL;
    return h ^ (h >> 29);
}

// play() returns 0: the opponent moves next, 1: the opponent has to pass (Othello), 2: the game is over;
// then *result is the result for the side that has just moved (1 win, 0 draw, -1 loss).

#if GAME == 1 // ---- Connect Four: 7 bits per column, the lower 6 are cells

#define COLUMNS 7
#define ROWS 6
#define STEP 7
#define CELLS 42
#define MOVES 7
#define TABLE_BITS 24

static u64 FULL, BOTTOM;
static const int ORDER[7] = {3, 2, 4, 1, 5, 0, 6}; // middle columns first
static inline u64 column(int c) { return ((1ull << ROWS) - 1) << (c * STEP); }
static void init_game(void) {
    FULL = BOTTOM = 0;
    for (int c = 0; c < COLUMNS; c++) {
        FULL |= column(c);
        BOTTOM |= 1ull << (c * STEP);
    }
}
static Position start(void) {
    Position s = {0, 0};
    return s;
}
static inline int stones(const Position *s) { return COUNT_BITS(s->me | s->opp); }
static inline int cell(int i) { return (i / ROWS) * STEP + i % ROWS; }
static u64 legal(const Position *s) { // cells in which a stone can land
    u64 m = s->me | s->opp;
    return (m + BOTTOM) & FULL;
}
static inline int move_of(int bit) { return bit / STEP; }
static inline u64 target(u64 L, int move) { return L & column(move); }
static int has_four(u64 p) {
    u64 m;
    int d[4] = {1, STEP - 1, STEP, STEP + 1};
    for (int i = 0; i < 4; i++) {
        m = p & (p >> d[i]);
        if (m & (m >> (2 * d[i]))) return 1;
    }
    return 0;
}
static int play(Position *s, u64 to, int *result) {
    u64 mine = s->me | to;
    if (has_four(mine)) {
        *result = 1;
        return 2;
    }
    if (COUNT_BITS(mine | s->opp) == CELLS) {
        *result = 0;
        return 2;
    }
    u64 other = s->opp;
    s->opp = mine;
    s->me = other;
    return 0;
}
static inline u64 winning_cells(u64 p, u64 mask) { // empty cells that would complete four in a row for p
    u64 r = (p << 1) & (p << 2) & (p << 3);
    int d[3] = {STEP, STEP - 1, STEP + 1};
    for (int i = 0; i < 3; i++) {
        int s = d[i];
        u64 q = (p << s) & (p << (2 * s));
        r |= q & (p << (3 * s));
        r |= q & (p >> s);
        q = (p >> s) & (p >> (2 * s));
        r |= q & (p << s);
        r |= q & (p >> (3 * s));
    }
    return r & (FULL ^ mask);
}
static int alpha_beta(u64 me, u64 mask, int n, int alpha, int beta) {
    u64 possible = (mask + BOTTOM) & FULL, opp = me ^ mask, threats = winning_cells(opp, mask);
    u64 forced = possible & threats;
    if (forced) {
        if (forced & (forced - 1)) return -1;
        possible = forced;
    }
    possible &= ~(threats >> 1);
    if (!possible) return -1;
    if (n >= CELLS - 2) return 0;
    if (beta > 1) beta = 1;
    u64 key = me + mask;
    Entry *e = &table[(key * 0x9E3779B97F4A7C15ULL) >> (64 - TABLE_BITS)];
    if (e->key == key + 1) {
        if (e->low >= beta) return e->low;
        if (e->high <= alpha) return e->high;
        if (e->low == e->high) return e->low;
        if (e->low > alpha) alpha = e->low;
        if (e->high < beta) beta = e->high;
    }
    u64 moves[COLUMNS];
    int score[COLUMNS], k = 0;
    for (int i = 0; i < COLUMNS; i++) {
        u64 m = possible & column(ORDER[i]);
        if (!m) continue;
        int q = COUNT_BITS(winning_cells(me | m, mask | m));
        int j = k++;
        while (j > 0 && score[j - 1] < q) {
            score[j] = score[j - 1];
            moves[j] = moves[j - 1];
            j--;
        }
        score[j] = q;
        moves[j] = m;
    }
    int alpha0 = alpha, best = -1;
    for (int i = 0; i < k; i++) {
        int v = -alpha_beta(opp, mask | moves[i], n + 1, -beta, -alpha);
        if (v > best) best = v;
        if (v > alpha) alpha = v;
        if (alpha >= beta) break;
    }
    int low = -1, high = 1;
    if (best >= beta)
        low = best;
    else if (best <= alpha0)
        high = best;
    else
        low = high = best;
    if (e->key == key + 1) {
        if (e->low > low) low = e->low;
        if (e->high < high) high = e->high;
    }
    e->key = key + 1;
    e->low = low;
    e->high = high;
    return best;
}
static int solve(const Position *s) { // exact result for the side to move
    u64 mask = s->me | s->opp;
    int n = COUNT_BITS(mask);
    if (n >= CELLS) return 0;
    if (winning_cells(s->me, mask) & ((mask + BOTTOM) & FULL)) return 1;
    return alpha_beta(s->me, mask, n, -1, 1);
}

#else // ---- Othello: the middle 6x6 of an 8x8 bitboard

#define CELLS 36
#define MOVES 36
#define TABLE_BITS 22

static u64 BOARD;
static void init_game(void) {
    BOARD = 0;
    for (int r = 1; r <= 6; r++)
        for (int c = 1; c <= 6; c++) BOARD |= 1ull << (8 * r + c);
}
static Position start(void) {
    Position s;
    s.opp = (1ull << (8 * 3 + 3)) | (1ull << (8 * 4 + 4));
    s.me = (1ull << (8 * 3 + 4)) | (1ull << (8 * 4 + 3));
    return s;
}
static inline int stones(const Position *s) { return COUNT_BITS(s->me | s->opp); }
static inline int cell(int i) { return 8 * (i / 6 + 1) + i % 6 + 1; }
static inline int move_of(int bit) { return (bit / 8 - 1) * 6 + bit % 8 - 1; }
static inline u64 target(u64 L, int move) { return L & (1ull << cell(move)); }
static const int DIRECTION[4] = {1, 8, 9, 7};
static u64 legal_for(u64 P, u64 O) {
    u64 empty = BOARD & ~(P | O), L = 0;
    for (int i = 0; i < 4; i++) {
        int d = DIRECTION[i];
        u64 x = (P << d) & O;
        x |= (x << d) & O;
        x |= (x << d) & O;
        x |= (x << d) & O;
        L |= (x << d) & empty;
        x = (P >> d) & O;
        x |= (x >> d) & O;
        x |= (x >> d) & O;
        x |= (x >> d) & O;
        L |= (x >> d) & empty;
    }
    return L;
}
static u64 flipped(u64 P, u64 O, u64 m) {
    u64 f = 0;
    for (int i = 0; i < 4; i++) {
        int d = DIRECTION[i];
        u64 x = (m << d) & O;
        x |= (x << d) & O;
        x |= (x << d) & O;
        x |= (x << d) & O;
        if ((x << d) & P) f |= x;
        x = (m >> d) & O;
        x |= (x >> d) & O;
        x |= (x >> d) & O;
        x |= (x >> d) & O;
        if ((x >> d) & P) f |= x;
    }
    return f;
}
static u64 legal(const Position *s) { return legal_for(s->me, s->opp); }
static inline int sign(int x) { return (x > 0) - (x < 0); }
static int play(Position *s, u64 to, int *result) {
    u64 f = flipped(s->me, s->opp, to), P = s->me | to | f, O = s->opp & ~f;
    if (legal_for(O, P)) {
        s->me = O;
        s->opp = P;
        return 0;
    }
    if (legal_for(P, O)) {
        s->me = P;
        s->opp = O;
        return 1;
    }
    *result = sign(COUNT_BITS(P) - COUNT_BITS(O));
    return 2;
}
static int alpha_beta(u64 P, u64 O, int alpha, int beta) {
    u64 L = legal_for(P, O);
    if (!L) {
        if (!legal_for(O, P)) return sign(COUNT_BITS(P) - COUNT_BITS(O));
        return -alpha_beta(O, P, -beta, -alpha);
    }
    int empty = COUNT_BITS(BOARD & ~(P | O));
    Entry *e = 0;
    u64 key = 0;
    if (empty > 4) {
        key = hash(P, O) | 1;
        e = &table[key >> (64 - TABLE_BITS)];
        if (e->key == key) {
            if (e->low >= beta) return e->low;
            if (e->high <= alpha) return e->high;
            if (e->low == e->high) return e->low;
            if (e->low > alpha) alpha = e->low;
            if (e->high < beta) beta = e->high;
        }
    }
    u64 nextP[32], nextO[32];
    int score[32], k = 0;
    for (u64 x = L; x; x &= x - 1) { // first the moves that leave the opponent few replies
        u64 m = x & -x, f = flipped(P, O, m);
        u64 a = P | m | f, b = O & ~f;
        int q = empty > 4 ? COUNT_BITS(legal_for(b, a)) * 4 - ((m & 0x0042000000004200ULL) ? 6 : 0) : 0;
        int j = k++;
        while (j > 0 && score[j - 1] > q) {
            score[j] = score[j - 1];
            nextP[j] = nextP[j - 1];
            nextO[j] = nextO[j - 1];
            j--;
        }
        score[j] = q;
        nextP[j] = a;
        nextO[j] = b;
    }
    int alpha0 = alpha, best = -1;
    for (int i = 0; i < k; i++) {
        int v = -alpha_beta(nextO[i], nextP[i], -beta, -alpha);
        if (v > best) best = v;
        if (v > alpha) alpha = v;
        if (alpha >= beta || best == 1) break;
    }
    if (e) {
        int low = -1, high = 1;
        if (best >= beta)
            low = best;
        else if (best <= alpha0)
            high = best;
        else
            low = high = best;
        if (best == 1) low = 1;
        if (e->key == key) {
            if (e->low > low) low = e->low;
            if (e->high < high) high = e->high;
        }
        e->key = key;
        e->low = low;
        e->high = high;
    }
    return best;
}
static int solve(const Position *s) { return alpha_beta(s->me, s->opp, -1, 1); }

#endif

// Exact result of every move (-9: not legal); returns the best one.
static int exact_results(const Position *s, int8_t *v) {
    int best = -2;
    memset(v, -9, MOVES);
    for (u64 L = legal(s); L; L &= L - 1) {
        u64 m = L & -L;
        Position t = *s;
        int r, q = play(&t, m, &r);
        int x = q == 2 ? r : q == 1 ? solve(&t) : -solve(&t);
        v[move_of(LOWEST_BIT(m))] = x;
        if (x > best) best = x;
    }
    return best;
}

// ---------------------------------------------------------------- network: fully connected, two hidden layers
// Input: own and opponent's stones; output: a score for every move and the value. A .net file is this struct.

#define INPUTS (2 * CELLS)
typedef struct {
    float a[INPUTS][HIDDEN], ab[HIDDEN];       // input -> first hidden layer
    float b[HIDDEN][HIDDEN], bb[HIDDEN];       // first -> second hidden layer (rows: first)
    float c[MOVES + 1][HIDDEN], cb[MOVES + 1]; // second hidden layer -> output (last row: value)
} Network;
#define PARAMETERS (sizeof(Network) / sizeof(float))
static Network net, grad, mean1, mean2; // weights, gradient, the two running means of Adam
static long updates = 0;

typedef struct {
    int input[CELLS], n;
    float h1[HIDDEN], h2[HIDDEN], out[MOVES + 1], p[MOVES], value;
    uint8_t legal[MOVES];
} Output;

static void forward(const Position *s, Output *f) {
    f->n = 0;
    for (int i = 0; i < CELLS; i++) {
        u64 b = 1ull << cell(i);
        if (s->me & b)
            f->input[f->n++] = i;
        else if (s->opp & b)
            f->input[f->n++] = i + CELLS;
    }
    float *h = f->h1;
    memcpy(h, net.ab, sizeof(net.ab));
    for (int k = 0; k < f->n; k++) {
        float *w = net.a[f->input[k]];
        for (int j = 0; j < HIDDEN; j++) h[j] += w[j];
    }
    for (int j = 0; j < HIDDEN; j++) h[j] = h[j] > 0 ? h[j] : 0;
    { // units that are 0 are skipped
        float *o = f->h2;
        memcpy(o, net.bb, sizeof(net.bb));
        int on[HIDDEN], m = 0;
        for (int k = 0; k < HIDDEN; k++)
            if (h[k] > 0) on[m++] = k;
        int i = 0;
        for (; i + 3 < m; i += 4) {
            const float *w0 = net.b[on[i]], *w1 = net.b[on[i + 1]], *w2 = net.b[on[i + 2]], *w3 = net.b[on[i + 3]];
            float x0 = h[on[i]], x1 = h[on[i + 1]], x2 = h[on[i + 2]], x3 = h[on[i + 3]];
            for (int j = 0; j < HIDDEN; j++) o[j] += x0 * w0[j] + x1 * w1[j] + x2 * w2[j] + x3 * w3[j];
        }
        for (; i < m; i++) {
            const float *w0 = net.b[on[i]];
            float x0 = h[on[i]];
            for (int j = 0; j < HIDDEN; j++) o[j] += x0 * w0[j];
        }
        for (int j = 0; j < HIDDEN; j++) o[j] = o[j] > 0 ? o[j] : 0;
    }
    memset(f->legal, 0, sizeof(f->legal));
    for (u64 L = legal(s); L; L &= L - 1) f->legal[move_of(LOWEST_BIT(L))] = 1;
    float top = -1e30;
    for (int j = 0; j <= MOVES; j++) {
        if (j < MOVES && !f->legal[j]) {
            f->out[j] = 0;
            continue;
        }
        float q = net.cb[j];
        {
            const float *w = net.c[j];
            float sum[16] = {0};
            for (int k = 0; k < HIDDEN; k += 16)
                for (int t = 0; t < 16; t++) sum[t] += w[k + t] * f->h2[k + t];
            for (int t = 0; t < 16; t++) q += sum[t];
        }
        f->out[j] = q;
        if (j < MOVES && q > top) top = q;
    }
    float z = 0;
    for (int c = 0; c < MOVES; c++) {
        f->p[c] = f->legal[c] ? expf(f->out[c] - top) : 0;
        z += f->p[c];
    }
    for (int c = 0; c < MOVES; c++) f->p[c] /= z;
    f->value = tanhf(f->out[MOVES]);
}

static void backward(Output *f, float *d_out) { // adds the gradient of all weights, given that of the outputs
    float d2[HIDDEN] = {0}, d1[HIDDEN] = {0};
    for (int j = 0; j <= MOVES; j++) {
        float q = d_out[j];
        if (q == 0) continue;
        grad.cb[j] += q;
        for (int k = 0; k < HIDDEN; k++) {
            grad.c[j][k] += q * f->h2[k];
            d2[k] += q * net.c[j][k];
        }
    }
    for (int j = 0; j < HIDDEN; j++) {
        if (f->h2[j] <= 0) d2[j] = 0;
        grad.bb[j] += d2[j];
    }
    for (int k = 0; k < HIDDEN; k++) {
        float x = f->h1[k];
        if (x <= 0) continue;
        float *gw = grad.b[k];
        const float *w = net.b[k];
        float sum[16] = {0};
        for (int j = 0; j < HIDDEN; j += 16)
            for (int t = 0; t < 16; t++) {
                gw[j + t] += x * d2[j + t];
                sum[t] += d2[j + t] * w[j + t];
            }
        float s = 0;
        for (int t = 0; t < 16; t++) s += sum[t];
        d1[k] = s;
    }
    for (int k = 0; k < HIDDEN; k++)
        if (f->h1[k] <= 0) d1[k] = 0;
    for (int k = 0; k < HIDDEN; k++) grad.ab[k] += d1[k];
    for (int i = 0; i < f->n; i++) {
        float *w = grad.a[f->input[i]];
        for (int k = 0; k < HIDDEN; k++) w[k] += d1[k];
    }
}

static void adam(float rate, float scale) { // Adam with the norm of the gradient limited to 0.5
    updates++;
    float *p = (float *)&net, *q = (float *)&grad, *m = (float *)&mean1, *v = (float *)&mean2;
    double norm = 0;
    for (size_t i = 0; i < PARAMETERS; i++) {
        q[i] *= scale;
        norm += q[i] * q[i];
    }
    float clip = norm > 0.25 ? 0.5 / sqrt(norm) : 1;
    float c1 = 1 - powf(0.9f, updates), c2 = 1 - powf(0.999f, updates);
    for (size_t i = 0; i < PARAMETERS; i++) {
        float x = q[i] * clip;
        m[i] = .9f * m[i] + .1f * x;
        v[i] = .999f * v[i] + .001f * x * x;
        p[i] -= rate * (m[i] / c1) / (sqrtf(v[i] / c2) + 1e-5f);
    }
    memset(&grad, 0, sizeof(grad));
}

static void init_network(void) {
    memset(&net, 0, sizeof(net));
    float s1 = sqrt(2.0 / 10) * 0.6, s2 = sqrt(2.0 / HIDDEN);
    for (int i = 0; i < INPUTS; i++)
        for (int j = 0; j < HIDDEN; j++) net.a[i][j] = s1 * normal();
    for (int i = 0; i < HIDDEN; i++)
        for (int j = 0; j < HIDDEN; j++) net.b[i][j] = s2 * normal();
    for (int i = 0; i <= MOVES; i++)
        for (int j = 0; j < HIDDEN; j++) net.c[i][j] = 0.01f * normal();
}
static void save(const char *file) {
    FILE *h = fopen(file, "wb");
    if (!h || fwrite(&net, sizeof(net), 1, h) != 1) {
        perror(file);
        exit(2);
    }
    fclose(h);
}
static void load(const char *file) {
    FILE *h = fopen(file, "rb");
    if (!h || fread(&net, sizeof(net), 1, h) != 1) {
        fprintf(stderr, "cannot read the network %s\n", file);
        exit(2);
    }
    fclose(h);
}

static int sample(float *p) {
    double u = uniform(), s = 0;
    int last = -1;
    for (int c = 0; c < MOVES; c++)
        if (p[c] > 0) {
            last = c;
            s += p[c];
            if (u < s) return c;
        }
    return last;
}
static int most_probable(const float *p) {
    int b = 0;
    for (int c = 1; c < MOVES; c++)
        if (p[c] > p[b]) b = c;
    return b;
}
static u64 random_move(u64 L) {
    int k = (int)(uniform() * COUNT_BITS(L));
    while (k--) L &= L - 1;
    return L & -L;
}

// ---------------------------------------------------------------- PUCT search
// Follows the move with the largest Q + c P sqrt(1 + sum of visits) / (1 + N); c = 1.5, and Q = 0 without visits.

#define MOST_MOVES 24
typedef struct {
    Position s;
    int n, move[MOST_MOVES], child[MOST_MOVES];
    int8_t same_side[MOST_MOVES];                      // does the same side move again after this move?
    float N[MOST_MOVES], Q[MOST_MOVES], P[MOST_MOVES]; // visits, sum of values, probability
} Node;
static Node node[2002];
static const float C_PUCT = 1.5f;
static int check_wins = 0;               // win check (Connect Four)
static int equal = 0;                    // equal probabilities, with 0.1% random differences to break ties
static float temperature = 1, noise = 0; // of the probabilities; share of noise at the root in training

static void new_node(int i, const Position *s, float *value) {
    Output f;
    forward(s, &f);
    Node *d = &node[i];
    d->s = *s;
    d->n = 0;
    float z = 0;
    for (int c = 0; c < MOVES; c++)
        if (f.legal[c]) {
            int k = d->n++;
            d->move[k] = c;
            d->child[k] = -1;
            d->N[k] = d->Q[k] = 0;
            d->P[k] = equal              ? 1 + 1e-3f * (float)uniform()
                      : temperature == 1 ? f.p[c]
                                         : powf(f.p[c] + 1e-30f, 1 / temperature);
            z += d->P[k];
        }
    for (int k = 0; k < d->n; k++) d->P[k] /= z;
    *value = f.value;
}

static float search(const Position *s, int visits) { // returns the mean value; node[0] keeps the visits
    float v;
    int nodes = 1;
    new_node(0, s, &v);
    if (noise > 0) { // Dirichlet noise with alpha 1
        float d[MOST_MOVES], z = 0;
        for (int c = 0; c < node[0].n; c++) {
            d[c] = -logf(uniform() + 1e-12);
            z += d[c];
        }
        for (int c = 0; c < node[0].n; c++) node[0].P[c] = (1 - noise) * node[0].P[c] + noise * d[c] / z;
    }
    for (int t = 1; t <= visits; t++) {
        int path[64], chosen[64], same[64], depth = 0, x = 0;
        float value;
        while (1) {
            Node *q = &node[x];
            float total = 1;
            for (int c = 0; c < q->n; c++) total += q->N[c];
            float root = sqrtf(total), top = -1e9;
            int b = 0;
            for (int c = 0; c < q->n; c++) {
                float u = (q->N[c] ? q->Q[c] / q->N[c] : 0) + C_PUCT * q->P[c] * root / (1 + q->N[c]);
                if (u > top) {
                    top = u;
                    b = c;
                }
            }
            path[depth] = x;
            chosen[depth] = b;
            same[depth] = 0;
            depth++;
            if (q->child[b] >= 0) {
                same[depth - 1] = q->same_side[b];
                x = q->child[b];
                continue;
            }
            Position next = q->s;
            int r, k = play(&next, target(legal(&q->s), q->move[b]), &r);
            if (k == 2) {
                value = r;
                break;
            }
#if GAME == 1
            if (check_wins && (winning_cells(next.me, next.me | next.opp) & legal(&next))) {
                value = -1; // the opponent wins at once
                break;
            }
#endif
            float leaf;
            new_node(nodes, &next, &leaf);
            q = &node[x];
            q->child[b] = nodes++;
            q->same_side[b] = k;
            value = k ? leaf : -leaf;
            break;
        }
        for (int i = depth - 1; i >= 0; i--) {
            node[path[i]].N[chosen[i]]++;
            node[path[i]].Q[chosen[i]] += value;
            if (i > 0 && !same[i - 1]) value = -value;
        }
    }
    float sum = 0;
    for (int c = 0; c < node[0].n; c++) sum += node[0].Q[c];
    return sum / visits;
}

// ---------------------------------------------------------------- training: games start with 0 to RANDOM random moves

static int opening(Position *s, int most) { // returns the side to move: 0 the first player, 1 the second
    while (1) {
        *s = start();
        int k = most ? (int)(uniform() * (most + 1)) : 0, side = 0, ok = 1;
        while (k--) {
            int r, q = play(s, random_move(legal(s)), &r);
            if (q == 2) {
                ok = 0;
                break;
            }
            if (q == 0) side ^= 1;
        }
        if (ok) return side;
    }
}
typedef struct {
    Position s;
    int move, side;
    float log_p, value, result, advantage;
    float target[MOVES]; // AlphaZero-style: share of the visits
} Sample;

static float learning_rate(long done, long total) { // falls from 0.001 to 0.0001
    float rate = 1e-3f * (1 - 0.9f * done / total);
    return rate < 1e-4f ? 1e-4f : rate;
}

static void train_ppo(long total, float entropy, int random_moves) {
    int room = 4096 + CELLS + 8;
    Sample *S = malloc(room * sizeof(Sample));
    int *order = malloc(room * sizeof(int));
    long done = 0;
    while (done < total) {
        int n = 0;
        while (n < 4096) { // self-play
            Position s;
            int side = opening(&s, random_moves), first = n;
            float result;
            while (1) {
                Output f;
                forward(&s, &f);
                int a = sample(f.p);
                S[n].s = s;
                S[n].move = a;
                S[n].side = side;
                S[n].log_p = logf(f.p[a]);
                S[n].value = f.value;
                n++;
                int r, q = play(&s, target(legal(&s), a), &r);
                if (q == 2) {
                    result = side ? -r : r;
                    break;
                }
                if (q == 0) side ^= 1;
            }
            for (int i = first; i < n; i++) S[i].result = S[i].side ? -result : result;
        }
        done += n;
        double mu = 0, sd = 0;
        for (int i = 0; i < n; i++) {
            S[i].advantage = S[i].result - S[i].value;
            mu += S[i].advantage;
        }
        mu /= n;
        for (int i = 0; i < n; i++) sd += (S[i].advantage - mu) * (S[i].advantage - mu);
        sd = sqrt(sd / n) + 1e-6;
        for (int i = 0; i < n; i++) S[i].advantage = (S[i].advantage - mu) / sd;
        float rate = learning_rate(done, total);
        for (int epoch = 0; epoch < 4; epoch++) {
            for (int i = 0; i < n; i++) order[i] = i;
            for (int i = n - 1; i > 0; i--) {
                int j = random_bits() % (i + 1), t = order[i];
                order[i] = order[j];
                order[j] = t;
            }
            for (int s = 0; s + 256 <= n; s += 256) {
                for (int q = s; q < s + 256; q++) {
                    Sample *t = &S[order[q]];
                    Output f;
                    forward(&t->s, &f);
                    float log_p = logf(f.p[t->move] + 1e-12f), ratio = expf(log_p - t->log_p), d[MOVES + 1] = {0};
                    float A = t->advantage;
                    float g = ((A > 0 && ratio > 1.2f) || (A < 0 && ratio < 0.8f)) ? 0 : -A * ratio;
                    float E = 0;
                    for (int c = 0; c < MOVES; c++)
                        if (f.p[c] > 1e-12f) E -= f.p[c] * logf(f.p[c]);
                    for (int c = 0; c < MOVES; c++)
                        if (f.legal[c])
                            d[c] = g * ((c == t->move) - f.p[c]) + entropy * f.p[c] * (logf(f.p[c] + 1e-12f) + E);
                    d[MOVES] = 0.5f * (f.value - t->result) * (1 - f.value * f.value);
                    backward(&f, d);
                }
                adam(rate, 1.0f / 256);
            }
        }
    }
}

static void train_az(long total, int visits, int random_moves) {
    int room = 200000; // learns from the last 200,000 positions
    Sample *S = malloc((size_t)(room + 64) * sizeof(Sample));
    long done = 0;
    int size = 0, w = 0;
    noise = 0.25f;
    while (done < total) {
        int got = 0;
        while (got < 2048) { // self-play: 12 moves in proportion to the visits, then the most visited move
            Position s;
            int side = opening(&s, random_moves), k = 0;
            Sample game[CELLS + 2];
            float result;
            while (1) {
                search(&s, visits);
                float p[MOVES] = {0};
                for (int c = 0; c < node[0].n; c++) p[node[0].move[c]] = node[0].N[c] / visits;
                game[k].s = s;
                game[k].side = side;
                memcpy(game[k].target, p, sizeof(p));
                int a = k < 12 ? sample(p) : most_probable(p);
                k++;
                int r, q = play(&s, target(legal(&s), a), &r);
                if (q == 2) {
                    result = side ? -r : r;
                    break;
                }
                if (q == 0) side ^= 1;
            }
            for (int i = 0; i < k; i++) {
                game[i].result = game[i].side ? -result : result;
                S[w] = game[i];
                w = (w + 1) % room;
                if (size < room) size++;
            }
            got += k;
        }
        done += got;
        float rate = learning_rate(done, total);
        int steps = got * 4 / 256;
        if (size < 4096) continue;
        for (int s = 0; s < steps; s++) {
            for (int q = 0; q < 256; q++) {
                Sample *t = &S[random_bits() % size];
                Output f;
                forward(&t->s, &f);
                float d[MOVES + 1] = {0};
                for (int c = 0; c < MOVES; c++)
                    if (f.legal[c]) d[c] = f.p[c] - t->target[c];
                d[MOVES] = (f.value - t->result) * (1 - f.value * f.value);
                backward(&f, d);
            }
            adam(rate, 1.0f / 256);
        }
    }
    noise = 0;
}

// ---------------------------------------------------------------- files of positions (72 bytes each)

typedef struct {
    Position s;
    int stones, right, legal, best; // stones on the board, right moves, legal moves, best result
    int8_t result[40];              // exact result of every move: 1 win, 0 draw, -1 loss, -9 or less: not legal
} Record;

static Record *read_set(const char *file, int *n) {
    FILE *h = fopen(file, "rb");
    if (!h) {
        perror(file);
        exit(3);
    }
    fseek(h, 0, SEEK_END);
    *n = ftell(h) / sizeof(Record);
    rewind(h);
    Record *q = malloc((*n + 1) * sizeof(Record));
    if (fread(q, sizeof(Record), *n, h) != (size_t)*n) exit(3);
    fclose(h);
    return q;
}

static u64 *seen, seen_size;
static int is_new(u64 k) {
    u64 i = k % seen_size;
    while (seen[i]) {
        if (seen[i] == k) return 0;
        i = (i + 1) % seen_size;
    }
    seen[i] = k;
    return 1;
}

// Positions with MIN to MAX stones, without those where all moves (or the only move) have the same result.
static int draw(int argc, char **argv) {
    table = calloc(1ull << TABLE_BITS, sizeof(Entry));
    seed_rng(atoi(argv[3]));
    int N = atoi(argv[4]), low = atoi(argv[5]), high = atoi(argv[6]), k = 0;
    int games = argc > 7, random_moves = games ? atoi(argv[8]) : 0;
    if (games) load(argv[7]);
    seen_size = 8ull * N + 1009;
    seen = calloc(seen_size, 8);
    FILE *h = fopen(argv[2], "wb");
    long tries = 0;
    while (k < N && tries++ < 200L * N) {
        int stop = low + (int)(uniform() * (high - low + 1));
        Position s;
        if (games)
            opening(&s, random_moves);
        else
            s = start();
        int r, q = 0;
        while (q != 2 && stones(&s) < stop) {
            u64 L = legal(&s);
            if (games) {
                Output f;
                forward(&s, &f);
                q = play(&s, target(L, sample(f.p)), &r);
            } else
                q = play(&s, random_move(L), &r);
        }
        if (q == 2 || stones(&s) != stop || COUNT_BITS(legal(&s)) < 2) continue;
        if (!is_new(hash(s.me, s.opp) | 1)) continue;
        Record p;
        memset(&p, 0, sizeof(p));
        p.s = s;
        p.stones = stones(&s);
        p.best = exact_results(&s, p.result);
        for (int c = 0; c < MOVES; c++)
            if (p.result[c] > -9) {
                p.legal++;
                p.right += p.result[c] == p.best;
            }
        if (p.right == p.legal) continue;
        fwrite(&p, sizeof(p), 1, h);
        k++;
    }
    fclose(h);
    printf("%d positions, %ld tries\n", k, tries);
    return 0;
}

// ---------------------------------------------------------------- searches that grade moves

static void write_visits(FILE *h) { // visits of every move, then the mean values (-9: not visited)
    float row[2 * MOVES];
    memset(row, 0, sizeof(row));
#if GAME == 1
    Position *s = &node[0].s;
    u64 wins = check_wins ? winning_cells(s->me, s->me | s->opp) & legal(s) : 0;
    if (wins) // if a move wins at once, the judge picks the most visited of these
        for (int c = 0; c < node[0].n; c++) node[0].N[c] = target(wins, node[0].move[c]) ? node[0].N[c] + 0.001f : 0;
#endif
    for (int c = 0; c < node[0].n; c++) {
        row[node[0].move[c]] = node[0].N[c];
        row[MOVES + node[0].move[c]] = node[0].N[c] > 0 ? node[0].Q[c] / node[0].N[c] : -9;
    }
    fwrite(row, 4, 2 * MOVES, h);
}

static int run_search(int argc, char **argv) {
    load(argv[2]);
    int M;
    Record *p = read_set(argv[3], &M);
    FILE *h = fopen(argv[4], "wb");
    for (int i = 0; i < M; i++) {
        Output f;
        forward(&p[i].s, &f);
        fwrite(f.p, 4, MOVES, h);
        for (int k = 5; k < argc; k++) {
            search(&p[i].s, atoi(argv[k]));
            write_visits(h);
        }
    }
    fclose(h);
    return 0;
}

static float top_share(const Position *s, double power) { // top probability after raising all to this power
    Output f;
    forward(s, &f);
    double z = 0, top = 0;
    for (int c = 0; c < MOVES; c++)
        if (f.legal[c]) {
            double q = pow(f.p[c] + 1e-30, power);
            z += q;
            if (q > top) top = q;
        }
    return top / z;
}
static int run_matched(int argc, char **argv) {
    load(argv[2]);
    int M, visits = atoi(argv[5]);
    Record *p = read_set(argv[3], &M);
    FILE *h = fopen(argv[4], "wb");
    for (int l = 6; l < argc; l++) {
        double level = atof(argv[l]), low = log(0.02), high = log(60);
        int skip = M > 4000 ? M / 4000 : 1;
        for (int it = 0; it < 36; it++) { // finds the temperature by bisection
            double t = (low + high) / 2, m = 0;
            int c = 0;
            for (int i = 0; i < M; i += skip, c++) m += top_share(&p[i].s, exp(-t));
            if (m / c > level)
                low = t;
            else
                high = t;
        }
        temperature = exp((low + high) / 2);
        for (int i = 0; i < M; i++) {
            search(&p[i].s, visits);
            write_visits(h);
        }
        temperature = 1;
    }
    fclose(h);
    return 0;
}

static int run_separate(char **argv) { // value of every move for the side that plays it; if the game ends, its result
    load(argv[2]);
    int M, visits = atoi(argv[5]);
    Record *p = read_set(argv[3], &M);
    FILE *h = fopen(argv[4], "wb");
    float row[MOVES];
    for (int i = 0; i < M; i++) {
        for (int c = 0; c < MOVES; c++) row[c] = -9;
        for (u64 L = legal(&p[i].s); L; L &= L - 1) {
            int c = move_of(LOWEST_BIT(L)), r;
            Position s = p[i].s;
            int k = play(&s, L & -L, &r);
            if (k == 2)
                row[c] = r;
            else {
                float value = search(&s, visits);
                row[c] = k ? value : -value;
            }
        }
        fwrite(row, 4, MOVES, h);
    }
    fclose(h);
    return 0;
}

static int run_match(char **argv) { // two games per start, with colors swapped; both play their most probable move
    static Network A, B;
    load(argv[2]);
    A = net;
    load(argv[3]);
    B = net;
    int starts = atoi(argv[4]), random_moves = atoi(argv[6]);
    seed_rng(atoi(argv[5]));
    int won = 0, drawn = 0, lost = 0;
    for (int q = 0; q < starts; q++) {
        Position first;
        opening(&first, random_moves);
        for (int side = 0; side < 2; side++) {
            Position s = first;
            int turn = side, r = 0, k;
            while (1) {
                memcpy(&net, turn ? &B : &A, sizeof(net));
                Output f;
                forward(&s, &f);
                k = play(&s, target(legal(&s), most_probable(f.p)), &r);
                if (k == 2) break;
                if (k == 0) turn ^= 1;
            }
            int a = turn ? -r : r;
            if (a > 0)
                won++;
            else if (a < 0)
                lost++;
            else
                drawn++;
        }
    }
    printf("%d %d %d\n", won, drawn, lost);
    return 0;
}

int main(int argc, char **argv) {
    init_game();
    const char *c = argc > 1 ? argv[1] : "";
    if (!strcmp(c, "train") && argc == 8) {
        int az = !strcmp(argv[2], "az");
        seed_rng(atoi(argv[3]) + (az ? 100000 : 0));
        init_network();
        if (az)
            train_az(atol(argv[4]), atoi(argv[5]), atoi(argv[6]));
        else
            train_ppo(atol(argv[4]), atof(argv[5]), atoi(argv[6]));
        save(argv[7]);
        return 0;
    }
    if (!strcmp(c, "draw") && (argc == 7 || argc == 9)) return draw(argc, argv);
    if (!strncmp(c, "search", 6) && argc >= 6) {
        check_wins = !strcmp(c, "search-wins");
        equal = !strcmp(c, "search-equal");
        seed_rng(777);
        return run_search(argc, argv);
    }
    if (!strcmp(c, "matched") && argc >= 7) return run_matched(argc, argv);
    if (!strcmp(c, "separate") && argc == 6) return run_separate(argv);
    if (!strcmp(c, "match") && argc == 7) return run_match(argv);
    fprintf(stderr, "usage: see the head of two_games.c\n");
    return 1;
}
