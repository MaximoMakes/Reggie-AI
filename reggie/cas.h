/* Tiny computer-algebra core for Sir Reggie: parse, simplify, print, evaluate, differentiate.
 * Plain C11 + libm. Nodes live in a per-query arena (cas_reset frees everything); a node budget guards runaway
 * expressions via longjmp. Integration, limits, solving and the natural-language front end live in calc.h. */
#ifndef RG_CAS_H
#define RG_CAS_H
#include "text.h"
#include <setjmp.h>

enum { N_NUM, N_VAR, N_ADD, N_MUL, N_POW, N_FN };
enum { F_SIN, F_COS, F_TAN, F_SEC, F_CSC, F_COT, F_ASIN, F_ACOS, F_ATAN, F_SINH, F_COSH, F_TANH, F_EXP, F_LN, F_ABS, F_NFN };
static const char *FNAME[F_NFN] = {"sin", "cos", "tan", "sec", "csc", "cot", "asin", "acos", "atan", "sinh", "cosh", "tanh", "exp", "ln", "abs"};
#define VPI '\1'
#define VE  '\2'
#define VDUM '#'

typedef struct Node { int t, f, n; double v; char var; struct Node **c; } Node;

/* ---------- arena ---------- */
#define CAS_MAXN 400000
typedef struct CChunk { struct CChunk *next; size_t used, cap; } CChunk;
static CChunk *cas_ch = NULL; static long cas_nn = 0; static jmp_buf cas_jb;
static void *cas_alloc(size_t n) {
    n = (n + 15) & ~(size_t)15;
    if (!cas_ch || cas_ch->used + n > cas_ch->cap) { size_t cap = n + 4096 > (1u << 20) ? n + 4096 : (1u << 20); CChunk *c = (CChunk *)xmalloc(sizeof(CChunk) + cap); c->next = cas_ch; c->used = 0; c->cap = cap; cas_ch = c; }
    void *p = (char *)(cas_ch + 1) + cas_ch->used; cas_ch->used += n; return p;
}
static void cas_reset(void) { while (cas_ch) { CChunk *n = cas_ch->next; free(cas_ch); cas_ch = n; } cas_nn = 0; }
static Node *mk(int t) { if (++cas_nn > CAS_MAXN) longjmp(cas_jb, 1); Node *x = (Node *)cas_alloc(sizeof(Node)); memset(x, 0, sizeof *x); x->t = t; return x; }
static Node *num(double v) { Node *x = mk(N_NUM); x->v = v; return x; }
static Node *vr(char c) { Node *x = mk(N_VAR); x->var = c; return x; }
static Node *nn(int t, int n, Node *const *c) { Node *x = mk(t); x->n = n; x->c = (Node **)cas_alloc(sizeof(Node *) * (size_t)(n ? n : 1)); for (int i = 0; i < n; i++) x->c[i] = c[i]; return x; }
static Node *add2(Node *a, Node *b) { Node *c[2] = {a, b}; return nn(N_ADD, 2, c); }
static Node *mul2(Node *a, Node *b) { Node *c[2] = {a, b}; return nn(N_MUL, 2, c); }
static Node *pw(Node *a, Node *b) { Node *c[2] = {a, b}; return nn(N_POW, 2, c); }
static Node *fn1(int f, Node *a) { Node *c[1] = {a}; Node *x = nn(N_FN, 1, c); x->f = f; return x; }
static Node *neg(Node *a) { return mul2(num(-1), a); }
static Node *sub2(Node *a, Node *b) { return add2(a, neg(b)); }
static Node *div2(Node *a, Node *b) { return mul2(a, pw(b, num(-1))); }

static int is_numv(const Node *e, double v) { return e->t == N_NUM && fabs(e->v - v) < 1e-12; }
static int is_intv(double v) { return fabs(v - floor(v + 0.5)) < 1e-9 && fabs(v) < 1e15; }
static int is_constvar(const Node *e) { return e->t == N_VAR && (e->var == VPI || e->var == VE); }

static int ncmp(const Node *a, const Node *b) {
    if (a->t != b->t) return a->t < b->t ? -1 : 1;
    switch (a->t) {
    case N_NUM: { double d = a->v - b->v, m = fmax(fabs(a->v), fabs(b->v)); if (fabs(d) <= 1e-12 * (m > 1 ? m : 1)) return 0; return d < 0 ? -1 : 1; }
    case N_VAR: return a->var == b->var ? 0 : (a->var < b->var ? -1 : 1);
    case N_FN: if (a->f != b->f) return a->f < b->f ? -1 : 1; return ncmp(a->c[0], b->c[0]);
    default: if (a->n != b->n) return a->n < b->n ? -1 : 1; for (int i = 0; i < a->n; i++) { int r = ncmp(a->c[i], b->c[i]); if (r) return r; } return 0;
    }
}
static int has_var(const Node *e, char v) {
    if (e->t == N_VAR) return e->var == v; if (e->t == N_NUM) return 0;
    for (int i = 0; i < e->n; i++) if (has_var(e->c[i], v)) return 1; return 0;
}
static int has_any_var(const Node *e) {
    if (e->t == N_VAR) return !(e->var == VPI || e->var == VE); if (e->t == N_NUM) return 0;
    for (int i = 0; i < e->n; i++) if (has_any_var(e->c[i])) return 1; return 0;
}
static void collect_vars(const Node *e, unsigned char *seen) {
    if (e->t == N_VAR) { if (!(e->var == VPI || e->var == VE || e->var == VDUM)) seen[(unsigned char)e->var] = 1; return; }
    for (int i = 0; i < e->n; i++) collect_vars(e->c[i], seen);
}
static int node_count(const Node *e) { int n = 1; for (int i = 0; i < e->n; i++) n += node_count(e->c[i]); return n; }

/* ---------- rationals ---------- */
static int as_rat(double v, long long *p, long long *q) {
    if (!isfinite(v) || fabs(v) > 1e12) return 0;
    for (long long d = 1; d <= 1000; d++) { double x = v * (double)d, r = floor(x + 0.5);
        if (fabs(x - r) <= 1e-11 * (fabs(x) > 1 ? fabs(x) : 1)) { *p = (long long)r; *q = d; return 1; } }
    return 0;
}

/* ---------- simplifier ---------- */
static Node *simp(Node *e);
static Node *simp_fn(int f, Node *a);
static Node *simp_pow(Node *b, Node *e);
static Node *simp_add(Node **in, int n0);
static Node *simp_mul(Node **in, int n0);
static Node *simp_mul2(Node *a, Node *b) { Node *c[2] = {a, b}; return simp_mul(c, 2); }
static Node *simp_add2(Node *a, Node *b) { Node *c[2] = {a, b}; return simp_add(c, 2); }

static void split_coef(Node *t, double *c, Node **rest) {
    if (t->t == N_MUL && t->c[0]->t == N_NUM) { *c = t->c[0]->v; *rest = t->n == 2 ? t->c[1] : nn(N_MUL, t->n - 1, t->c + 1); }
    else { *c = 1; *rest = t; }
}
static Node *make_term(double c, Node *rest) {
    if (fabs(c - 1) < 1e-14) return rest;
    if (rest->t == N_MUL) { Node **a = (Node **)cas_alloc(sizeof(Node *) * (size_t)(rest->n + 1)); a[0] = num(c); for (int i = 0; i < rest->n; i++) a[i + 1] = rest->c[i]; return nn(N_MUL, rest->n + 1, a); }
    return mul2(num(c), rest);
}
static double tdeg(const Node *t) {
    switch (t->t) { case N_NUM: return -1; case N_VAR: return is_constvar(t) ? 0 : 1;
    case N_POW: if (t->c[0]->t == N_VAR && t->c[1]->t == N_NUM) return t->c[1]->v * (is_constvar(t->c[0]) ? 0 : 1); return 0;
    case N_MUL: { double s = 0; int any = 0; for (int i = 0; i < t->n; i++) { double d = tdeg(t->c[i]); if (t->c[i]->t != N_NUM) { s += d > 0 ? d : 0; any = 1; } } return any ? s : -1; }
    default: return 0; }
}
static int add_cmp(const void *pa, const void *pb) {
    const Node *a = *(Node *const *)pa, *b = *(Node *const *)pb; double da = tdeg(a), db = tdeg(b);
    if (da != db) return da > db ? -1 : 1; return ncmp(a, b);
}
static int trank(const Node *b) { switch (b->t) { case N_NUM: return 0; case N_VAR: return is_constvar(b) ? 1 : 2; case N_FN: return 4; case N_ADD: return 5; default: return 3; } }
static int mul_cmp(const void *pa, const void *pb) {
    const Node *a = *(Node *const *)pa, *b = *(Node *const *)pb; const Node *ba = a->t == N_POW ? a->c[0] : a, *bb = b->t == N_POW ? b->c[0] : b;
    int ra = trank(ba), rb = trank(bb); if (ra != rb) return ra - rb; int c = ncmp(ba, bb); if (c) return c; return ncmp(a, b);
}

static Node *simp_add(Node **in, int n0) {
    int cap = 0; for (int i = 0; i < n0; i++) cap += in[i]->t == N_ADD ? in[i]->n : 1;
    Node **fl = (Node **)cas_alloc(sizeof(Node *) * (size_t)(cap + 1)); int m = 0;
    for (int i = 0; i < n0; i++) { if (in[i]->t == N_ADD) for (int j = 0; j < in[i]->n; j++) fl[m++] = in[i]->c[j]; else fl[m++] = in[i]; }
    double k = 0; Node **tr = (Node **)cas_alloc(sizeof(Node *) * (size_t)(cap + 1)); double *tc = (double *)cas_alloc(sizeof(double) * (size_t)(cap + 1)); int nt = 0;
    for (int j = 0; j < m; j++) { Node *t = fl[j]; if (t->t == N_NUM) { k += t->v; continue; }
        double c; Node *r; split_coef(t, &c, &r); int f = -1; for (int q = 0; q < nt; q++) if (!ncmp(tr[q], r)) { f = q; break; }
        if (f >= 0) tc[f] += c; else { tr[nt] = r; tc[nt] = c; nt++; } }
    Node **o = (Node **)cas_alloc(sizeof(Node *) * (size_t)(nt + 2)); int no = 0;
    for (int q = 0; q < nt; q++) { if (fabs(tc[q]) < 1e-13) continue; o[no++] = make_term(tc[q], tr[q]); }
    if (no > 1) qsort(o, (size_t)no, sizeof(Node *), add_cmp);
    if (fabs(k) > 1e-13 || no == 0) o[no++] = num(fabs(k) > 1e-13 ? k : 0);
    return no == 1 ? o[0] : nn(N_ADD, no, o);
}

static Node *simp_mul(Node **in, int n0) {
    int cap = 0; for (int i = 0; i < n0; i++) cap += in[i]->t == N_MUL ? in[i]->n : 1;
    Node **fl = (Node **)cas_alloc(sizeof(Node *) * (size_t)(cap + 1)); int m = 0;
    for (int i = 0; i < n0; i++) { if (in[i]->t == N_MUL) for (int j = 0; j < in[i]->n; j++) fl[m++] = in[i]->c[j]; else fl[m++] = in[i]; }
    double k = 1; Node **bs = (Node **)cas_alloc(sizeof(Node *) * (size_t)(cap + 1)), **ex = (Node **)cas_alloc(sizeof(Node *) * (size_t)(cap + 1)); int nb = 0;
    for (int j = 0; j < m; j++) { Node *f = fl[j]; if (f->t == N_NUM) { k *= f->v; continue; }
        Node *b = f->t == N_POW ? f->c[0] : f, *e = f->t == N_POW ? f->c[1] : num(1); int q = -1;
        for (int z = 0; z < nb; z++) if (!ncmp(bs[z], b)) { q = z; break; }
        if (q >= 0) ex[q] = simp_add2(ex[q], e); else { bs[nb] = b; ex[nb] = e; nb++; } }
    if (k == 0) return num(0);
    Node **o = (Node **)cas_alloc(sizeof(Node *) * (size_t)(nb + 2)); int no = 0, redo = 0;
    for (int q = 0; q < nb; q++) { Node *t = simp_pow(bs[q], ex[q]); if (t->t == N_NUM || t->t == N_MUL) redo = 1; o[no++] = t; }
    if (redo) { Node **a = (Node **)cas_alloc(sizeof(Node *) * (size_t)(no + 1)); for (int i = 0; i < no; i++) a[i] = o[i]; a[no] = num(k); return simp_mul(a, no + 1); }
    if (no > 1) qsort(o, (size_t)no, sizeof(Node *), mul_cmp);
    if (no == 0) return num(k);
    if (fabs(k - 1) < 1e-14 && no == 1) return o[0];
    if (fabs(k - 1) < 1e-14) return nn(N_MUL, no, o);
    Node **a = (Node **)cas_alloc(sizeof(Node *) * (size_t)(no + 1)); a[0] = num(k); for (int i = 0; i < no; i++) a[i + 1] = o[i]; return nn(N_MUL, no + 1, a);
}

static Node *pow_num(double bv, double ev, Node *bn, Node *en) {
    if (is_intv(ev)) { if (fabs(ev) <= 1024) { double r = pow(bv, ev); if (isfinite(r)) return num(r); } return pw(bn, en); }
    if (bv > 0) {
        double r = pow(bv, ev); long long p, q; if (as_rat(r, &p, &q) && fabs(r * (double)q - (double)p) < 1e-12 * (double)q * (fabs(r) + 1)) return num(r);
        if (fabs(ev - 0.5) < 1e-12) { long long P, Q; if (as_rat(bv, &P, &Q)) { long long A = P * Q, s = 1; if (A < 4000000000000LL) { for (long long d = 2; d * d <= A; d++) while (A % (d * d) == 0) { s *= d; A /= d * d; }
                if (s > 1 || Q > 1) { double co = (double)s / (double)Q; if (A == 1) return num(co); return mul2(num(co), pw(num((double)A), num(0.5))); } } } }
    }
    return pw(bn, en);
}
static Node *simp_pow(Node *b, Node *e) {
    if (is_numv(e, 0)) return num(1);
    if (is_numv(e, 1)) return b;
    if (b->t == N_NUM) { if (is_numv(b, 1)) return num(1); if (e->t == N_NUM) return pow_num(b->v, e->v, b, e); }
    if (b->t == N_VAR && b->var == VE) return simp_fn(F_EXP, e);
    if (b->t == N_FN && b->f == F_EXP) return simp_fn(F_EXP, simp_mul2(b->c[0], e));
    if (b->t == N_POW && e->t == N_NUM && is_intv(e->v)) return simp_pow(b->c[0], simp_mul2(b->c[1], e));
    if (b->t == N_POW && b->c[1]->t == N_NUM && is_intv(b->c[1]->v) && fmod(fabs(b->c[1]->v), 2) < 0.5 && e->t == N_NUM && fabs(e->v - 0.5) < 1e-12 && b->c[1]->v > 0) { /* sqrt(x^(2k)) = |x|^k */
        return simp_pow(simp_fn(F_ABS, b->c[0]), num(b->c[1]->v / 2)); }
    if (b->t == N_MUL && e->t == N_NUM) {
        if (is_intv(e->v)) { Node **a = (Node **)cas_alloc(sizeof(Node *) * (size_t)b->n); for (int i = 0; i < b->n; i++) a[i] = simp_pow(b->c[i], e); return simp_mul(a, b->n); }
        if (b->c[0]->t == N_NUM && b->c[0]->v > 0) { Node *rest = b->n == 2 ? b->c[1] : nn(N_MUL, b->n - 1, b->c + 1); Node *c[2] = {pow_num(b->c[0]->v, e->v, b->c[0], e), simp_pow(rest, e)}; return simp_mul(c, 2); }
    }
    return pw(b, e);
}

static Node *trig_exact(int f, double deg) { /* sin/cos/tan at multiples of 30 and 45 degrees; NULL if not tabulated */
    double d = fmod(deg, 360.0); if (d < 0) d += 360.0; long long k = (long long)floor(d + 0.5); if (fabs(d - (double)k) > 1e-9) return NULL;
    if (f == F_COS) k = (k + 90) % 360; else if (f == F_TAN) { Node *s = trig_exact(F_SIN, deg), *c = trig_exact(F_COS, deg); if (!s || !c || is_numv(c, 0)) return NULL; return simp(div2(s, c)); }
    else if (f != F_SIN) return NULL;
    int sgn = k >= 180 ? -1 : 1; long long r = k % 180; if (r > 90) r = 180 - r;
    switch (r) { case 0: return num(0); case 30: return num(0.5 * sgn); case 45: return simp(mul2(num(0.5 * sgn), pw(num(2), num(0.5)))); case 60: return simp(mul2(num(0.5 * sgn), pw(num(3), num(0.5)))); case 90: return num(sgn); default: return NULL; }
}
static int pi_multiple(const Node *a, double *k) {
    if (a->t == N_VAR && a->var == VPI) { *k = 1; return 1; }
    if (a->t == N_MUL && a->n == 2 && a->c[0]->t == N_NUM && a->c[1]->t == N_VAR && a->c[1]->var == VPI) { *k = a->c[0]->v; return 1; }
    return 0;
}
static Node *simp_fn(int f, Node *a) {
    double k;
    if (a->t == N_NUM) {
        double v = a->v;
        switch (f) { case F_SIN: case F_TAN: case F_ASIN: case F_ATAN: case F_SINH: case F_TANH: if (v == 0) return num(0); break;
        case F_COS: case F_COSH: case F_EXP: if (v == 0) return num(1); break; case F_LN: if (v == 1) return num(0); break; default: break; }
        if (f == F_ABS) return num(fabs(v));
        if (f == F_EXP && v == 1) return vr(VE);
        if (f == F_ATAN && v == 1) return simp(mul2(num(0.25), vr(VPI)));
        if (f == F_ASIN && v == 1) return simp(mul2(num(0.5), vr(VPI)));
        if (f == F_ACOS && v == 1) return num(0);
        if (f == F_ACOS && v == 0) return simp(mul2(num(0.5), vr(VPI)));
        return fn1(f, a);
    }
    if ((f == F_SIN || f == F_COS || f == F_TAN) && pi_multiple(a, &k)) { Node *r = trig_exact(f, k * 180.0); if (r) return r; }
    if (f == F_LN && a->t == N_VAR && a->var == VE) return num(1);
    if (f == F_LN && a->t == N_FN && a->f == F_EXP) return a->c[0];
    if (f == F_EXP && a->t == N_FN && a->f == F_LN) return a->c[0];
    if (f == F_ABS && a->t == N_FN && a->f == F_ABS) return a;
    if (f == F_ABS && a->t == N_FN && a->f == F_EXP) return a;
    if (f == F_ABS && a->t == N_POW && a->c[1]->t == N_NUM && is_intv(a->c[1]->v) && fmod(fabs(a->c[1]->v), 2) < 0.5) return a;
    if (a->t == N_MUL && a->c[0]->t == N_NUM && a->c[0]->v < 0) {   /* parity */
        Node *pos = simp(make_term(-a->c[0]->v, a->n == 2 ? a->c[1] : nn(N_MUL, a->n - 1, a->c + 1)));
        switch (f) { case F_SIN: case F_TAN: case F_ASIN: case F_ATAN: case F_SINH: case F_TANH: case F_CSC: case F_COT: return simp_mul2(num(-1), simp_fn(f, pos));
        case F_COS: case F_COSH: case F_ABS: case F_SEC: return simp_fn(f, pos); default: break; } }
    return fn1(f, a);
}

static Node *simp(Node *e) {
    switch (e->t) {
    case N_NUM: case N_VAR: return e;
    case N_FN: return simp_fn(e->f, simp(e->c[0]));
    case N_POW: { Node *b = simp(e->c[0]), *x = simp(e->c[1]); return simp_pow(b, x); }
    case N_ADD: { Node **a = (Node **)cas_alloc(sizeof(Node *) * (size_t)e->n); for (int i = 0; i < e->n; i++) a[i] = simp(e->c[i]); return simp_add(a, e->n); }
    case N_MUL: { Node **a = (Node **)cas_alloc(sizeof(Node *) * (size_t)e->n); for (int i = 0; i < e->n; i++) a[i] = simp(e->c[i]); return simp_mul(a, e->n); }
    }
    return e;
}

static Node *subst(Node *e, const Node *from, Node *to) {
    if (!ncmp(e, from)) return to;
    if (e->t == N_NUM || e->t == N_VAR) return e;
    Node **a = (Node **)cas_alloc(sizeof(Node *) * (size_t)(e->n ? e->n : 1)); int ch = 0;
    for (int i = 0; i < e->n; i++) { a[i] = subst(e->c[i], from, to); if (a[i] != e->c[i]) ch = 1; }
    if (!ch) return e;
    Node *r = nn(e->t, e->n, a); r->f = e->f; return r;
}
static Node *subst_var(Node *e, char v, Node *to) { Node *vv = vr(v); return subst(e, vv, to); }

/* ---------- numeric evaluation ---------- */
static double evalf(const Node *e, const double *V) {
    switch (e->t) {
    case N_NUM: return e->v;
    case N_VAR: return e->var == VPI ? M_PI : e->var == VE ? M_E : V[(unsigned char)e->var];
    case N_ADD: { double s = 0; for (int i = 0; i < e->n; i++) s += evalf(e->c[i], V); return s; }
    case N_MUL: { double s = 1; for (int i = 0; i < e->n; i++) s *= evalf(e->c[i], V); return s; }
    case N_POW: { double b = evalf(e->c[0], V), x = evalf(e->c[1], V); if (b < 0 && !is_intv(x)) { double r = 1.0 / x; if (is_intv(r) && fmod(fabs(r), 2) > 0.5) return -pow(-b, x); return NAN; } return pow(b, x); }
    case N_FN: { double a = evalf(e->c[0], V);
        switch (e->f) { case F_SIN: return sin(a); case F_COS: return cos(a); case F_TAN: return tan(a); case F_SEC: return 1 / cos(a); case F_CSC: return 1 / sin(a); case F_COT: return 1 / tan(a);
        case F_ASIN: return asin(a); case F_ACOS: return acos(a); case F_ATAN: return atan(a); case F_SINH: return sinh(a); case F_COSH: return cosh(a); case F_TANH: return tanh(a);
        case F_EXP: return exp(a); case F_LN: return log(a); case F_ABS: return fabs(a); } }
    }
    return NAN;
}
static double eval1(const Node *e, char v, double x) { double V[256]; memset(V, 0, sizeof V); V[(unsigned char)v] = x; return evalf(e, V); }

/* ---------- printing ---------- */
static void fmt_real(Sb *o, double v) {
    if (isnan(v)) { sb_add(o, "undefined"); return; } if (isinf(v)) { sb_add(o, v < 0 ? "-infinity" : "infinity"); return; }
    char b[48]; snprintf(b, sizeof b, "%.10g", v); sb_add(o, b);
}
static void fmt_exact_num(Sb *o, double v) {
    long long p, q; if (as_rat(v, &p, &q)) { if (q == 1) sb_addf(o, "%lld", p); else sb_addf(o, "%lld/%lld", p, q); } else fmt_real(o, v);
}
static int nprec(const Node *e) {
    switch (e->t) {
    case N_NUM: { long long p, q; if (as_rat(e->v, &p, &q)) return p < 0 ? 1 : q > 1 ? 2 : 4; return e->v < 0 ? 1 : 4; }
    case N_VAR: return 4;
    case N_ADD: return 1;
    case N_MUL: return (e->c[0]->t == N_NUM && e->c[0]->v < 0) ? 1 : 2;
    case N_POW: return 3;
    case N_FN: return e->f == F_EXP ? 3 : 4;
    }
    return 4;
}
static void pr(Sb *o, const Node *e, int ctx);
static void pr_paren(Sb *o, const Node *e, int ctx) { if (nprec(e) < ctx) { sb_addc(o, '('); pr(o, e, 0); sb_addc(o, ')'); } else pr(o, e, ctx); }
static void pr_mul(Sb *o, const Node *e) {
    double co = 1; int s = 0; if (e->c[0]->t == N_NUM) { co = e->c[0]->v; s = 1; }
    Sb nu, de; sb_init(&nu); sb_init(&de); int nnu = 0, nde = 0; char lastn = 0, lastd = 0;
    long long cp = 1, cq = 1; if (!as_rat(co, &cp, &cq)) { cp = 0; cq = 1; }
    int neg_ = co < 0; double acf = fabs(co);
    Sb ntok[16]; Sb dtok[16]; int nn_ = 0, nd_ = 0; /* factor strings */
    for (int i = s; i < e->n; i++) {
        const Node *f = e->c[i];
        if (f->t == N_POW && f->c[1]->t == N_NUM && f->c[1]->v < 0 && nd_ < 15) {
            Node tmp = *f; Node ex = {N_NUM, 0, 0, -f->c[1]->v, 0, NULL}; Node pp = {N_POW, 0, 2, 0, 0, NULL}; Node *ch[2] = {f->c[0], &ex}; pp.c = ch; (void)tmp;
            sb_init(&dtok[nd_]); if (fabs(ex.v - 1) < 1e-12) pr_paren(&dtok[nd_], f->c[0], 3); else if (fabs(ex.v - 0.5) < 1e-12) { sb_add(&dtok[nd_], "sqrt("); pr(&dtok[nd_], f->c[0], 0); sb_addc(&dtok[nd_], ')'); } else pr(&dtok[nd_], &pp, 3);
            nd_++; }
        else if (nn_ < 15) { sb_init(&ntok[nn_]); pr_paren(&ntok[nn_], f, 3); nn_++; }
    }
    (void)lastn; (void)lastd; (void)nnu; (void)nde;
    int numer_has_coef = 0, denom_coef = 1;
    if (cp != 0) { if (cp != 1 && !(llabs(cp) == 1)) numer_has_coef = 1; if (llabs(cp) != 1 || nn_ == 0) numer_has_coef = numer_has_coef || nn_ == 0; denom_coef = (int)cq; }
    if (neg_) sb_addc(&nu, '-');
    if (cp != 0) { long long ap = llabs(cp); if (ap != 1 || nn_ == 0) sb_addf(&nu, "%lld", ap); }
    else { char b[48]; snprintf(b, sizeof b, "%.10g", acf); sb_add(&nu, b); }
    char prev = nu.n ? nu.s[nu.n - 1] : 0; int have = nu.n > (neg_ ? 1u : 0u); int onlycoef = have;   /* digits are a bare coefficient only before the first factor */
    for (int i = 0; i < nn_; i++) {
        char first = ntok[i].s[0]; int cd = onlycoef && isdigit((unsigned char)prev);
        if (have) { if (cd && (isdigit((unsigned char)first) || first == '.')) sb_add(&nu, "*"); else if (!cd && (isalpha((unsigned char)first) || first == '(' || isdigit((unsigned char)first))) sb_addc(&nu, ' '); }
        sb_add(&nu, ntok[i].s); prev = nu.s[nu.n - 1]; have = 1; onlycoef = 0; sb_free(&ntok[i]);
    }
    int dparts = nd_ + (denom_coef != 1 ? 1 : 0);
    if (dparts == 0) { sb_add(o, nu.s); }
    else {
        if (nn_ == 0 && cp != 0 && llabs(cp) == 1) { sb_free(&nu); sb_init(&nu); if (neg_) sb_addc(&nu, '-'); sb_addc(&nu, '1'); }
        sb_add(o, nu.s); sb_addc(o, '/');
        if (dparts > 1) sb_addc(o, '(');
        have = 0; prev = 0;
        if (denom_coef != 1) { sb_addf(o, "%d", denom_coef); prev = '0'; have = 1; }
        for (int i = 0; i < nd_; i++) { char first = dtok[i].s[0]; if (have) { if (isdigit((unsigned char)prev) && !(isalpha((unsigned char)first))) sb_add(o, "*"); else if (!isdigit((unsigned char)prev)) sb_addc(o, ' '); }
            sb_add(o, dtok[i].s); prev = dtok[i].s[strlen(dtok[i].s) - 1]; have = 1; }
        if (dparts > 1) sb_addc(o, ')');
    }
    for (int i = 0; i < nd_; i++) sb_free(&dtok[i]);
    sb_free(&nu); sb_free(&de);
}
static void pr(Sb *o, const Node *e, int ctx) {
    (void)ctx;
    switch (e->t) {
    case N_NUM: fmt_exact_num(o, e->v); return;
    case N_VAR: if (e->var == VPI) sb_add(o, "pi"); else if (e->var == VE) sb_addc(o, 'e'); else sb_addc(o, e->var); return;
    case N_ADD:
        for (int i = 0; i < e->n; i++) { const Node *t = e->c[i]; double c; int ng = 0; const Node *show = t; Node *tmp = NULL;
            if (t->t == N_NUM && t->v < 0) { ng = 1; tmp = num(-t->v); show = tmp; }
            else if (t->t == N_MUL && t->c[0]->t == N_NUM && t->c[0]->v < 0) { ng = 1; Node *r; split_coef((Node *)t, &c, &r); tmp = make_term(-c, r); show = tmp; }
            if (i == 0) { if (ng) sb_addc(o, '-'); } else sb_add(o, ng ? " - " : " + ");
            pr_paren(o, show, 2); }
        return;
    case N_MUL: pr_mul(o, e); return;
    case N_POW: { const Node *b = e->c[0], *x = e->c[1];
        if (x->t == N_NUM && fabs(x->v - 0.5) < 1e-12) { sb_add(o, "sqrt("); pr(o, b, 0); sb_addc(o, ')'); return; }
        if (x->t == N_NUM && x->v < 0) { Node ex = {N_NUM, 0, 0, -x->v, 0, NULL}; Node pp = {N_POW, 0, 2, 0, 0, NULL}; Node *ch[2] = {(Node *)b, &ex}; pp.c = ch; sb_add(o, "1/"); if (fabs(ex.v - 1) < 1e-12) pr_paren(o, b, 3); else if (fabs(ex.v - 0.5) < 1e-12) { sb_add(o, "sqrt("); pr(o, b, 0); sb_addc(o, ')'); } else pr(o, &pp, 0); return; }
        pr_paren(o, b, 4); sb_addc(o, '^'); pr_paren(o, x, 4); return; }
    case N_FN:
        if (e->f == F_ABS) { sb_addc(o, '|'); pr(o, e->c[0], 0); sb_addc(o, '|'); return; }
        if (e->f == F_EXP) { sb_add(o, "e^"); pr_paren(o, e->c[0], 4); return; }
        if (e->f == F_LN && e->c[0]->t == N_FN && e->c[0]->f == F_ABS) { sb_add(o, "ln|"); pr(o, e->c[0]->c[0], 0); sb_addc(o, '|'); return; }
        sb_add(o, FNAME[e->f]); sb_addc(o, '('); pr(o, e->c[0], 0); sb_addc(o, ')'); return;
    }
}
static char *node_str(const Node *e) { Sb o; sb_init(&o); pr(&o, e, 0); return o.s; }   /* caller frees */

/* ---------- parser ---------- */
typedef struct { const char *s; int i, err, depth, log10mode; } Par;
static Node *p_expr(Par *p);
static void p_ws(Par *p) { while (p->s[p->i] == ' ' || p->s[p->i] == '\t') p->i++; }
static int p_fn_lookup(const char *w, int len, int *f, int *log10) {
    static const struct { const char *n; int f; } T[] = {{"arcsin", F_ASIN}, {"arccos", F_ACOS}, {"arctan", F_ATAN}, {"asin", F_ASIN}, {"acos", F_ACOS}, {"atan", F_ATAN}, {"sinh", F_SINH}, {"cosh", F_COSH}, {"tanh", F_TANH},
        {"sin", F_SIN}, {"cos", F_COS}, {"tan", F_TAN}, {"sec", F_SEC}, {"csc", F_CSC}, {"cot", F_COT}, {"exp", F_EXP}, {"ln", F_LN}, {"abs", F_ABS}, {"log", -1}, {"sqrt", -2}, {"cbrt", -3}};
    for (int i = 0; i < (int)(sizeof T / sizeof T[0]); i++) if ((int)strlen(T[i].n) == len && !strncmp(w, T[i].n, (size_t)len)) { *f = T[i].f; (void)log10; return 1; }
    return 0;
}
static int p_atom_start(const Par *p) { char c = p->s[p->i]; return isalpha((unsigned char)c) || isdigit((unsigned char)c) || c == '(' || c == '.'; }
static Node *p_unary(Par *p);
static Node *p_apply_fn(Par *p, int f, Node *a) {
    if (f == -1) return p->log10mode ? simp(div2(fn1(F_LN, a), fn1(F_LN, num(10)))) : fn1(F_LN, a);
    if (f == -2) return pw(a, num(0.5)); if (f == -3) return pw(a, num(1.0 / 3.0)); return fn1(f, a);
}
static Node *p_atom(Par *p) {
    p_ws(p); if (p->err || ++p->depth > 60) { p->err = 1; return num(0); }
    Node *r = NULL; char c = p->s[p->i];
    if (c == '(') { p->i++; r = p_expr(p); p_ws(p); if (p->s[p->i] != ')') p->err = 1; else p->i++; }
    else if (isdigit((unsigned char)c) || c == '.') { char *end; double v = strtod(p->s + p->i, &end); if (end == p->s + p->i) p->err = 1; else p->i = (int)(end - p->s); r = num(v);
        if (p->s[p->i] == '%') { p->i++; r = num(v / 100.0); } }
    else if (isalpha((unsigned char)c)) {
        int st = p->i, len = 0; while (isalpha((unsigned char)p->s[st + len])) len++;
        int f; char word[40]; if (len >= (int)sizeof word) { p->err = 1; p->depth--; return num(0); } memcpy(word, p->s + st, (size_t)len); word[len] = 0;
        int flen = 0; if (p_fn_lookup(word, len, &f, NULL)) flen = len; else { for (int l = len - 1; l >= 2 && !flen; l--) if (p_fn_lookup(word, l, &f, NULL)) flen = l; }  /* "sinx" -> sin x */
        if (flen && (flen == len || len - flen <= 3)) {
            p->i = st + flen; p_ws(p); Node *ex = NULL;
            if (p->s[p->i] == '^') { p->i++; ex = p_unary(p); p_ws(p); }
            Node *a;
            if (p->s[p->i] == '(') { a = p_atom(p); }
            else { Node *b0 = p_unary(p); if (b0->t == N_NUM && p_atom_start(p) && p->s[p->i] != '(') { Node *b1 = p_unary(p); b0 = mul2(b0, b1); } a = b0; }
            if (ex && is_numv(ex, -1) && (f == F_SIN || f == F_COS || f == F_TAN)) { r = fn1(f == F_SIN ? F_ASIN : f == F_COS ? F_ACOS : F_ATAN, a); }
            else { r = p_apply_fn(p, f, a); if (ex) r = pw(r, ex); }
        } else if (len == 2 && !strncmp(word, "pi", 2)) { p->i = st + 2; r = vr(VPI); }
        else if (len >= 3 && !strncmp(word, "inf", 3) && (len == 3 || !strcmp(word, "infinity"))) { p->i = st + len; r = num(INFINITY); }
        else if (len == 2 && !strcmp(word, "oo")) { p->i = st + 2; r = num(INFINITY); }
        else if (len == 1 && word[0] == 'e') { p->i = st + 1; r = vr(VE); }
        else if (len == 1) { p->i = st + 1; r = vr(word[0]); }
        else if (len <= 3) { int ok = 1; for (int k = 0; k < len; k++) if (!strchr("xyzabcnmtuvwkh", word[k])) ok = 0;
            if (!ok) { p->err = 1; r = num(0); } else { p->i = st + len; Node *a[3]; for (int k = 0; k < len; k++) a[k] = vr(word[k]); r = nn(N_MUL, len, a); } }
        else { p->err = 1; r = num(0); }
    } else { p->err = 1; r = num(0); }
    while (!p->err && p->s[p->i] == '!') { p->i++; if (r->t == N_NUM && r->v >= 0 && r->v <= 170 && is_intv(r->v)) r = num(round(tgamma(r->v + 1))); else p->err = 1; }
    p->depth--; return r;
}
static Node *p_pow(Par *p) {
    Node *b = p_atom(p); p_ws(p);
    if (!p->err && p->s[p->i] == '^') { p->i++; p_ws(p); Node *x = p_unary(p);
        if (b->t == N_VAR && b->var == VE && x->t == N_NUM && p->s[p->i] != ' ' && (isalpha((unsigned char)p->s[p->i]) || p->s[p->i] == '(') && p->s[p->i - 1] != ')') { Node *y = p_pow(p); x = mul2(x, y); }  /* e^2x means e^(2x) */
        return pw(b, x); }
    return b;
}
static Node *p_unary(Par *p) {
    p_ws(p); if (p->err || ++p->depth > 60) { p->err = 1; return num(0); }
    Node *r; if (p->s[p->i] == '-') { p->i++; r = neg(p_unary(p)); } else if (p->s[p->i] == '+') { p->i++; r = p_unary(p); } else r = p_pow(p);
    p->depth--; return r;
}
static Node *p_term(Par *p) {
    Node *l = p_unary(p);
    for (;;) { p_ws(p); if (p->err) return l; char c = p->s[p->i];
        if (c == '*') { p->i++; l = mul2(l, p_unary(p)); }
        else if (c == '/') { p->i++; l = div2(l, p_unary(p)); }
        else if (p_atom_start(p)) { l = mul2(l, p_pow(p)); }
        else return l; }
}
static Node *p_expr(Par *p) {
    p_ws(p); Node *l = p_term(p);
    for (;;) { p_ws(p); if (p->err) return l; char c = p->s[p->i];
        if (c == '+') { p->i++; l = add2(l, p_term(p)); } else if (c == '-') { p->i++; l = sub2(l, p_term(p)); } else return l; }
}
/* UTF-8 maths symbols and unicode digits -> ASCII, lower-case. Returns malloc'd. */
static char *math_norm(const char *s) {
    static const struct { const char *u, *a; } R[] = {{"\xc3\x97", "*"}, {"\xc2\xb7", "*"}, {"\xc3\xb7", "/"}, {"\xe2\x88\x92", "-"}, {"\xe2\x80\x93", "-"}, {"\xe2\x80\x94", "-"}, {"\xcf\x80", "pi"}, {"\xe2\x88\x9a", "sqrt"},
        {"\xc2\xb2", "^2"}, {"\xc2\xb3", "^3"}, {"\xe2\x81\xb4", "^4"}, {"\xe2\x88\x9e", "inf"}, {"\xe2\x86\x92", "->"}, {"\xe2\x80\x99", "'"}, {"\xe2\x80\x98", "'"}, {"\xe2\x88\x82", "d"}, {"\xe2\x88\xab", " integral "}, {"\xe2\x89\xa0", "!="}};
    Sb o; sb_init(&o);
    for (const char *p = s; *p;) { int hit = 0; for (int i = 0; i < RG_ARRLEN(R) && !hit; i++) { size_t l = strlen(R[i].u); if (!strncmp(p, R[i].u, l)) { sb_add(&o, R[i].a); p += l; hit = 1; } }
        if (hit) continue; if (!strncmp(p, "**", 2)) { sb_addc(&o, '^'); p += 2; continue; } sb_addc(&o, (char)tolower((unsigned char)*p)); p++; }
    return o.s;
}
static Node *parse_expr_str(const char *s, int log10mode) {   /* NULL on error; result simplified */
    char *t = math_norm(s); Par p = {t, 0, 0, 0, log10mode}; Node *r = p_expr(&p); p_ws(&p);
    int ok = !p.err && p.s[p.i] == 0; free(t); return ok ? simp(r) : NULL;
}

/* ---------- differentiation ---------- */
static Node *diff(Node *e, char v) {
    switch (e->t) {
    case N_NUM: return num(0);
    case N_VAR: return num(e->var == v ? 1 : 0);
    case N_ADD: { Node **a = (Node **)cas_alloc(sizeof(Node *) * (size_t)e->n); for (int i = 0; i < e->n; i++) a[i] = diff(e->c[i], v); return nn(N_ADD, e->n, a); }
    case N_MUL: { Node **t = (Node **)cas_alloc(sizeof(Node *) * (size_t)e->n);
        for (int i = 0; i < e->n; i++) { if (!has_var(e->c[i], v)) { t[i] = num(0); continue; } Node **a = (Node **)cas_alloc(sizeof(Node *) * (size_t)e->n); for (int j = 0; j < e->n; j++) a[j] = i == j ? diff(e->c[j], v) : e->c[j]; t[i] = nn(N_MUL, e->n, a); }
        return nn(N_ADD, e->n, t); }
    case N_POW: { Node *b = e->c[0], *x = e->c[1]; int hb = has_var(b, v), hx = has_var(x, v);
        if (!hx) return mul2(mul2(x, pw(b, sub2(x, num(1)))), diff(b, v));
        if (!hb) return mul2(mul2(e, fn1(F_LN, b)), diff(x, v));
        return mul2(e, add2(mul2(diff(x, v), fn1(F_LN, b)), div2(mul2(x, diff(b, v)), b))); }
    case N_FN: { Node *u = e->c[0], *d; Node *du = diff(u, v);
        switch (e->f) {
        case F_SIN: d = fn1(F_COS, u); break; case F_COS: d = neg(fn1(F_SIN, u)); break; case F_TAN: d = pw(fn1(F_SEC, u), num(2)); break;
        case F_SEC: d = mul2(fn1(F_SEC, u), fn1(F_TAN, u)); break; case F_CSC: d = neg(mul2(fn1(F_CSC, u), fn1(F_COT, u))); break; case F_COT: d = neg(pw(fn1(F_CSC, u), num(2))); break;
        case F_ASIN: d = pw(sub2(num(1), pw(u, num(2))), num(-0.5)); break; case F_ACOS: d = neg(pw(sub2(num(1), pw(u, num(2))), num(-0.5))); break;
        case F_ATAN: d = pw(add2(num(1), pw(u, num(2))), num(-1)); break; case F_SINH: d = fn1(F_COSH, u); break; case F_COSH: d = fn1(F_SINH, u); break;
        case F_TANH: d = pw(fn1(F_COSH, u), num(-2)); break; case F_EXP: d = e; break; case F_LN: d = pw(u, num(-1)); break; case F_ABS: d = mul2(u, pw(e, num(-1))); break;
        default: d = num(0); }
        return mul2(d, du); }
    }
    return num(0);
}
static Node *sdiff(Node *e, char v, int order) { Node *r = e; for (int i = 0; i < order; i++) r = simp(diff(r, v)); return simp(r); }

/* ---------- expansion ---------- */
static Node *expand(Node *e) {
    switch (e->t) {
    case N_NUM: case N_VAR: return e;
    case N_FN: return simp_fn(e->f, expand(e->c[0]));
    case N_ADD: { Node **a = (Node **)cas_alloc(sizeof(Node *) * (size_t)e->n); for (int i = 0; i < e->n; i++) a[i] = expand(e->c[i]); return simp_add(a, e->n); }
    case N_MUL: { Node *acc = expand(e->c[0]);
        for (int i = 1; i < e->n; i++) { Node *r = expand(e->c[i]); Node **ta = acc->t == N_ADD ? acc->c : &acc; int na = acc->t == N_ADD ? acc->n : 1; Node **tb = r->t == N_ADD ? r->c : &r; int nb = r->t == N_ADD ? r->n : 1;
            Node **o = (Node **)cas_alloc(sizeof(Node *) * (size_t)(na * nb)); for (int a = 0; a < na; a++) for (int b = 0; b < nb; b++) o[a * nb + b] = simp_mul2(ta[a], tb[b]); acc = simp_add(o, na * nb); }
        return acc; }
    case N_POW: { Node *b = expand(e->c[0]), *x = e->c[1];
        if (b->t == N_ADD && x->t == N_NUM && is_intv(x->v) && x->v >= 2 && x->v <= 16) { Node *acc = b; for (int i = 1; i < (int)x->v; i++) acc = expand(mul2(acc, b)); return acc; }
        return simp_pow(b, x); }
    }
    return e;
}
#endif