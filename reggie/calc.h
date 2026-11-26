/* Calculus + algebra layer on top of cas.h: polynomials, tidy fractions, integration (power rule, linear/u-substitution,
 * by parts, trig powers, partial fractions), definite/improper integrals, limits, equation solving, numeric helpers.
 * Every antiderivative is checked numerically against its integrand before it is shown. */
#ifndef RG_CALC_H
#define RG_CALC_H
#include "cas.h"

/* ---------- polynomials with numeric coefficients ---------- */
#define PMAX 40
typedef struct { double c[PMAX]; int d; } Poly;
static double p_scale(const Poly *p) { double m = 0; for (int i = 0; i <= p->d; i++) if (fabs(p->c[i]) > m) m = fabs(p->c[i]); return m; }
static void p_trim(Poly *p) { double s = p_scale(p); while (p->d > 0 && fabs(p->c[p->d]) <= 1e-11 * s) p->d--; if (p->d == 0 && fabs(p->c[0]) < 1e-13) p->c[0] = 0; }
static void p_zero(Poly *p) { memset(p, 0, sizeof *p); }
static int p_add(Poly *o, const Poly *a, const Poly *b) { Poly t; p_zero(&t); t.d = a->d > b->d ? a->d : b->d; for (int i = 0; i <= t.d; i++) t.c[i] = (i <= a->d ? a->c[i] : 0) + (i <= b->d ? b->c[i] : 0); p_trim(&t); *o = t; return 1; }
static int p_mul(Poly *o, const Poly *a, const Poly *b) {
    if (a->d + b->d >= PMAX) return 0; Poly t; p_zero(&t); t.d = a->d + b->d;
    for (int i = 0; i <= a->d; i++) for (int j = 0; j <= b->d; j++) t.c[i + j] += a->c[i] * b->c[j]; p_trim(&t); *o = t; return 1;
}
static int p_from(const Node *e, char v, Poly *o) {
    p_zero(o);
    switch (e->t) {
    case N_NUM: o->c[0] = e->v; return 1;
    case N_VAR: if (e->var != v) return 0; o->d = 1; o->c[1] = 1; return 1;
    case N_ADD: { Poly acc, t; p_zero(&acc); for (int i = 0; i < e->n; i++) { if (!p_from(e->c[i], v, &t)) return 0; p_add(&acc, &acc, &t); } *o = acc; return 1; }
    case N_MUL: { Poly acc, t; p_zero(&acc); acc.c[0] = 1; for (int i = 0; i < e->n; i++) { if (!p_from(e->c[i], v, &t) || !p_mul(&acc, &acc, &t)) return 0; } *o = acc; return 1; }
    case N_POW: { if (e->c[1]->t != N_NUM || !is_intv(e->c[1]->v) || e->c[1]->v < 0 || e->c[1]->v > 30) return 0; Poly b, acc; if (!p_from(e->c[0], v, &b)) return 0;
        p_zero(&acc); acc.c[0] = 1; for (int i = 0; i < (int)e->c[1]->v; i++) if (!p_mul(&acc, &acc, &b)) return 0; *o = acc; return 1; }
    default: return 0;
    }
}
static Node *p_node(const Poly *p, char v) {
    Node **t = (Node **)cas_alloc(sizeof(Node *) * (size_t)(p->d + 2)); int n = 0;
    for (int i = 0; i <= p->d; i++) if (fabs(p->c[i]) > 1e-13) t[n++] = simp_mul2(num(p->c[i]), simp_pow(vr(v), num(i)));
    if (!n) return num(0); return simp_add(t, n);
}
static double p_eval(const Poly *p, double x) { double r = 0; for (int i = p->d; i >= 0; i--) r = r * x + p->c[i]; return r; }
static int p_divmod(const Poly *a, const Poly *b, Poly *q, Poly *r) {
    if (b->d == 0 && fabs(b->c[0]) < 1e-14) return 0; Poly rr = *a; p_zero(q);
    if (a->d < b->d) { *r = *a; return 1; }
    q->d = a->d - b->d;
    for (int i = a->d; i >= b->d; i--) { double f = rr.c[i] / b->c[b->d]; q->c[i - b->d] = f; for (int j = 0; j <= b->d; j++) rr.c[i - b->d + j] -= f * b->c[j]; rr.c[i] = 0; }
    rr.d = b->d > 0 ? b->d - 1 : 0; p_trim(&rr); p_trim(q); *r = rr; return 1;
}
static int p_is_zero(const Poly *p) { return p_scale(p) < 1e-9; }

/* ---------- tidy: combine a sum of fractions over one denominator and cancel what cancels ---------- */
static Node *together(Node *e, char v) {
    e = simp(e); if (e->t != N_ADD) return e;
    Node *bases[12]; double mx[12]; int nb = 0;
    for (int i = 0; i < e->n; i++) { const Node *t = e->c[i]; int nf = t->t == N_MUL ? t->n : 1;
        for (int j = 0; j < nf; j++) { const Node *f = t->t == N_MUL ? t->c[j] : t; if (f->t == N_POW && f->c[1]->t == N_NUM && f->c[1]->v < 0) {
            if (!is_intv(f->c[1]->v) || (f->c[0]->t != N_ADD && f->c[0]->t != N_VAR)) return e;
            int k = -1; for (int z = 0; z < nb; z++) if (!ncmp(bases[z], f->c[0])) k = z;
            if (k < 0) { if (nb >= 12) return e; bases[nb] = f->c[0]; mx[nb] = -f->c[1]->v; nb++; } else if (-f->c[1]->v > mx[k]) mx[k] = -f->c[1]->v; } } }
    if (!nb) return e;
    Node **ds = (Node **)cas_alloc(sizeof(Node *) * (size_t)nb); for (int z = 0; z < nb; z++) ds[z] = pw(bases[z], num(mx[z])); Node *D = nn(N_MUL, nb, ds);
    Node **ts = (Node **)cas_alloc(sizeof(Node *) * (size_t)e->n); for (int i = 0; i < e->n; i++) ts[i] = simp_mul2(e->c[i], D);
    Node *N = expand(simp_add(ts, e->n));
    for (int z = 0; z < nb; z++) { Poly pn, pb, q, r; if (!has_var(bases[z], v)) continue;
        while (mx[z] > 0 && p_from(N, v, &pn) && p_from(bases[z], v, &pb) && pb.d >= 1 && p_divmod(&pn, &pb, &q, &r) && p_is_zero(&r)) { N = p_node(&q, v); mx[z] -= 1; } }
    Node **o = (Node **)cas_alloc(sizeof(Node *) * (size_t)(nb + 1)); int no = 0; o[no++] = N;
    for (int z = 0; z < nb; z++) if (mx[z] > 0) o[no++] = pw(bases[z], num(-mx[z]));
    return simp_mul(o, no);
}
static Node *tidy(Node *e, char v) { e = simp(e); if (e->t == N_ADD || e->t == N_MUL) { Node *t = together(e, v); return t; } return e; }

/* ---------- numeric helpers ---------- */
static int recognize(double v, Sb *o, double tol) {
    if (!isfinite(v)) return 0; if (fabs(v) < 1e-12) { sb_add(o, "0"); return 1; }
    static const struct { const char *n; double b; } B[] = {{"", 1}, {"pi", M_PI}, {"pi^2", M_PI * M_PI}, {"sqrt(pi)", 1.7724538509055159}, {"e", M_E}, {"1/e", 1 / M_E}, {"ln(2)", M_LN2}, {"ln(3)", 1.0986122886681098},
        {"sqrt(2)", M_SQRT2}, {"sqrt(3)", 1.7320508075688772}, {"sqrt(5)", 2.23606797749979}, {"pi*sqrt(3)", M_PI * 1.7320508075688772}, {"pi*sqrt(2)", M_PI * M_SQRT2}, {"e^2", M_E * M_E}, {"e^(-2)", 1 / (M_E * M_E)}};
    for (int i = 0; i < RG_ARRLEN(B); i++) { double r = v / B[i].b; for (long long d = 1; d <= 120; d++) { double x = r * (double)d, p = floor(x + 0.5);
        if (fabs(p) >= 1 && fabs(p) <= 2000 && fabs(x - p) <= tol * fabs(x)) { long long P = (long long)p, g = d; long long a = llabs(P), b = g; while (b) { long long t = a % b; a = b; b = t; } if (a > 1) continue; (void)g;
            if (!*B[i].n) { if (d == 1) sb_addf(o, "%lld", P); else sb_addf(o, "%lld/%lld", P, d); }
            else { if (P < 0) sb_addc(o, '-'); long long AP = llabs(P); if (AP != 1) sb_addf(o, "%lld", AP); const char *nm = B[i].n; if (AP != 1 && isalpha((unsigned char)nm[0])) sb_addc(o, ' ');
                if (d == 1) sb_add(o, nm); else { if (AP == 1) { sb_addf(o, "%s/%lld", nm, d); } else sb_addf(o, "%s/%lld", nm, d); } }
            return 1; } } }
    return 0;
}
static void fmt_val(Sb *o, double v) { char b[48]; if (isnan(v)) snprintf(b, sizeof b, "undefined"); else if (isinf(v)) snprintf(b, sizeof b, v < 0 ? "-infinity" : "infinity"); else snprintf(b, sizeof b, "%.10g", v); sb_add(o, b); }

/* adaptive Gauss-Kronrod (G7/K15) */
static void gk15(const Node *f, char v, double a, double b, double *I, double *E) {
    static const double xgk[8] = {0.991455371120812639206854697526329, 0.949107912342758524526189684047851, 0.864864423359769072789712788640926, 0.741531185599394439863864773280788,
        0.586087235467691130294144838258730, 0.405845151377397166906606412076961, 0.207784955007898467600689403773245, 0.0};
    static const double wgk[8] = {0.022935322010529224963732008058970, 0.063092092629978553290700663189204, 0.104790010322250183839876322541518, 0.140653259715525918745189590510238,
        0.169004726639267902826583426598550, 0.190350578064785409913256402421014, 0.204432940075298892414161999234649, 0.209482141084727828012999174891714};
    static const double wg[4] = {0.129484966168869693270611432679082, 0.279705391489276667901467771423780, 0.381830050505118944950369775488975, 0.417959183673469387755102040816327};
    double c = 0.5 * (a + b), h = 0.5 * (b - a), fc = eval1(f, v, c), rk = fc * wgk[7], rg = fc * wg[3];
    for (int j = 0; j < 7; j++) { double dx = h * xgk[j], f1 = eval1(f, v, c - dx), f2 = eval1(f, v, c + dx); rk += wgk[j] * (f1 + f2); if (j % 2 == 1) rg += wg[j / 2] * (f1 + f2); }
    *I = rk * h; *E = fabs((rk - rg) * h);
}
static double adapt_gk(const Node *f, char v, double a, double b, double tol, int depth, int *bad) {
    double I, E; gk15(f, v, a, b, &I, &E); if (!isfinite(I)) { *bad = 1; return 0; }
    if (E <= tol * 1 + 1e-13 * fabs(I) || depth <= 0) { if (E > 1e-5 * (fabs(I) + 1e-3) && depth <= 0) *bad = 1; return I; }
    double m = 0.5 * (a + b); return adapt_gk(f, v, a, m, tol / 1.7, depth - 1, bad) + adapt_gk(f, v, m, b, tol / 1.7, depth - 1, bad);
}
static double num_integral(const Node *f, char v, double a, double b, int *bad) {   /* handles +-infinity ends by substitution */
    *bad = 0; if (a == b) return 0; if (a > b) return -num_integral(f, v, b, a, bad);
    const char T = 't'; Node *g;
    if (isinf(a) && isinf(b)) { Node *t = vr(T); Node *den = sub2(num(1), pw(t, num(2))); Node *x = div2(t, den); Node *jac = div2(add2(num(1), pw(t, num(2))), pw(den, num(2)));
        g = simp(mul2(subst_var((Node *)f, v, x), jac)); return adapt_gk(g, T, -1, 1, 1e-10, 40, bad); }
    if (isinf(b)) { Node *t = vr(T); Node *x = add2(num(a), div2(t, sub2(num(1), t))); Node *jac = pw(sub2(num(1), t), num(-2)); g = simp(mul2(subst_var((Node *)f, v, x), jac)); return adapt_gk(g, T, 0, 1, 1e-10, 40, bad); }
    if (isinf(a)) { Node *t = vr(T); Node *x = sub2(num(b), div2(t, sub2(num(1), t))); Node *jac = pw(sub2(num(1), t), num(-2)); g = simp(mul2(subst_var((Node *)f, v, x), jac)); return adapt_gk(g, T, 0, 1, 1e-10, 40, bad); }
    return adapt_gk(f, v, a, b, 1e-11, 40, bad);
}

/* ---------- antiderivatives ---------- */
static const char *g_method = "";
static int lin_coef(Node *arg, char v, double *k, Node **b0) {
    Node *d = sdiff(arg, v, 1); if (d->t != N_NUM || fabs(d->v) < 1e-14) return 0; *k = d->v; *b0 = simp(subst_var(arg, v, num(0))); return 1;
}
static Node *trig_pow_int(int kind, int n, Node *u) {   /* integral of kind(u)^n du, in terms of u */
    Node *K = fn1(kind, u);
    if (n == 0) return u;
    switch (kind) {
    case F_SIN: if (n == 1) return neg(fn1(F_COS, u)); { Node *r = trig_pow_int(kind, n - 2, u); return add2(neg(div2(mul2(pw(K, num(n - 1)), fn1(F_COS, u)), num(n))), mul2(num((n - 1.0) / n), r)); }
    case F_COS: if (n == 1) return fn1(F_SIN, u); { Node *r = trig_pow_int(kind, n - 2, u); return add2(div2(mul2(pw(K, num(n - 1)), fn1(F_SIN, u)), num(n)), mul2(num((n - 1.0) / n), r)); }
    case F_TAN: if (n == 1) return neg(fn1(F_LN, fn1(F_ABS, fn1(F_COS, u)))); { Node *r = trig_pow_int(kind, n - 2, u); return sub2(div2(pw(K, num(n - 1)), num(n - 1)), r); }
    case F_COT: if (n == 1) return fn1(F_LN, fn1(F_ABS, fn1(F_SIN, u))); { Node *r = trig_pow_int(kind, n - 2, u); return sub2(neg(div2(pw(K, num(n - 1)), num(n - 1))), r); }
    case F_SEC: if (n == 1) return fn1(F_LN, fn1(F_ABS, add2(K, fn1(F_TAN, u)))); if (n == 2) return fn1(F_TAN, u); { Node *r = trig_pow_int(kind, n - 2, u); return add2(div2(mul2(pw(K, num(n - 2)), fn1(F_TAN, u)), num(n - 1)), mul2(num((n - 2.0) / (n - 1)), r)); }
    case F_CSC: if (n == 1) return neg(fn1(F_LN, fn1(F_ABS, add2(K, fn1(F_COT, u))))); if (n == 2) return neg(fn1(F_COT, u)); { Node *r = trig_pow_int(kind, n - 2, u); return add2(neg(div2(mul2(pw(K, num(n - 2)), fn1(F_COT, u)), num(n - 1))), mul2(num((n - 2.0) / (n - 1)), r)); }
    }
    return NULL;
}
static int inv_kind(int f) { switch (f) { case F_SIN: return F_CSC; case F_COS: return F_SEC; case F_TAN: return F_COT; case F_COT: return F_TAN; case F_SEC: return F_COS; case F_CSC: return F_SIN; default: return -1; } }
static Node *integ(Node *f, char v, int d);

static Node *integ_basic(Node *f, char v) {
    double k; Node *b0;
    if (f->t == N_VAR && f->var == v) { g_method = "power rule"; return div2(pw(f, num(2)), num(2)); }
    if (f->t == N_POW) { Node *b = f->c[0], *x = f->c[1];
        if (x->t == N_NUM && !has_var(x, v)) {
            if (lin_coef(b, v, &k, &b0)) { g_method = "power rule"; if (fabs(x->v + 1) < 1e-12) return div2(fn1(F_LN, fn1(F_ABS, b)), num(k)); return div2(pw(b, num(x->v + 1)), num((x->v + 1) * k)); }
            if (b->t == N_FN && is_intv(x->v) && fabs(x->v) >= 1 && fabs(x->v) <= 12 && lin_coef(b->c[0], v, &k, &b0)) {
                int n = (int)x->v, kind = b->f; if (n < 0) { kind = inv_kind(kind); n = -n; }
                if (kind >= F_SIN && kind <= F_COT) { Node *r = trig_pow_int(kind, n, b->c[0]); if (r) { g_method = "trig power reduction"; return div2(r, num(k)); } } }
        }
        if (!has_var(b, v) && has_var(x, v) && lin_coef(x, v, &k, &b0) && b->t == N_NUM && b->v > 0) { g_method = "exponential rule"; return div2(f, num(k * log(b->v))); }
        return NULL; }
    if (f->t == N_FN && lin_coef(f->c[0], v, &k, &b0)) { Node *u = f->c[0], *r = NULL; g_method = "standard integral";
        switch (f->f) {
        case F_SIN: r = neg(fn1(F_COS, u)); break; case F_COS: r = fn1(F_SIN, u); break; case F_EXP: r = f; break; case F_SINH: r = fn1(F_COSH, u); break; case F_COSH: r = fn1(F_SINH, u); break;
        case F_TAN: case F_COT: case F_SEC: case F_CSC: r = trig_pow_int(f->f, 1, u); break;
        case F_TANH: r = fn1(F_LN, fn1(F_COSH, u)); break;
        case F_LN: r = sub2(mul2(u, f), u); break;
        case F_ASIN: r = add2(mul2(u, f), pw(sub2(num(1), pw(u, num(2))), num(0.5))); break;
        case F_ACOS: r = sub2(mul2(u, f), pw(sub2(num(1), pw(u, num(2))), num(0.5))); break;
        case F_ATAN: r = sub2(mul2(u, f), div2(fn1(F_LN, add2(num(1), pw(u, num(2)))), num(2))); break;
        case F_ABS: r = div2(mul2(u, f), num(2)); break; default: return NULL; }
        return div2(r, num(k)); }
    return NULL;
}

static int is_algebraic(const Node *f, char v) { return (f->t == N_VAR && f->var == v) || (f->t == N_POW && f->c[0]->t == N_VAR && f->c[0]->var == v && f->c[1]->t == N_NUM && is_intv(f->c[1]->v) && f->c[1]->v >= 0); }
static int parts_rank(const Node *f, char v) { if (f->t == N_FN && (f->f == F_LN || f->f == F_ASIN || f->f == F_ACOS || f->f == F_ATAN)) return 0; if (is_algebraic(f, v)) return 1; if (f->t == N_FN) return f->f == F_EXP ? 3 : 2; if (f->t == N_POW && f->c[1]->t == N_NUM && is_intv(f->c[1]->v) && f->c[1]->v < 0) return 4; return 3; }

/* rational functions N/D with numeric coefficients: division, partial fractions over rational roots, quadratic remainder */
static int rat_roots(Poly *D, double *rt, int *mu, int *nr) {   /* strips rational roots of D (in place), returns 1 */
    *nr = 0; long long den = 1;
    for (int i = 0; i <= D->d; i++) { long long p, q; if (!as_rat(D->c[i], &p, &q)) return 0; long long a = den, b = q; while (b) { long long t = a % b; a = b; b = t; } den = den / a * q; if (den > 1000000) return 0; }
    long long ai[PMAX]; for (int i = 0; i <= D->d; i++) ai[i] = (long long)floor(D->c[i] * (double)den + 0.5);
    int deg = D->d; int lo = 0; while (lo <= deg && ai[lo] == 0) lo++;
    if (lo > 0) { rt[*nr] = 0; mu[*nr] = lo; (*nr)++; }
    long long a0 = llabs(ai[lo]), an = llabs(ai[deg]); if (a0 == 0 || an == 0) return 0;
    long long dp[400], dq[400]; int np = 0, nq = 0; for (long long d = 1; d <= a0 && d <= 100000 && np < 400; d++) if (a0 % d == 0) dp[np++] = d; for (long long d = 1; d <= an && d <= 100000 && nq < 400; d++) if (an % d == 0) dq[nq++] = d;
    Poly cur; p_zero(&cur); cur.d = deg - lo; for (int i = lo; i <= deg; i++) cur.c[i - lo] = (double)ai[i];
    int found = 1; while (found && cur.d >= 1) { found = 0;
        for (int i = 0; i < np && !found; i++) for (int j = 0; j < nq && !found; j++) for (int sg = -1; sg <= 1; sg += 2) { double r = sg * (double)dp[i] / (double)dq[j]; if (fabs(p_eval(&cur, r)) < 1e-7 * (p_scale(&cur) + 1)) {
            int m = 0; Poly lin; p_zero(&lin); lin.d = 1; lin.c[1] = 1; lin.c[0] = -r; Poly q2, rm;
            while (cur.d >= 1 && p_divmod(&cur, &lin, &q2, &rm) && p_is_zero(&rm)) { cur = q2; m++; }
            rt[*nr] = r; mu[*nr] = m; (*nr)++; found = 1; break; } } }
    *D = cur; return 1;
}
static Node *integ_rational(Node *f, char v) {
    Poly N, Dp; p_zero(&Dp); Dp.c[0] = 1; Node **nf = (Node **)cas_alloc(sizeof(Node *) * (size_t)(f->n + 1)); int nnf = 0; int hasden = 0;
    if (f->t == N_POW && f->c[1]->t == N_NUM && is_intv(f->c[1]->v) && f->c[1]->v < 0) { Poly b; if (!p_from(f->c[0], v, &b)) return NULL; for (int i = 0; i < (int)(-f->c[1]->v); i++) if (!p_mul(&Dp, &Dp, &b)) return NULL; hasden = 1; p_zero(&N); N.c[0] = 1; }
    else if (f->t == N_MUL) { for (int i = 0; i < f->n; i++) { const Node *g = f->c[i];
            if (g->t == N_POW && g->c[1]->t == N_NUM && is_intv(g->c[1]->v) && g->c[1]->v < 0) { Poly b; if (!p_from(g->c[0], v, &b)) return NULL; for (int j = 0; j < (int)(-g->c[1]->v); j++) if (!p_mul(&Dp, &Dp, &b)) return NULL; hasden = 1; }
            else nf[nnf++] = f->c[i]; }
        if (!hasden) return NULL; Node *nn_ = nnf ? simp_mul(nf, nnf) : num(1); if (!p_from(expand(nn_), v, &N)) return NULL; }
    else return NULL;
    if (Dp.d < 1) return NULL;
    Node *res = num(0); Poly Q, R; if (!p_divmod(&N, &Dp, &Q, &R)) return NULL;
    if (N.d >= Dp.d) { Node *qi = integ(p_node(&Q, v), v, 3); if (!qi) return NULL; res = qi; } else R = N;
    if (p_is_zero(&R)) return res;
    double rt[PMAX]; int mu[PMAX], nr; Poly rest = Dp; if (!rat_roots(&rest, rt, mu, &nr)) return NULL;
    double lead = Dp.c[Dp.d]; (void)lead;
    int degrest = rest.d; if (degrest != 0 && degrest != 2) return NULL;
    if (degrest == 2) { double disc = rest.c[1] * rest.c[1] - 4 * rest.c[2] * rest.c[0]; if (disc >= 0 && nr == 0) { /* split over real quadratic roots irrational: still fine through the log formula */ } }
    /* unknowns: for each rational root r_i and j=1..m_i: A_ij / (x-r_i)^j ; for the quadratic: (Bx + C)/rest */
    int nu = 0; for (int i = 0; i < nr; i++) nu += mu[i]; if (degrest == 2) nu += 2; if (nu != Dp.d || nu > 12) return NULL;
    static double M[13][14]; memset(M, 0, sizeof M); int col = 0;
    Poly lead_p; p_zero(&lead_p); lead_p.c[0] = 1;   /* Dp = k * prod (x-r)^m * rest ; fold k into 'rest' scale: use monic factors and k separately */
    double kk = Dp.c[Dp.d]; if (degrest == 2) kk /= rest.c[2]; if (nr == 0 && degrest == 0) kk = Dp.c[Dp.d];
    for (int i = 0; i < nr; i++) for (int j = 1; j <= mu[i]; j++) { Poly t; p_zero(&t); t.c[0] = 1;   /* prod over all factors except (x-r_i)^j */
        for (int a = 0; a < nr; a++) { int pow_ = a == i ? mu[a] - j : mu[a]; Poly lin; p_zero(&lin); lin.d = 1; lin.c[1] = 1; lin.c[0] = -rt[a]; for (int z = 0; z < pow_; z++) p_mul(&t, &t, &lin); }
        if (degrest == 2) p_mul(&t, &t, &rest); for (int r = 0; r <= t.d; r++) M[r][col] = t.c[r] * kk; col++; }
    if (degrest == 2) { Poly t; p_zero(&t); t.c[0] = 1; for (int a = 0; a < nr; a++) { Poly lin; p_zero(&lin); lin.d = 1; lin.c[1] = 1; lin.c[0] = -rt[a]; for (int z = 0; z < mu[a]; z++) p_mul(&t, &t, &lin); }
        for (int r = 0; r <= t.d; r++) { M[r + 1][col] = t.c[r] * kk; M[r][col + 1] = t.c[r] * kk; } col += 2; }
    for (int r = 0; r < nu; r++) M[r][nu] = r <= R.d ? R.c[r] : 0;
    for (int c = 0; c < nu; c++) { int piv = c; for (int r = c + 1; r < nu; r++) if (fabs(M[r][c]) > fabs(M[piv][c])) piv = r; if (fabs(M[piv][c]) < 1e-12) return NULL;
        for (int z = 0; z <= nu; z++) { double t = M[c][z]; M[c][z] = M[piv][z]; M[piv][z] = t; } for (int r = 0; r < nu; r++) if (r != c) { double f2 = M[r][c] / M[c][c]; for (int z = c; z <= nu; z++) M[r][z] -= f2 * M[c][z]; } }
    double A[13]; for (int c = 0; c < nu; c++) A[c] = M[c][nu] / M[c][c];
    int ci = 0; Node *x = vr(v);
    for (int i = 0; i < nr; i++) for (int j = 1; j <= mu[i]; j++) { double a = A[ci++]; if (fabs(a) < 1e-12) continue; Node *base = simp(sub2(x, num(rt[i])));
        if (j == 1) res = add2(res, mul2(num(a), fn1(F_LN, fn1(F_ABS, base)))); else res = add2(res, mul2(num(a / (1.0 - j)), pw(base, num(1 - j)))); }
    if (degrest == 2) { double B = A[ci], C = A[ci + 1], a2 = rest.c[2], b2 = rest.c[1], c2 = rest.c[0]; Node *quad = p_node(&rest, v);
        double r1 = C - B * b2 / (2 * a2), disc = b2 * b2 - 4 * a2 * c2;
        if (fabs(B) > 1e-12) res = add2(res, mul2(num(B / (2 * a2)), fn1(F_LN, fn1(F_ABS, quad))));
        if (fabs(r1) > 1e-12) { Node *lin = simp(add2(mul2(num(2 * a2), x), num(b2)));
            if (disc < -1e-12) { Node *s = simp(pw(num(-disc), num(0.5))); res = add2(res, mul2(num(r1 * 2), div2(fn1(F_ATAN, div2(lin, s)), s))); }
            else if (disc > 1e-12) { Node *s = simp(pw(num(disc), num(0.5))); res = add2(res, mul2(num(r1), div2(fn1(F_LN, fn1(F_ABS, div2(sub2(lin, s), add2(lin, s)))), s))); }
            else res = add2(res, mul2(num(-2 * r1), pw(lin, num(-1)))); } }
    g_method = "partial fractions"; return res;
}

static int check_antideriv(Node *F, Node *f, char v) {
    Node *dF = sdiff(F, v, 1); int good = 0, tested = 0; static const double X[] = {0.37, 1.31, 2.17, -0.83, 0.73, 3.9, -2.3, 0.11, 5.1, -1.6};
    for (int i = 0; i < 10; i++) { double a = eval1(f, v, X[i]), b = eval1(dF, v, X[i]); if (!isfinite(a) || !isfinite(b)) continue; tested++; if (fabs(a - b) <= 1e-6 * (1 + fabs(a))) good++; else return 0; }
    return tested >= 2 && good == tested;
}

static void gather_subs(Node *e, Node *f, char v, Node **cand, int *n, int max) {
    if (e != f && e->t != N_NUM && e->t != N_VAR && has_var(e, v) && *n < max) { int dup = 0; for (int i = 0; i < *n; i++) if (!ncmp(cand[i], e)) dup = 1; if (!dup) cand[(*n)++] = e; }
    for (int i = 0; i < e->n; i++) gather_subs(e->c[i], f, v, cand, n, max);
}
static Node *integ_usub(Node *f, char v, int d) {
    Node *cand[24]; int nc = 0; gather_subs(f, f, v, cand, &nc, 24);
    for (int i = 0; i < nc; i++) { Node *S = cand[i], *du = sdiff(S, v, 1); if (is_numv(du, 0)) continue;
        Node *q = simp(mul2(f, pw(du, num(-1)))); Node *qs = subst(q, S, vr(VDUM)); if (has_var(qs, v)) continue;
        Node *R = integ(qs, VDUM, d + 1); if (!R) continue; R = simp(subst(R, vr(VDUM), S)); if (has_var(R, VDUM)) continue; g_method = "u-substitution"; return R; }
    return NULL;
}
static Node *integ_parts(Node *f, char v, int d) {
    if (f->t != N_MUL || d > 6) return NULL;
    int order[16], n = f->n < 16 ? f->n : 16; for (int i = 0; i < n; i++) order[i] = i;
    for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) if (parts_rank(f->c[order[j]], v) < parts_rank(f->c[order[i]], v)) { int t = order[i]; order[i] = order[j]; order[j] = t; }
    for (int oi = 0; oi < n; oi++) { int ui = order[oi]; Node *u = f->c[ui]; Node **rest = (Node **)cas_alloc(sizeof(Node *) * (size_t)f->n); int nr = 0; for (int j = 0; j < f->n; j++) if (j != ui) rest[nr++] = f->c[j];
        Node *dv = nr == 1 ? rest[0] : simp_mul(rest, nr); Node *vv = integ(dv, v, d + 1); if (!vv) continue; Node *du = sdiff(u, v, 1);
        Node *w = integ(simp(mul2(vv, du)), v, d + 1); if (!w) continue; g_method = "integration by parts"; return simp(sub2(mul2(u, vv), w)); }
    return NULL;
}
static Node *integ_expsin(Node *f, char v) {   /* e^(ax+b) * sin/cos(cx+d) */
    if (f->t != N_MUL || f->n != 2) return NULL; Node *E = NULL, *T = NULL; for (int i = 0; i < 2; i++) { if (f->c[i]->t == N_FN && f->c[i]->f == F_EXP) E = f->c[i]; else if (f->c[i]->t == N_FN && (f->c[i]->f == F_SIN || f->c[i]->f == F_COS)) T = f->c[i]; }
    double a, c; Node *b0, *d0; if (!E || !T || !lin_coef(E->c[0], v, &a, &b0) || !lin_coef(T->c[0], v, &c, &d0)) return NULL;
    Node *s, *co; if (T->f == F_SIN) { s = mul2(num(a), T); co = mul2(num(-c), fn1(F_COS, T->c[0])); } else { s = mul2(num(a), T); co = mul2(num(c), fn1(F_SIN, T->c[0])); }
    g_method = "integration by parts (twice)"; return mul2(div2(E, num(a * a + c * c)), add2(s, co));
}
static Node *integ(Node *f, char v, int d) {
    f = simp(f); if (d > 8) return NULL;
    if (!has_var(f, v)) { g_method = "constant"; return simp(mul2(f, vr(v))); }
    if (f->t == N_ADD) { Node **a = (Node **)cas_alloc(sizeof(Node *) * (size_t)f->n); for (int i = 0; i < f->n; i++) { a[i] = integ(f->c[i], v, d + 1); if (!a[i]) return NULL; } return simp(nn(N_ADD, f->n, a)); }
    if (f->t == N_MUL) { Node **ci = (Node **)cas_alloc(sizeof(Node *) * (size_t)f->n), **dp = (Node **)cas_alloc(sizeof(Node *) * (size_t)f->n); int nci = 0, ndp = 0;
        for (int i = 0; i < f->n; i++) { if (has_var(f->c[i], v)) dp[ndp++] = f->c[i]; else ci[nci++] = f->c[i]; }
        if (nci) { Node *g = ndp == 1 ? dp[0] : simp_mul(dp, ndp); Node *r = integ(g, v, d + 1); if (!r) return NULL; return simp(mul2(simp_mul(ci, nci), r)); } }
    Node *r = integ_basic(f, v); if (r) return simp(r);
    r = integ_expsin(f, v); if (r) return simp(r);
    r = integ_rational(f, v); if (r) return simp(r);
    if (d <= 3) { r = integ_usub(f, v, d); if (r) return r; }
    r = integ_parts(f, v, d); if (r) return r;
    return NULL;
}
static Node *antiderivative(Node *f, char v) {
    Node *F = integ(f, v, 0); if (!F) return NULL; F = tidy(F, v); if (!check_antideriv(F, f, v)) return NULL; return F;
}

/* ---------- limits ---------- */
typedef struct { int kind; double val; double left, right; } Lim;   /* kind 0 value, 1 +inf, -1 -inf, 2 does not exist */
static int lim_classify(double a, double b, Lim *L) {   /* two successive samples -> kind */
    (void)a; (void)b; (void)L; return 0;
}
static Lim limit_numeric(Node *f, char v, double at, int dir, int atinf) {
    Lim L = {2, NAN, NAN, NAN};
    if (atinf) { double s = atinf, xs[6] = {1e2, 1e3, 1e4, 1e5, 1e6, 1e7}, y[6]; for (int i = 0; i < 6; i++) y[i] = eval1(f, v, s * xs[i]);
        if (!isfinite(y[4]) || !isfinite(y[5])) { L.kind = 2; return L; }
        if (fabs(y[5]) > 1e9 || (fabs(y[5]) > 1e4 && fabs(y[5]) > 5 * fabs(y[3]))) { L.kind = y[5] > 0 ? 1 : -1; return L; }
        if (fabs(y[5] - y[4]) <= 1e-4 * (1 + fabs(y[5])) && fabs(y[4] - y[3]) <= 1e-2 * (1 + fabs(y[4]))) { L.kind = 0; L.val = y[5]; return L; }
        L.kind = 2; return L; }
    double side[2]; int ok[2] = {0, 0}; int kd[2] = {2, 2};
    for (int sd = 0; sd < 2; sd++) { double s = sd ? 1 : -1; if (dir && s != dir) continue; double hs[5] = {1e-2, 1e-3, 1e-4, 1e-5, 1e-6}, y[5]; for (int i = 0; i < 5; i++) y[i] = eval1(f, v, at + s * hs[i]);
        if (!isfinite(y[2]) || !isfinite(y[3])) continue;
        if (fabs(y[4]) > 1e9 || (fabs(y[3]) > 1e3 && fabs(y[3]) > 5 * fabs(y[1]) && fabs(y[4]) > 5 * fabs(y[2]))) { kd[sd] = y[4] > 0 ? 1 : -1; ok[sd] = 2; continue; }
        if (fabs(y[3] - y[2]) <= 1e-3 * (1 + fabs(y[3])) ) { side[sd] = fabs(y[4] - y[3]) <= 1e-3 * (1 + fabs(y[3])) && isfinite(y[4]) ? y[4] : y[3]; ok[sd] = 1; } }
    L.left = ok[0] == 1 ? side[0] : NAN; L.right = ok[1] == 1 ? side[1] : NAN;
    if (dir) { int sd = dir > 0; if (ok[sd] == 1) { L.kind = 0; L.val = side[sd]; } else if (ok[sd] == 2) L.kind = kd[sd]; return L; }
    if (ok[0] == 1 && ok[1] == 1) { if (fabs(side[0] - side[1]) <= 1e-3 * (1 + fabs(side[0]))) { L.kind = 0; L.val = 0.5 * (side[0] + side[1]); } return L; }
    if (ok[0] == 2 && ok[1] == 2 && kd[0] == kd[1]) { L.kind = kd[0]; return L; }
    return L;
}
/* exact attempt: plug in, else L'Hopital on N/D */
static int limit_exact(Node *f, char v, double at, Node *atn, int depth, Node **out) {
    Node *g = simp(subst_var(f, v, atn)); double val = evalf(g, (double[256]){0});
    if (isfinite(val) && !has_var(g, v)) { Lim chk = limit_numeric(f, v, at, 0, 0); if (chk.kind == 0 && fabs(chk.val - val) <= 1e-3 * (1 + fabs(val))) { *out = g; return 1; } }
    if (depth <= 0) return 0;
    Node **nf = (Node **)cas_alloc(sizeof(Node *) * (size_t)(f->n + 1)), **df = (Node **)cas_alloc(sizeof(Node *) * (size_t)(f->n + 1)); int nn_ = 0, nd = 0;
    if (f->t == N_MUL) { for (int i = 0; i < f->n; i++) { Node *h = f->c[i]; if (h->t == N_POW && h->c[1]->t == N_NUM && h->c[1]->v < 0) df[nd++] = pw(h->c[0], num(-h->c[1]->v)); else nf[nn_++] = h; } }
    else if (f->t == N_POW && f->c[1]->t == N_NUM && f->c[1]->v < 0) { df[nd++] = pw(f->c[0], num(-f->c[1]->v)); }
    else return 0;
    if (!nd) return 0; Node *N = nn_ ? simp_mul(nf, nn_) : num(1), *D = simp_mul(df, nd);
    double nv = evalf(simp(subst_var(N, v, atn)), (double[256]){0}), dv = evalf(simp(subst_var(D, v, atn)), (double[256]){0});
    if (!(fabs(nv) < 1e-9 && fabs(dv) < 1e-9)) return 0;
    Node *f2 = simp(div2(sdiff(N, v, 1), sdiff(D, v, 1))); return limit_exact(f2, v, at, atn, depth - 1, out);
}

/* ---------- solving ---------- */
static int cmp_dbl(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static int poly_degree_sym(Node *g, char v) {   /* smallest d with the (d+1)-th derivative identically 0, else -1 */
    Node *cur = g; for (int d = 0; d <= 8; d++) { cur = sdiff(cur, v, 1); if (is_numv(cur, 0)) return d; if (!has_var(cur, v) && !has_any_var(cur) && cur->t == N_NUM && fabs(cur->v) > 0 && d >= 0) { /* constant: next derivative is 0 */ } } return -1;
}
static int numeric_roots(Node *g, char v, double lo, double hi, double *roots, int maxr) {
    int nr = 0, N = 6000; double prev = eval1(g, v, lo), xp = lo;
    for (int i = 1; i <= N && nr < maxr; i++) { double x = lo + (hi - lo) * (double)i / N, y = eval1(g, v, x);
        if (isfinite(prev) && isfinite(y)) {
            if (prev == 0) { roots[nr++] = xp; }
            else if ((prev < 0) != (y < 0) && y != 0) { double a = xp, b = x, fa = prev; for (int it = 0; it < 100; it++) { double m = 0.5 * (a + b), fm = eval1(g, v, m); if ((fa < 0) == (fm < 0)) { a = m; fa = fm; } else b = m; }
                double r = 0.5 * (a + b), fr = eval1(g, v, r); double sc = 1 + fabs(eval1(g, v, r + 1e-3)) + fabs(eval1(g, v, r - 1e-3)); if (fabs(fr) <= 1e-6 * sc) roots[nr++] = r; }
            else if (y == 0 && i == N) roots[nr++] = x; }
        prev = y; xp = x; }
    qsort(roots, (size_t)nr, sizeof(double), cmp_dbl); int w = 0; for (int i = 0; i < nr; i++) if (!w || fabs(roots[i] - roots[w - 1]) > 1e-7) roots[w++] = roots[i]; return w;
}
static void roots_durand_kerner(const Poly *p, double *re, double *im) {
    int n = p->d; double complex_re[PMAX], complex_im[PMAX]; for (int i = 0; i < n; i++) { double ang = 2 * M_PI * i / n + 0.4, rad = 1 + fabs(p->c[0] / p->c[n]); complex_re[i] = rad * cos(ang); complex_im[i] = rad * sin(ang); }
    for (int it = 0; it < 500; it++) { double mv = 0;
        for (int i = 0; i < n; i++) { double pr = 0, pi = 0; for (int k = n; k >= 0; k--) { double t = pr * complex_re[i] - pi * complex_im[i] + p->c[k]; pi = pr * complex_im[i] + pi * complex_re[i]; pr = t; }
            double dr = p->c[n], di = 0; for (int j = 0; j < n; j++) if (j != i) { double a = complex_re[i] - complex_re[j], b = complex_im[i] - complex_im[j]; double t = dr * a - di * b; di = dr * b + di * a; dr = t; }
            double den = dr * dr + di * di; if (den < 1e-300) continue; double qr = (pr * dr + pi * di) / den, qi = (pi * dr - pr * di) / den; complex_re[i] -= qr; complex_im[i] -= qi; double m = fabs(qr) + fabs(qi); if (m > mv) mv = m; }
        if (mv < 1e-14) break; }
    for (int i = 0; i < n; i++) { re[i] = complex_re[i]; im[i] = fabs(complex_im[i]) < 1e-8 ? 0 : complex_im[i]; }
}
#endif