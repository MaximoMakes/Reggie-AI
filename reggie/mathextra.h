/* mathextra.h - extra offline maths for Reggie (v3.2): exact integer work, statistics, percent word problems,
 * scientific functions and exact fractions. Everything here either returns a verified answer or returns 0 so the
 * rest of the pipeline can answer instead. Needs tools.h (Sb, helpers) first. */
#ifndef RG_MATHEXTRA_H
#define RG_MATHEXTRA_H
#include <stdint.h>
#include <math.h>

typedef unsigned long long ull;
typedef __int128 i128;
typedef unsigned __int128 u128;

/* ---------- number formatting ---------- */
static void mx_num(char *buf, size_t cap, double v) {
    if (fabs(v) < 1e-12) v = 0;
    double r = nearbyint(v);
    if (fabs(v - r) < 1e-9 * (fabs(r) > 1 ? fabs(r) : 1) && fabs(r) < 1e15) { snprintf(buf, cap, "%.0f", r); return; }
    snprintf(buf, cap, "%.12g", v);
}

/* ---------- integer helpers ---------- */
static ull mx_gcd(ull a, ull b) { while (b) { ull t = a % b; a = b; b = t; } return a; }
static ull mx_mulmod(ull a, ull b, ull m) { return (ull)((u128)a * b % m); }
static ull mx_powmod(ull a, ull e, ull m) { ull r = 1; a %= m; while (e) { if (e & 1) r = mx_mulmod(r, a, m); a = mx_mulmod(a, a, m); e >>= 1; } return r; }
static int mx_isprime(ull n) {   /* deterministic Miller-Rabin for all 64-bit n */
    if (n < 2) return 0;
    static const ull sp[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (int i = 0; i < 12; i++) { if (n == sp[i]) return 1; if (n % sp[i] == 0) return 0; }
    ull d = n - 1; int s = 0; while (!(d & 1)) { d >>= 1; s++; }
    for (int i = 0; i < 12; i++) {
        ull x = mx_powmod(sp[i], d, n); if (x == 1 || x == n - 1) continue;
        int comp = 1; for (int r = 1; r < s; r++) { x = mx_mulmod(x, x, n); if (x == n - 1) { comp = 0; break; } }
        if (comp) return 0;
    }
    return 1;
}

/* collect non-negative integers appearing in s (digits runs); returns count */
static int mx_ints(const char *s, ull *v, int max, int *overflow) {
    int n = 0; *overflow = 0;
    for (const char *p = s; *p && n < max; ) {
        if (isdigit((unsigned char)*p)) {
            u128 x = 0; const char *st = p; while (isdigit((unsigned char)*p)) { x = x * 10 + (u128)(*p - '0'); if (x > (u128)UINT64_MAX) { *overflow = 1; x = UINT64_MAX; } p++; }
            if (*p == '.' && isdigit((unsigned char)p[1])) { while (isdigit((unsigned char)*p) || *p == '.') p++; *overflow = 2; continue; }   /* a decimal: not an integer */
            (void)st; v[n++] = (ull)x;
        } else p++;
    }
    return n;
}

/* ---------- exact factorial (base 1e9 bignum) ---------- */
static int mx_factorial(unsigned n, Sb *o) {
    if (n > 1000) return 0;
    static uint32_t d[400]; int len = 1; d[0] = 1;
    for (unsigned k = 2; k <= n; k++) {
        uint64_t carry = 0;
        for (int i = 0; i < len; i++) { uint64_t cur = (uint64_t)d[i] * k + carry; d[i] = (uint32_t)(cur % 1000000000u); carry = cur / 1000000000u; }
        while (carry) { d[len++] = (uint32_t)(carry % 1000000000u); carry /= 1000000000u; }
    }
    char tmp[16]; Sb s; sb_init(&s); snprintf(tmp, sizeof tmp, "%u", d[len - 1]); sb_add(&s, tmp);
    for (int i = len - 2; i >= 0; i--) { snprintf(tmp, sizeof tmp, "%09u", d[i]); sb_add(&s, tmp); }
    if (strlen(s.s) > 60) { char head[16]; snprintf(head, sizeof head, "%.1s.%.8s", s.s, s.s + 1); sb_addf(o, "%u! has %d digits and is about %se%d.", n, (int)strlen(s.s), head, (int)strlen(s.s) - 1); }
    else sb_addf(o, "%u! = %s.", n, s.s);
    sb_free(&s); return 1;
}

/* ---------- scientific expression evaluator (radians; degrees if written) ---------- */
typedef struct { const char *s; int i, err, depth; } XP;
static void xp_ws(XP *p) { while (p->s[p->i] == ' ') p->i++; }
static double xp_add(XP *p);
static int xp_kw(XP *p, const char *k) { size_t l = strlen(k); if (strncmp(p->s + p->i, k, l)) return 0; if (isalpha((unsigned char)p->s[p->i + l])) return 0; return 1; }
static double xp_atom(XP *p) {
    xp_ws(p); if (p->err) return 0; if (++p->depth > 60) { p->err = 1; return 0; }
    double v = 0; const char *c = p->s + p->i;
    if (*c == '(') { p->i++; v = xp_add(p); xp_ws(p); if (p->s[p->i] != ')') p->err = 1; else p->i++; }
    else if (isdigit((unsigned char)*c) || *c == '.') { char *e; v = strtod(c, &e); if (e == c) p->err = 1; else p->i = (int)(e - p->s); }
    else if (isalpha((unsigned char)*c)) {
        static const struct { const char *n; int id; } F[] = {{"asin", 1}, {"acos", 2}, {"atan", 3}, {"sinh", 4}, {"cosh", 5}, {"tanh", 6}, {"sin", 7}, {"cos", 8}, {"tan", 9}, {"sqrt", 10}, {"cbrt", 11},
            {"ln", 12}, {"log10", 13}, {"log2", 14}, {"log", 13}, {"exp", 15}, {"abs", 16}, {"floor", 17}, {"ceil", 18}, {"round", 19}};
        int found = 0;
        for (int k = 0; k < (int)(sizeof F / sizeof F[0]) && !found; k++) {
            size_t l = strlen(F[k].n); if (strncmp(c, F[k].n, l)) continue;
            int j = p->i + (int)l; while (p->s[j] == ' ') j++; if (p->s[j] != '(') continue;
            p->i = j + 1; double a = xp_add(p); xp_ws(p);
            if (p->s[p->i] != ')') { p->err = 1; break; } p->i++;
            int deg = 0; { int q = p->i; while (p->s[q] == ' ') q++; (void)q; }
            (void)deg;
            switch (F[k].id) {
                case 1: if (a < -1 || a > 1) p->err = 1; v = asin(a); break; case 2: if (a < -1 || a > 1) p->err = 1; v = acos(a); break; case 3: v = atan(a); break;
                case 4: v = sinh(a); break; case 5: v = cosh(a); break; case 6: v = tanh(a); break;
                case 7: v = sin(a); break; case 8: v = cos(a); break; case 9: v = tan(a); break;
                case 10: if (a < 0) p->err = 1; v = sqrt(a); break; case 11: v = cbrt(a); break;
                case 12: case 13: case 14: if (a <= 0) p->err = 1; v = F[k].id == 12 ? log(a) : F[k].id == 13 ? log10(a) : log2(a); break;
                case 15: v = exp(a); break; case 16: v = fabs(a); break; case 17: v = floor(a); break; case 18: v = ceil(a); break; default: v = nearbyint(a); break;
            }
            found = 1;
        }
        if (!found) {
            if (xp_kw(p, "pi")) { v = M_PI; p->i += 2; } else if (xp_kw(p, "e")) { v = M_E; p->i += 1; } else p->err = 1;
        }
    } else p->err = 1;
    /* postfix: ! (factorial of a small non-negative integer) and ° / degrees */
    for (;;) {
        if (p->s[p->i] == '!' && p->s[p->i + 1] != '=') { if (v < 0 || v > 170 || v != floor(v)) { p->err = 1; break; } p->i++; double f = 1; for (int k = 2; k <= (int)v; k++) f *= k; v = f; }
        else break;
    }
    p->depth--; return v;
}
static double xp_un(XP *p);
static double xp_pow(XP *p) { double b = xp_atom(p); xp_ws(p); if (p->s[p->i] == '^') { p->i++; double e = xp_un(p); if (b < 0 && e != floor(e)) { p->err = 1; return 0; } return pow(b, e); } return b; }
static double xp_un(XP *p) { xp_ws(p); if (p->err) return 0; if (p->s[p->i] == '-') { p->i++; return -xp_un(p); } if (p->s[p->i] == '+') { p->i++; return xp_un(p); } return xp_pow(p); }
static double xp_mul(XP *p) { double v = xp_un(p); for (;;) { xp_ws(p); char c = p->s[p->i]; if (p->err) return v; if (c == '*') { p->i++; v *= xp_un(p); } else if (c == '/') { p->i++; double d = xp_un(p); if (d == 0) { p->err = 2; return 0; } v /= d; } else return v; } }
static double xp_add(XP *p) { double v = xp_mul(p); for (;;) { xp_ws(p); char c = p->s[p->i]; if (p->err) return v; if (c == '+') { p->i++; v += xp_mul(p); } else if (c == '-') { p->i++; v -= xp_mul(p); } else return v; } }

/* "sin(30 degrees)" / "cos 60 deg" / "tan(45°)": rewrite so the argument is converted to radians */
static char *mx_degrees(const char *s) {
    Sb o; sb_init(&o);
    for (const char *p = s; *p; ) {
        if (!strncmp(p, "degrees", 7)) { sb_add(&o, "*pi/180"); p += 7; }
        else if (!strncmp(p, "degree", 6)) { sb_add(&o, "*pi/180"); p += 6; }
        else if (!strncmp(p, "deg", 3) && !isalpha((unsigned char)p[3])) { sb_add(&o, "*pi/180"); p += 3; }
        else if (!strncmp(p, "\xc2\xb0", 2)) { sb_add(&o, "*pi/180"); p += 2; }
        else sb_addc(&o, *p++);
    }
    return o.s;
}

/* ---------- exact rational arithmetic for + - * / ( ) and integer powers ---------- */
typedef struct { i128 n, d; } Q;
typedef struct { const char *s; int i, err, depth; } RP;
static i128 q_gcd(i128 a, i128 b) { if (a < 0) a = -a; if (b < 0) b = -b; while (b) { i128 t = a % b; a = b; b = t; } return a; }
static const i128 Q_LIM = (i128)1 << 100;
static Q q_norm(RP *p, i128 n, i128 d) {
    Q r = {0, 1}; if (d == 0) { p->err = 2; return r; }
    if (d < 0) { n = -n; d = -d; } i128 g = q_gcd(n, d); if (g > 1) { n /= g; d /= g; }
    if (n > Q_LIM || n < -Q_LIM || d > Q_LIM) { p->err = 1; return r; }
    r.n = n; r.d = d; return r;
}
static Q rp_add(RP *p);
static void rp_ws(RP *p) { while (p->s[p->i] == ' ') p->i++; }
static Q rp_atom(RP *p) {
    rp_ws(p); Q z = {0, 1}; if (p->err) return z; if (++p->depth > 50) { p->err = 1; return z; }
    Q v = z;
    if (p->s[p->i] == '(') { p->i++; v = rp_add(p); rp_ws(p); if (p->s[p->i] != ')') p->err = 1; else p->i++; }
    else if (isdigit((unsigned char)p->s[p->i])) { i128 x = 0; while (isdigit((unsigned char)p->s[p->i])) { x = x * 10 + (p->s[p->i] - '0'); if (x > Q_LIM / 10) { p->err = 1; break; } p->i++; } if (p->s[p->i] == '.') p->err = 3; v = q_norm(p, x, 1); }
    else p->err = 1;
    p->depth--; return v;
}
static Q rp_un(RP *p);
static Q rp_pow(RP *p) {
    Q b = rp_atom(p); rp_ws(p);
    if (!p->err && p->s[p->i] == '^') {
        p->i++; Q e = rp_un(p); if (p->err) return b;
        if (e.d != 1 || e.n < 0 || e.n > 64) { p->err = 3; return b; }
        Q r = {1, 1}; for (int k = 0; k < (int)e.n && !p->err; k++) r = q_norm(p, r.n * b.n, r.d * b.d);   /* each factor < 2^100 can overflow i128: guarded below */
        return r;
    }
    return b;
}
static Q rp_un(RP *p) { rp_ws(p); if (p->s[p->i] == '-') { p->i++; Q v = rp_un(p); v.n = -v.n; return v; } if (p->s[p->i] == '+') { p->i++; return rp_un(p); } return rp_pow(p); }
static Q rp_mul(RP *p) {
    Q v = rp_un(p);
    for (;;) { rp_ws(p); char c = p->s[p->i]; if (p->err) return v;
        if (c == '*') { p->i++; Q w = rp_un(p); if (p->err) return v; v = q_norm(p, v.n * w.n, v.d * w.d); }
        else if (c == '/') { p->i++; Q w = rp_un(p); if (p->err) return v; v = q_norm(p, v.n * w.d, v.d * w.n); }
        else return v; }
}
static Q rp_add(RP *p) {
    Q v = rp_mul(p);
    for (;;) { rp_ws(p); char c = p->s[p->i]; if (p->err) return v;
        if (c == '+' || c == '-') { p->i++; Q w = rp_mul(p); if (p->err) return v; i128 n = c == '+' ? v.n * w.d + w.n * v.d : v.n * w.d - w.n * v.d; v = q_norm(p, n, v.d * w.d); }
        else return v; }
}
/* exact value of an integer-only expression; returns 1 and fills n/d only when it is non-integer and fits in 64 bits */
static int mx_exact_fraction(const char *e, long long *n, long long *d) {
    RP p = {e, 0, 0, 0}; Q v = rp_add(&p); rp_ws(&p);
    if (p.err || e[p.i]) return 0;
    if (v.d == 1) return 0;
    if (v.n > (i128)INT64_MAX || v.n < -(i128)INT64_MAX || v.d > (i128)INT64_MAX) return 0;
    *n = (long long)v.n; *d = (long long)v.d; return 1;
}

/* ---------- list statistics ---------- */
static int mx_cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static int mx_list(const char *s, double *v, int max) {   /* the tail must be only numbers, commas, "and" and spaces */
    int n = 0;
    for (const char *p = s; *p; ) {
        if (*p == ' ' || *p == ',' || *p == ';') { p++; continue; }
        if (!strncmp(p, "and", 3) && !isalnum((unsigned char)p[3])) { p += 3; continue; }
        if (isdigit((unsigned char)*p) || ((*p == '-' || *p == '+' || *p == '.') && (isdigit((unsigned char)p[1]) || p[1] == '.'))) {
            char *e; double x = strtod(p, &e); if (e == p || n >= max) return -1; v[n++] = x; p = e; continue;
        }
        return -1;
    }
    return n;
}
static int mx_stats(const char *q, Sb *o) {
    static const char *K[] = {"average", "mean", "median", "mode", "range", "sum", "total", "product", "std dev", "standard deviation", "variance", "min", "max", "minimum", "maximum"};
    const char *kw = NULL; int ki = -1; const char *tail = NULL;
    for (int i = 0; i < (int)(sizeof K / sizeof K[0]); i++) {
        const char *f = strstr(q, K[i]); if (!f) continue;
        if (f != q) { char b = f[-1]; if (isalpha((unsigned char)b)) continue; }
        size_t l = strlen(K[i]); if (isalpha((unsigned char)f[l])) continue;
        const char *t = f + l; while (*t == ' ') t++;
        if (!strncmp(t, "of ", 3)) t += 3; else if (!strncmp(t, "for ", 4)) t += 4; else if (*t == ':') t++; else continue;
        kw = K[i]; ki = i; tail = t; break;
    }
    if (!kw) return 0;
    char *t2 = xstrdup(tail); size_t tl = strlen(t2); while (tl && strchr("?.! ", t2[tl - 1])) t2[--tl] = 0;
    static double v[512]; int n = mx_list(t2, v, 512); free(t2);
    if (n < 1) return 0;
    if (n < 2 && ki != 5 && ki != 6) return 0;
    if (n < 2) return 0;
    double sum = 0, prod = 1, mn = v[0], mx = v[0]; for (int i = 0; i < n; i++) { sum += v[i]; prod *= v[i]; if (v[i] < mn) mn = v[i]; if (v[i] > mx) mx = v[i]; }
    double mean = sum / n; char a[48], b[48];
    static double w[512]; memcpy(w, v, sizeof(double) * n); qsort(w, n, sizeof(double), mx_cmp_d);
    double var = 0; for (int i = 0; i < n; i++) var += (v[i] - mean) * (v[i] - mean);
    switch (ki) {
        case 0: case 1: mx_num(a, sizeof a, mean); mx_num(b, sizeof b, sum); sb_addf(o, "The mean of those %d numbers is %s (sum %s / %d).", n, a, b, n); return 1;
        case 2: { double m = n % 2 ? w[n / 2] : (w[n / 2 - 1] + w[n / 2]) / 2; mx_num(a, sizeof a, m); sb_addf(o, "The median of those %d numbers is %s.", n, a); return 1; }
        case 3: { int best = 0, bc = 0, tie = 0; for (int i = 0; i < n; ) { int j = i; while (j < n && w[j] == w[i]) j++; int c = j - i; if (c > bc) { bc = c; best = i; tie = 0; } else if (c == bc) tie = 1; i = j; }
            if (bc < 2) { sb_add(o, "No number repeats, so there is no mode."); return 1; }
            if (tie) { sb_addf(o, "The mode is not unique (the top count is %d, shared by several values).", bc); return 1; }
            mx_num(a, sizeof a, w[best]); sb_addf(o, "The mode is %s (it appears %d times).", a, bc); return 1; }
        case 4: mx_num(a, sizeof a, mx - mn); sb_addf(o, "The range is %s (max - min).", a); return 1;
        case 5: case 6: mx_num(a, sizeof a, sum); sb_addf(o, "The sum is %s.", a); return 1;
        case 7: mx_num(a, sizeof a, prod); sb_addf(o, "The product is %s.", a); return 1;
        case 8: case 9: mx_num(a, sizeof a, sqrt(var / n)); mx_num(b, sizeof b, sqrt(var / (n - 1))); sb_addf(o, "Population standard deviation %s, sample standard deviation %s.", a, b); return 1;
        case 10: mx_num(a, sizeof a, var / n); mx_num(b, sizeof b, var / (n - 1)); sb_addf(o, "Population variance %s, sample variance %s.", a, b); return 1;
        case 11: case 13: mx_num(a, sizeof a, mn); sb_addf(o, "The minimum is %s.", a); return 1;
        default: mx_num(a, sizeof a, mx); sb_addf(o, "The maximum is %s.", a); return 1;
    }
}

/* ---------- percent word problems ---------- */
static int mx_num_after(const char *s, double *v, const char **end) { while (*s == ' ' || *s == '$') s++; char *e; double x = strtod(s, &e); if (e == s) return 0; *v = x; *end = e; return 1; }
static int mx_percent2(const char *q, Sb *o) {
    char a[48], b[48], c[48];
    const char *pc = strchr(q, '%');
    if (pc) {   /* "25% more than 80", "20% off 150", "increase 80 by 25%", "decrease 200 by 15%" */
        const char *st = pc; while (st > q && (isdigit((unsigned char)st[-1]) || st[-1] == '.')) st--;
        if (st == pc) return 0; double p = strtod(st, NULL); const char *r = pc + 1; while (*r == ' ') r++;
        static const char *UP[] = {"more than ", "greater than ", "higher than ", "bigger than ", "above ", "on top of ", "added to "}, *DN[] = {"less than ", "lower than ", "smaller than ", "fewer than ", "below ", "off ", "off of ", "discount on "};
        for (int dir = 0; dir < 2; dir++) {
            int n = dir == 0 ? 7 : 8;
            for (int i = 0; i < n; i++) { const char *kw = dir == 0 ? UP[i] : DN[i]; size_t l = strlen(kw);
                if (!strncmp(r, kw, l)) { double base; const char *e; if (!mx_num_after(r + l, &base, &e)) return 0;
                    while (*e == ' ' || *e == '?' || *e == '.') e++; if (*e) return 0;
                    double res = base * (1 + (dir == 0 ? p : -p) / 100.0); mx_num(a, sizeof a, p); mx_num(b, sizeof b, base); mx_num(c, sizeof c, res);
                    sb_addf(o, "%s%% %s %s is %s.", a, dir == 0 ? "more than" : "off", b, c); return 1; } }
        }
        /* "increase 80 by 25%" / "decrease 200 by 15%" */
        const char *inc = strstr(q, "increase "), *dec = strstr(q, "decrease "), *rd = strstr(q, "reduce ");
        const char *w = inc ? inc + 9 : dec ? dec + 9 : rd ? rd + 7 : NULL;
        if (w) { double base; const char *e; if (!mx_num_after(w, &base, &e)) return 0; while (*e == ' ') e++; if (strncmp(e, "by ", 3)) return 0;
            double res = base * (1 + (inc ? p : -p) / 100.0); mx_num(a, sizeof a, base); mx_num(b, sizeof b, p); mx_num(c, sizeof c, res);
            sb_addf(o, "%s %s by %s%% gives %s.", a, inc ? "increased" : "reduced", b, c); return 1; }
        return 0;
    }
    /* "what percent is 20 of 80" / "20 is what percent of 80" / "what percentage of 80 is 20" */
    const char *wp = strstr(q, "what percent"); if (!wp) wp = strstr(q, "what %"); if (!wp) wp = strstr(q, "percentage");
    if (wp) {
        double x, y; const char *e;
        const char *is = strstr(q, " is "); const char *of = strstr(q, " of ");
        if (is && of) {
            if (is < of && !strncmp(wp, "what percent", 12) && wp < is) {            /* what percent is X of Y */
                if (mx_num_after(is + 4, &x, &e) && !strncmp(e + (*e == ' '), "of ", 3) && mx_num_after(strstr(e, "of ") + 3, &y, &e)) { if (y == 0) return 0; mx_num(a, sizeof a, x); mx_num(b, sizeof b, y); mx_num(c, sizeof c, x / y * 100); sb_addf(o, "%s is %s%% of %s.", a, c, b); return 1; }
            }
            const char *n1 = q; while (*n1 && !isdigit((unsigned char)*n1)) n1++;
            if (n1 && n1 < wp && mx_num_after(n1, &x, &e)) {                          /* X is what percent of Y */
                const char *of2 = strstr(wp, " of "); if (of2 && mx_num_after(of2 + 4, &y, &e) && y != 0) { mx_num(a, sizeof a, x); mx_num(b, sizeof b, y); mx_num(c, sizeof c, x / y * 100); sb_addf(o, "%s is %s%% of %s.", a, c, b); return 1; } }
        }
        return 0;
    }
    /* "percent change from 80 to 100" / "percentage increase from A to B" */
    if (strstr(q, "percent") && strstr(q, " from ") && strstr(q, " to ")) {
        double x, y; const char *e; const char *f = strstr(q, " from ");
        if (mx_num_after(f + 6, &x, &e) && !strncmp(e + (*e == ' '), "to ", 3) && mx_num_after(strstr(e, "to ") + 3, &y, &e) && x != 0) {
            double ch = (y - x) / fabs(x) * 100; mx_num(a, sizeof a, x); mx_num(b, sizeof b, y); mx_num(c, sizeof c, fabs(ch));
            sb_addf(o, "From %s to %s is a %s%% %s.", a, b, c, ch >= 0 ? "increase" : "decrease"); return 1; }
    }
    return 0;
}

/* ---------- the entry point ---------- */
static int mathextra_try(const char *text, Sb *out) {
    char *q = lower_copy(text);
    for (char *p = q; *p; p++) if (*p == ',' && p > q && isdigit((unsigned char)p[-1]) && isdigit((unsigned char)p[1]) && isdigit((unsigned char)p[2]) && isdigit((unsigned char)p[3]) && !isdigit((unsigned char)p[4]) && (p - 1 == q || p[-2] != ',')) *p = ' ';
    { size_t n = strlen(q); while (n && strchr("?.! ", q[n - 1]) && !(q[n - 1] == '!' && n > 1 && isdigit((unsigned char)q[n - 2]))) q[--n] = 0; }
    str_apply(&q, "what's", "what is"); str_apply(&q, "whats", "what is"); str_apply(&q, "what\xe2\x80\x99s", "what is");
    collapse_ws(q);
    int ok = 0; ull v[16]; int ov;
    int concept = !strncmp(q, "why ", 4) || !strncmp(q, "who ", 4) || !strncmp(q, "explain ", 8) || !strncmp(q, "define ", 7) || !strncmp(q, "how does ", 9) || strstr(q, "what are ") == q;

    /* factorial: "factorial of 6", "6 factorial", "6!" , "what is 7!" */
    if (!ok && !concept) {
        const char *f = strstr(q, "factorial"); long long nn = -1;
        if (f) { const char *p = f + 9; while (*p == ' ') p++; if (!strncmp(p, "of ", 3)) p += 3; if (isdigit((unsigned char)*p)) nn = atoll(p); else { const char *b = f; while (b > q && b[-1] == ' ') b--; const char *s = b; while (s > q && isdigit((unsigned char)s[-1])) s--; if (s < b) nn = atoll(s); } }
        else { size_t l = strlen(q); if (l >= 2 && q[l - 1] == '!' && isdigit((unsigned char)q[l - 2])) { size_t s = l - 1; while (s > 0 && isdigit((unsigned char)q[s - 1])) s--; if (s == 0 || q[s - 1] == ' ') nn = atoll(q + s); } }
        if (nn >= 0 && nn <= 1000) { ok = mx_factorial((unsigned)nn, out); }
        else if (nn > 1000) { sb_add(out, "That factorial is far too chunky for mans to print, fam (I cap at 1000!)."); ok = 1; }
    }
    /* gcd / lcm / hcf */
    if (!ok && !concept) {
        int g = strstr(q, "gcd") || strstr(q, "greatest common") || strstr(q, "hcf") || strstr(q, "highest common");
        int l = strstr(q, "lcm") || strstr(q, "least common multiple") || strstr(q, "lowest common multiple");
        if (g || l) { int n = mx_ints(q, v, 16, &ov); if (n >= 2 && !ov) {
            ull r = v[0]; int zero = 0; for (int i = 0; i < n; i++) if (v[i] == 0) zero = 1;
            if (zero) { sb_add(out, "Zero breaketh the gcd/lcm rules, fam; give me positive whole numbers."); ok = 1; }
            else { int bad = 0; for (int i = 1; i < n; i++) { if (g) r = mx_gcd(r, v[i]); else { ull gg = mx_gcd(r, v[i]); u128 x = (u128)(r / gg) * v[i]; if (x > (u128)UINT64_MAX) { bad = 1; break; } r = (ull)x; } }
                if (bad) sb_add(out, "That lcm overfloweth my 64-bit brain, fam."); else sb_addf(out, "The %s is %llu.", g ? "gcd (greatest common divisor)" : "lcm (least common multiple)", r); ok = 1; } } }
    }
    /* primality and factorisation */
    if (!ok && !concept) {
        int isp = (strstr(q, "prime") != NULL) && (!strncmp(q, "is ", 3) || strstr(q, "is prime") || strstr(q, "a prime") || strstr(q, "check") || strstr(q, "test"));
        int fac = strstr(q, "factorization") || strstr(q, "factorisation") || strstr(q, "prime factors") || !strncmp(q, "factor ", 7) || !strncmp(q, "factorize ", 10) || !strncmp(q, "factorise ", 10) || strstr(q, "factors of ");
        int divs = strstr(q, "divisors of ") || strstr(q, "all factors of ");
        if (isp || fac || divs) { int n = mx_ints(q, v, 16, &ov); if (n == 1 && !ov && !strstr(q, "x")) { ull N = v[0];
            if (divs) { if (N == 0 || N > 1000000000000ULL) { sb_add(out, "Give me a whole number from 1 to a trillion, fam."); ok = 1; } else { Sb d; sb_init(&d); int cnt = 0; ull small[2048], big[2048]; int ns = 0, nb = 0; for (ull i = 1; i * i <= N; i++) if (N % i == 0) { if (ns < 2048) small[ns++] = i; if (i != N / i && nb < 2048) big[nb++] = N / i; }
                for (int i = 0; i < ns; i++) { sb_addf(&d, cnt++ ? ", %llu" : "%llu", small[i]); } for (int i = nb - 1; i >= 0; i--) sb_addf(&d, ", %llu", big[i]);
                cnt = ns + nb; sb_addf(out, "Divisors of %llu: %s (%d total).", N, d.s, cnt); sb_free(&d); ok = 1; } }
            else if (isp && !fac) { if (N < 2) sb_addf(out, "%llu is not prime (primes start at 2).", N); else if (mx_isprime(N)) sb_addf(out, "Yes, %llu is prime.", N); else { ull f = 0; for (ull i = 2; i < 1000000ULL && i * i <= N; i++) if (N % i == 0) { f = i; break; } if (f) sb_addf(out, "No, %llu is not prime: it is divisible by %llu (%llu x %llu).", N, f, f, N / f); else sb_addf(out, "No, %llu is not prime (it is composite).", N); } ok = 1; }
            else { if (N < 2) { sb_addf(out, "%llu has no prime factorisation.", N); ok = 1; } else { Sb d; sb_init(&d); ull m = N; int first = 1, part = 0;
                for (ull i = 2; i < 1000000ULL && i * i <= m; i++) if (m % i == 0) { int e = 0; while (m % i == 0) { m /= i; e++; } if (!first) sb_add(&d, " x "); first = 0; if (e > 1) sb_addf(&d, "%llu^%d", i, e); else sb_addf(&d, "%llu", i); }
                if (m > 1) { if (mx_isprime(m)) { if (!first) sb_add(&d, " x "); first = 0; sb_addf(&d, "%llu", m); } else part = 1; }
                if (part) sb_addf(out, "That number hath a big composite leftover (%llu) that I cannot split by trial division, fam.", m);
                else if (N == m) sb_addf(out, "%llu is prime.", N); else sb_addf(out, "%llu = %s.", N, d.s);
                sb_free(&d); ok = 1; } }
        } }
    }
    /* statistics */
    if (!ok && !concept) ok = mx_stats(q, out);
    /* percent word problems */
    if (!ok && !concept) ok = mx_percent2(q, out);
    /* "log base 2 of 1024" / "log2 of 8" / "ln of 5" / "log of 100" / "sin of 30 degrees" */
    if (!ok && !concept) {
        char *e = xstrdup(q);
        static const char *DROP[] = {"what is ", "calculate ", "compute ", "evaluate ", "find ", "the value of ", "value of ", "how much is "};
        for (int i = 0; i < 8; i++) { size_t l = strlen(DROP[i]); if (!strncmp(e, DROP[i], l)) { memmove(e, e + l, strlen(e + l) + 1); i = -1; } }
        char *lb = strstr(e, "log base ");
        if (lb == e) { char *p = e + 9; char *end; double base = strtod(p, &end); if (end != p && !strncmp(end + (*end == ' '), "of ", 3)) { const char *arg = strstr(end, "of ") + 3; char *e2 = xstrdup(arg); XP xp = {e2, 0, 0, 0}; double x = xp_add(&xp); xp_ws(&xp);
                if (!xp.err && !e2[xp.i] && base > 0 && base != 1 && x > 0) { char a[48], b[48], c[48]; double r = log(x) / log(base); mx_num(a, sizeof a, base); mx_num(b, sizeof b, x); mx_num(c, sizeof c, r); sb_addf(out, "log base %s of %s = %s.", a, b, c); ok = 1; } free(e2); } }
        if (!ok) {
            int had_of = strstr(e, " of ") != NULL;
            str_apply(&e, " of ", "("); /* "sin of 30" -> "sin(30" : close paren below only if we opened one here */
            int opened = 0; { const char *fn[] = {"sin", "cos", "tan", "asin", "acos", "atan", "ln", "log", "log2", "log10", "exp", "sqrt", "cbrt", "abs", "sinh", "cosh", "tanh"};
                for (int i = 0; i < 17; i++) { size_t l = strlen(fn[i]); if (had_of && !strncmp(e, fn[i], l) && e[l] == '(') opened = 1; } }
            if (!opened) { free(e); e = xstrdup(q); for (int i = 0; i < 8; i++) { size_t l = strlen(DROP[i]); if (!strncmp(e, DROP[i], l)) { memmove(e, e + l, strlen(e + l) + 1); i = -1; } } }
            else { size_t l = strlen(e); e = (char *)xrealloc(e, l + 2); e[l] = ')'; e[l + 1] = 0; }
            str_apply(&e, "to the power of", "^"); str_apply(&e, "divided by", "/"); str_apply(&e, "times", "*"); str_apply(&e, "multiplied by", "*"); str_apply(&e, "plus", "+"); str_apply(&e, "minus", "-"); str_apply(&e, "squared", "^2"); str_apply(&e, "cubed", "^3");
            str_apply(&e, "\xcf\x80", "pi");
            char *d = mx_degrees(e); free(e); e = d; collapse_ws(e);
            /* gate: only characters of a scientific expression, and it must actually use a function, a constant or ! */
            int good = *e != 0, special = 0;
            for (const char *p = e; *p && good; ) {
                if (isalpha((unsigned char)*p)) { const char *w = p; while (isalpha((unsigned char)*p) || isdigit((unsigned char)*p)) p++; char tok[16]; size_t l = (size_t)(p - w); if (l >= sizeof tok) { good = 0; break; } memcpy(tok, w, l); tok[l] = 0;
                    static const char *OK[] = {"pi", "e", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "sqrt", "cbrt", "ln", "log", "log2", "log10", "exp", "abs", "floor", "ceil", "round"}; int f = 0; for (int i = 0; i < 22; i++) if (!strcmp(tok, OK[i])) f = 1; if (!f) good = 0; special = 1; continue; }
                if (*p == '!') special = 1; if (!(isdigit((unsigned char)*p) || strchr(" +-*/^().!", *p))) good = 0; p++;
            }
            if (good && special) { XP xp = {e, 0, 0, 0}; double x = xp_add(&xp); xp_ws(&xp);
                if (xp.err == 2) { sb_add(out, "Divide by zero?! Mans refuseth, fam."); ok = 1; }
                else if (!xp.err && !e[xp.i] && isfinite(x)) { char a[48]; mx_num(a, sizeof a, x); Sb sh; sb_init(&sh); for (const char *p = e; *p; p++) { if (*p == '*') sb_add(&sh, "\xc3\x97"); else sb_addc(&sh, *p); } sb_addf(out, "%s = %s.", sh.s, a); sb_free(&sh); ok = 1; } }
        }
        free(e);
    }
    /* exact fractions: "1/3+1/6", "what is 3/4 - 1/8", "(2/3)^3" -> exact n/d plus a decimal */
    if (!ok && !concept && strchr(q, '/')) {
        char *e = xstrdup(q);
        static const char *DR[] = {"what is ", "calculate ", "compute ", "evaluate ", "how much is ", "find "};
        for (int i = 0; i < 6; i++) { size_t l = strlen(DR[i]); if (!strncmp(e, DR[i], l)) { memmove(e, e + l, strlen(e + l) + 1); i = -1; } }
        str_apply(&e, "divided by", "/"); str_apply(&e, "plus", "+"); str_apply(&e, "minus", "-"); str_apply(&e, "times", "*");
        collapse_ws(e);
        int good = *e != 0; for (const char *p = e; *p && good; p++) if (!(isdigit((unsigned char)*p) || strchr(" +-*/^()", *p))) good = 0;
        long long fn, fd;
        if (good && mx_exact_fraction(e, &fn, &fd)) { char a[48]; mx_num(a, sizeof a, (double)fn / (double)fd); sb_addf(out, "%s = %lld/%lld (about %s).", e, fn, fd, a); ok = 1; }
        free(e);
    }
    free(q); return ok;
}
#endif