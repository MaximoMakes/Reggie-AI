/* Natural-language front end for the math engine: turns questions like "derivative of 3x^2+2x" or
 * "solve x^2-5x+6=0" into cas.h / calc.h calls and writes the answer in Reggie's voice. Returns 0 when the
 * message is a concept question ("what is a derivative") so the knowledge pack can answer instead. */
#ifndef RG_MATHTOOL_H
#define RG_MATHTOOL_H
#include "calc.h"

static unsigned mt_hash(const char *s) { return fnv32(s); }
static const char *mt_open(const char *key) {
    static const char *O[] = {"Hark, mans did the maths, fam:", "Behold, bruv, thy sum is solved:", "Bare easy, dun know, thou art welcome:", "Thy answer cometh, fam:", "Verily, mans hath it, bruv:", "Allow it, fam, mans hath done it:"};
    return O[mt_hash(key) % RG_ARRLEN(O)];
}
static const char *find_w(const char *s, const char *w) {   /* whole-word occurrence */
    size_t l = strlen(w); for (const char *p = s; (p = strstr(p, w)); p++) { int lo = p == s || !isalnum((unsigned char)p[-1]), hi = !isalnum((unsigned char)p[l]); if (lo && hi) return p; } return NULL;
}
static char *mt_trim(char *s) { while (isspace((unsigned char)*s)) s++; size_t n = strlen(s); while (n && (isspace((unsigned char)s[n - 1]) || strchr("?.!,;:", s[n - 1]))) s[--n] = 0; return s; }
static int mt_prefix_word(const char *s, const char *w) { size_t l = strlen(w); return !strncmp(s, w, l) && !isalnum((unsigned char)s[l]); }
static char *strip_fillers(char *s) {
    static const char *F[] = {"of", "for", "the", "a", "an", "function", "expression", "equation", "equations", "polynomial", "following", "please", "find", "calculate", "compute", "evaluate", "what", "whats", "what's", "is", "are",
        "give", "me", "show", "tell", "can", "you", "to", "do", "how", "would", "i", "reggie", "hey", "yo", "so", "then", "and", "it", "that", "this", "using", "with", "simplify", "expand", "factor", "factorise", "factorize", "answer", "result", "value"};
    for (int guard = 0; guard < 40; guard++) { s = mt_trim(s); int hit = 0;
        for (int i = 0; i < RG_ARRLEN(F) && !hit; i++) if (mt_prefix_word(s, F[i])) { s += strlen(F[i]); hit = 1; }
        if (hit) continue;
        if (isalpha((unsigned char)s[0]) && s[1] == '(' && isalpha((unsigned char)s[2]) && s[3] == ')') { const char *q = s + 4; while (*q == ' ') q++; if (*q == '=') { s = (char *)q + 1; continue; } }
        if (isalpha((unsigned char)s[0]) && !isalnum((unsigned char)s[1])) { const char *q = s + 1; while (*q == ' ') q++; if (*q == '=' && !strchr(q + 1, '=') && q[1]) { s = (char *)q + 1; continue; } }
        if (*s == ':' || *s == '=' || *s == ',') { s++; continue; }
        break; }
    return mt_trim(s);
}
static char *cut_at(char *s, const char *key) { char *p = (char *)find_w(s, key); if (!p) return NULL; *p = 0; return p + strlen(key); }
static void strip_dx(char *s, char *var) {   /* trailing "dx" / " d x" */
    size_t n = strlen(s); while (n && isspace((unsigned char)s[n - 1])) s[--n] = 0;
    if (n >= 2 && s[n - 2] == 'd' && isalpha((unsigned char)s[n - 1]) && (n == 2 || !isalpha((unsigned char)s[n - 3]))) { *var = s[n - 1]; s[n - 2] = 0; }
    else if (n >= 3 && s[n - 3] == 'd' && s[n - 2] == ' ' && isalpha((unsigned char)s[n - 1]) && n >= 4 && !isalpha((unsigned char)s[n - 4])) { *var = s[n - 1]; s[n - 3] = 0; }
}
static char pick_var(Node *e, char want) {
    unsigned char seen[256]; memset(seen, 0, sizeof seen); collect_vars(e, seen);
    if (want && seen[(unsigned char)want]) return want; if (want && !seen[(unsigned char)want]) return want;
    if (seen['x']) return 'x'; for (int c = 'a'; c <= 'z'; c++) if (seen[c]) return (char)c; return 'x';
}
static void add_val(Sb *o, Node *n) {   /* exact form, plus a decimal if it helps */
    char *s = node_str(n); sb_add(o, s); free(s);
    if (!has_any_var(n)) { double V[256]; memset(V, 0, sizeof V); double d = evalf(n, V); if (isfinite(d) && n->t != N_NUM) { sb_add(o, " (about "); fmt_val(o, d); sb_addc(o, ')'); } else if (isfinite(d) && n->t == N_NUM) { long long p, q; if (!as_rat(d, &p, &q)) { } } }
}
static int parse_point(char *txt, char v, Node **out) {   /* "x = 3", "3", "pi/2" */
    char *t = mt_trim(txt); char *eq = strchr(t, '='); if (eq) t = mt_trim(eq + 1); (void)v;
    Node *n = parse_expr_str(t, 0); if (!n || has_any_var(n)) return 0; *out = n; return 1;
}

/* ---------- entry point ---------- */
static int cmp_dbl_(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static void mt_show(Sb *o, const char *label, Node *n) { char *s = node_str(n); sb_addf(o, "%s %s", label, s); free(s); }
static int mt_solve(Node *e, char v, Sb *o, const char *ex) {   /* e == 0 */
    Poly P; double re[PMAX], im[PMAX]; Node *g = simp(e);
    if (p_from(g, v, &P) && P.d >= 1) {
        p_trim(&P); roots_durand_kerner(&P, re, im); int n = P.d, any = 0; Sb r; sb_init(&r);
        double rr[PMAX]; int nrr = 0; for (int i = 0; i < n; i++) { if (fabs(im[i]) > 1e-7) continue; int dup = 0; for (int j = 0; j < nrr; j++) if (fabs(rr[j] - re[i]) < 1e-6) dup = 1; if (!dup) rr[nrr++] = re[i]; }
        qsort(rr, (size_t)nrr, sizeof(double), cmp_dbl);
        for (int i = 0; i < nrr; i++) { if (any) sb_add(&r, ", "); any = 1; sb_addf(&r, "%c = ", v); if (!recognize(rr[i], &r, 1e-9)) fmt_val(&r, rr[i]); }
        int cplx = 0; for (int i = 0; i < n; i++) if (fabs(im[i]) > 1e-7) cplx++;
        if (any) { sb_addf(o, "%s %s", mt_open(ex), r.s); if (cplx) sb_add(o, " (the other roots be complex, fam)"); }
        else sb_addf(o, "%s no real solutions, fam, the roots be complex", mt_open(ex));
        sb_free(&r); return 1; }
    double rt[64]; int nr = numeric_roots(g, v, -100, 100, rt, 64); if (!nr) return 0;
    sb_addf(o, "%s ", mt_open(ex)); for (int i = 0; i < nr && i < 8; i++) { if (i) sb_add(o, ", "); sb_addf(o, "%c = ", v); if (!recognize(rt[i], o, 1e-9)) fmt_val(o, rt[i]); }
    sb_add(o, " (numerically, on -100 to 100)"); return 1;
}
/* returns 1 when it solved something; 0 for concept questions and anything it cannot parse */
static int math_try(const char *text, Sb *out) {
    char *q = math_norm(text); char *s = q; int ok = 0;
    if (setjmp(cas_jb)) { cas_reset(); free(q); return 0; }
    enum { K_NONE, K_DIFF, K_INT, K_LIM, K_SOLVE, K_EXPAND, K_SIMP } k = K_NONE; char *w = mt_trim(s);
    int concept = 0; { static const char *C[] = {"what is a ", "what is the ", "what are ", "what does ", "explain ", "define ", "why ", "who ", "when ", "meaning of ", "how does ", "how do i ", "tell me about "};
        for (int i = 0; i < RG_ARRLEN(C); i++) if (!strncmp(w, C[i], strlen(C[i]))) concept = 1; }
    const char *hasd = find_w(w, "derivative"), *hasdiff = find_w(w, "differentiate"), *hasint = find_w(w, "integral"), *hasan = find_w(w, "antiderivative"), *hasintg = find_w(w, "integrate");
    const char *haslim = find_w(w, "limit"), *hassol = find_w(w, "solve"), *hasexp = find_w(w, "expand"), *hasroot = find_w(w, "roots");
    char var = 0; char *arg = NULL; Node *at = NULL; double lo = 0, hi = 0; int definite = 0; Node *nlo = NULL, *nhi = NULL; int order = 1; char limdir = 0;
    char *buf = xstrdup(w); char *b = buf;
    if (hasd || hasdiff || strstr(b, "d/dx") || strstr(b, "d/dt") || strstr(b, "d/dy")) {
        if (concept && !strpbrk(b, "0123456789^*+-/(") ) { free(buf); free(q); return 0; } k = K_DIFF;
        if (find_w(b, "second")) order = 2; else if (find_w(b, "third")) order = 3; if (strstr(b, "2nd")) order = 2; if (strstr(b, "3rd")) order = 3;
        char *ex = NULL; if ((ex = strstr(b, "d/dx"))) { var = 'x'; ex += 4; } else if ((ex = strstr(b, "d/dt"))) { var = 't'; ex += 4; } else if ((ex = strstr(b, "d/dy"))) { var = 'y'; ex += 4; }
        if (!ex) { const char *p = find_w(b, hasd ? "derivative" : "differentiate"); ex = (char *)p + strlen(hasd ? "derivative" : "differentiate"); }
        char *wrt = strstr(ex, "with respect to"); if (wrt) { char *vv = wrt + 15; while (*vv == ' ') vv++; if (isalpha((unsigned char)*vv) && !isalpha((unsigned char)vv[1])) var = *vv; *wrt = 0; }
        char *atp = (char *)find_w(ex, "at"); if (atp) { *atp = 0; Node *pn = NULL; if (parse_point(atp + 2, var, &pn)) at = pn; }
        arg = strip_fillers(ex);
    } else if (hasint || hasan || hasintg || strstr(b, "\xe2\x88\xab") || find_w(b, "integral")) {
        if (concept && !strpbrk(b, "0123456789^*+-/(")) { free(buf); free(q); return 0; } k = K_INT;
        char *ex = (char *)(hasint ? find_w(b, "integral") : hasan ? find_w(b, "antiderivative") : find_w(b, "integrate")); ex += strlen(hasint ? "integral" : hasan ? "antiderivative" : "integrate");
        char *from = strstr(ex, " from "), *bt = strstr(ex, " between ");
        if (from || bt) { char *lp = from ? from + 6 : bt + 9; char *to = strstr(lp, " to "), *an = strstr(lp, " and "); char *sep = to ? to : an; if (sep) { int sl = to ? 4 : 5; char *hp = sep + sl; *sep = 0; Node *a1 = parse_expr_str(mt_trim(lp), 0), *b1 = parse_expr_str(mt_trim(hp), 0);
            if (a1 && b1 && !has_any_var(a1) && !has_any_var(b1)) { nlo = a1; nhi = b1; definite = 1; (void)lo; (void)hi; } if (from) *from = 0; else *bt = 0; } }
        char *dx = strstr(ex, "dx"); (void)dx; arg = ex;
    } else if (haslim) {
        if (concept && !strpbrk(b, "0123456789^*+-/(")) { free(buf); free(q); return 0; } k = K_LIM;
        char *ex = (char *)find_w(b, "limit") + 5; { char *lead = ex; while (*lead == ' ') lead++; if (!strncmp(lead, "as ", 3)) { char *of = strstr(lead, " of "); if (of) { size_t cl = (size_t)(of - lead); char *tmp = (char *)xmalloc(strlen(lead) + 16); snprintf(tmp, strlen(lead) + 16, "%s as %.*s", of + 4, (int)cl - 3, lead + 3); strcpy(ex, tmp); free(tmp); } } } char *ap = strstr(ex, "->"); char *ap2 = ap ? NULL : (char *)find_w(ex, "approaches"); char *ap3 = (!ap && !ap2) ? (char *)find_w(ex, "as") : NULL;
        char *pt = ap ? ap + 2 : ap2 ? ap2 + 10 : ap3 ? ap3 + 2 : NULL; if (!pt) { free(buf); free(q); return 0; }
        char *vp = ap ? ap - 1 : (ap2 ? ap2 - 2 : ap3 + 3); (void)vp; var = 'x';
        { char *t = ap ? ap : ap2 ? ap2 : ap3; char *u = t; while (u > ex && u[-1] == ' ') u--; if (u > ex && isalpha((unsigned char)u[-1])) var = u[-1]; }
        char *sp = pt; while (*sp == ' ') sp++; char *pe = sp + strlen(sp); while (pe > sp && (pe[-1] == '+' || pe[-1] == '-') && pe - 1 > sp && !isdigit((unsigned char)pe[-2]) ) { limdir = pe[-1]; pe--; } if (limdir) *pe = 0;
        { size_t l = strlen(sp); if (l > 1 && (sp[l - 1] == '+' || sp[l - 1] == '-') && (isdigit((unsigned char)sp[l - 2]) || isalpha((unsigned char)sp[l - 2]))) { limdir = sp[l - 1]; sp[l - 1] = 0; } }
        Node *an = NULL; char *spt = mt_trim(sp); int inf = 0; if (!strcmp(spt, "inf") || !strcmp(spt, "infinity") || !strcmp(spt, "+inf")) inf = 1; else if (!strcmp(spt, "-inf") || !strcmp(spt, "-infinity")) inf = -1;
        else { an = parse_expr_str(spt, 0); if (!an || has_any_var(an)) { free(buf); free(q); return 0; } }
        char *cut = ap ? ap : ap2 ? ap2 : ap3; while (cut > ex && cut[-1] == ' ') cut--; if (cut > ex && isalpha((unsigned char)cut[-1]) && (cut - 1 == ex || !isalpha((unsigned char)cut[-2]))) cut--; *cut = 0;
        { size_t el = strlen(ex); while (el && ex[el - 1] == ' ') ex[--el] = 0; static const char *TW[] = {" as", " when", " where", " for"}; for (int z = 0; z < 4; z++) { size_t tl = strlen(TW[z]); el = strlen(ex); if (el >= tl && !strcmp(ex + el - tl, TW[z])) { ex[el - tl] = 0; break; } } }
        char *fe = strip_fillers(ex); Node *f = parse_expr_str(fe, 0); if (!f) { free(buf); free(q); return 0; }
        Node *res = NULL; Lim L; char vs[3] = {var, 0, 0}; (void)vs;
        if (inf) { L = limit_numeric(f, var, 0, 0, inf); }
        else { if (!limdir && limit_exact(f, var, evalf(an, (double[256]){0}), an, 4, &res)) { { char *as_ = node_str(an); sb_addf(out, "%s the limit as %c -> %s is ", mt_open(fe), var, as_); free(as_); } add_val(out, res); sb_addc(out, '.'); free(buf); free(q); cas_reset(); return 1; }
            L = limit_numeric(f, var, evalf(an, (double[256]){0}), limdir == '+' ? 1 : limdir == '-' ? -1 : 0, 0); }
        char *ps = inf ? xstrdup(inf > 0 ? "infinity" : "-infinity") : node_str(an);
        if (L.kind == 0) { Sb r; sb_init(&r); if (!recognize(L.val, &r, 2e-7)) fmt_val(&r, L.val); sb_addf(out, "%s the limit as %c -> %s%s is %s", mt_open(fe), var, ps, limdir ? (limdir == '+' ? "+" : "-") : "", r.s); sb_free(&r); }
        else if (L.kind == 1 || L.kind == -1) sb_addf(out, "%s the limit as %c -> %s%s heads to %sinfinity, fam", mt_open(fe), var, ps, limdir ? (limdir == '+' ? "+" : "-") : "", L.kind < 0 ? "-" : "");
        else sb_addf(out, "%s the limit as %c -> %s%s doth not exist, fam (the sides disagree or it oscillates)", mt_open(fe), var, ps, limdir ? (limdir == '+' ? "+" : "-") : "");
        sb_addc(out, '.'); free(ps); free(buf); free(q); cas_reset(); return 1;
    } else if (hassol || hasroot || (strchr(b, '=') && !concept && (find_w(b, "for x") || find_w(b, "find x")))) {
        if (concept && !strchr(b, '=')) { free(buf); free(q); return 0; } k = K_SOLVE;
        const char *kw = hassol ? "solve" : hasroot ? "roots" : "find"; char *ex = (char *)find_w(b, kw); ex = ex ? ex + strlen(kw) : b; arg = ex;
    } else if (find_w(b, "simplify") && !concept) { k = K_SIMP; arg = (char *)find_w(b, "simplify") + 8; }
    else if (hasexp) { if (concept) { free(buf); free(q); return 0; } k = K_EXPAND; arg = (char *)find_w(b, "expand") + 6; }
    else { free(buf); free(q); return 0; }
    if (!arg) { free(buf); free(q); return 0; }
    char *fe = strip_fillers(arg); { char *fv = strstr(fe, " for "); if (fv) *fv = 0; }
    if (k == K_INT) { char vv = 0; strip_dx(fe, &vv); if (vv) var = vv; fe = mt_trim(fe); }
    char *eq = k == K_SOLVE ? strchr(fe, '=') : NULL; Node *e;
    if (eq) { *eq = 0; Node *l = parse_expr_str(mt_trim(fe), 0), *r = parse_expr_str(mt_trim(eq + 1), 0); if (!l || !r) { free(buf); free(q); cas_reset(); return 0; } e = simp(sub2(l, r)); }
    else { e = parse_expr_str(fe, 0); if (!e) { free(buf); free(q); cas_reset(); return 0; } }
    if (k == K_SOLVE && !eq) { /* "solve x^2-4" means x^2-4=0 */ }
    if (!has_any_var(e) && k != K_SOLVE) { if (k == K_DIFF) { sb_addf(out, "%s the derivative of a constant be 0, fam.", mt_open(fe)); free(buf); free(q); cas_reset(); return 1; } if (k == K_INT && !definite) { free(buf); free(q); cas_reset(); return 0; } }
    char v = pick_var(e, var);
    switch (k) {
    case K_DIFF: { Node *d = tidy(sdiff(e, v, order), v);
        if (at) { Node *val = simp(subst_var(d, v, at)); char *ps = node_str(at); char *es0 = node_str(e); sb_addf(out, "%s the %sderivative of %s at %c = %s is ", mt_open(fe), order == 2 ? "second " : order == 3 ? "third " : "", es0, v, ps); free(es0); free(ps); add_val(out, val); }
        else { char *es = node_str(e); sb_addf(out, "%s the %sderivative of %s is ", mt_open(fe), order == 2 ? "second " : order == 3 ? "third " : "", es); free(es); char *ds = node_str(d); sb_add(out, ds); free(ds); } ok = 1; break; }
    case K_INT: { Node *F = antiderivative(e, v); char *es = node_str(e);
        if (!F) { if (definite) { int bad = 0; double a = evalf(nlo, (double[256]){0}), bb = evalf(nhi, (double[256]){0}); double val = num_integral(e, v, a, bb, &bad); if (!bad && isfinite(val)) { Sb r; sb_init(&r); if (!recognize(val, &r, 1e-9)) fmt_val(&r, val); sb_addf(out, "%s the definite integral of %s is about %s (done numerically, fam)", mt_open(fe), es, r.s); sb_free(&r); ok = 1; } } free(es); break; }
        char *Fs = node_str(F);
        if (definite) { Node *hiv = simp(subst_var(F, v, nhi)), *lov = simp(subst_var(F, v, nlo)); Node *val = simp(sub2(hiv, lov)); char *a = node_str(nlo), *bb = node_str(nhi); sb_addf(out, "%s the integral of %s from %s to %s is ", mt_open(fe), es, a, bb); add_val(out, val); free(a); free(bb); }
        else sb_addf(out, "%s the integral of %s is %s + C", mt_open(fe), es, Fs);
        free(es); free(Fs); ok = 1; break; }
    case K_SOLVE: { char vv = pick_var(e, var); ok = mt_solve(e, vv, out, fe); break; }
    case K_SIMP: { Node *x = tidy(e, pick_var(e, var)); mt_show(out, "Simplified, fam:", x); ok = 1; break; }
    case K_EXPAND: { Node *x = simp(expand(e)); mt_show(out, "Expanded, fam:", x); ok = 1; break; }
    default: break; }
    free(buf); free(q); cas_reset();
    if (ok) sb_addc(out, '.');
    return ok;
}
#endif
