/* Built-in tools (no network needed): sums, percentages, unit conversion, clock, coin, dice.
 * Ported from the web version; replies are written directly in Reggie's voice. */
#ifndef RG_TOOLS_H
#define RG_TOOLS_H
#include "text.h"

/* ---------- tiny string utilities ---------- */
static char *str_repl(const char *s, const char *from, const char *to) { /* replace all, returns malloc'd */
    size_t fl = strlen(from), tl = strlen(to); Sb o; sb_init(&o);
    if (!fl) { sb_add(&o, s); return o.s; }
    for (const char *p = s; *p;) { if (!strncmp(p, from, fl)) { sb_addn(&o, to, tl); p += fl; } else sb_addc(&o, *p++); }
    return o.s;
}
static char *lower_copy(const char *s) { char *c = xstrdup(s); lower_ascii(c); return c; }
static void str_apply(char **s, const char *from, const char *to) { char *n = str_repl(*s, from, to); free(*s); *s = n; }
static void collapse_ws(char *s) { char *w = s; int sp = 0; for (char *r = s; *r; r++) { if (isspace((unsigned char)*r)) { sp = 1; continue; } if (sp && w != s) *w++ = ' '; sp = 0; *w++ = *r; } *w = 0; }
static void fmt_num(char *buf, size_t cap, double v, int prec) { snprintf(buf, cap, "%.*g", prec, v); }

/* ---------- expression evaluator: + - * / ^ ( ) sqrt( ) ---------- */
typedef struct { const char *s; int i, err, depth; } EP;
static void ep_ws(EP *p) { while (p->s[p->i] == ' ') p->i++; }
static double ep_add(EP *p);
static double ep_atom(EP *p) {
    ep_ws(p);
    if (++p->depth > 100) { p->err = 1; return 0; }
    double v = 0;
    if (p->s[p->i] == '(') { p->i++; v = ep_add(p); ep_ws(p); if (p->s[p->i] != ')') p->err = 1; else p->i++; }
    else if (!strncmp(p->s + p->i, "sqrt(", 5)) { p->i += 5; v = ep_add(p); ep_ws(p); if (p->s[p->i] != ')') p->err = 1; else { p->i++; v = sqrt(v); } }
    else if (isdigit((unsigned char)p->s[p->i]) || p->s[p->i] == '.') { char *end; v = strtod(p->s + p->i, &end); if (end == p->s + p->i) p->err = 1; else p->i = (int)(end - p->s); }
    else p->err = 1;
    p->depth--; return v;
}
static double ep_un(EP *p);
static double ep_pow(EP *p) { double b = ep_atom(p); ep_ws(p); if (p->s[p->i] == '^') { p->i++; return pow(b, ep_un(p)); } return b; }
static double ep_un(EP *p) { ep_ws(p); if (p->err) return 0; if (p->s[p->i] == '-') { p->i++; return -ep_un(p); } if (p->s[p->i] == '+') { p->i++; return ep_un(p); } return ep_pow(p); }
static double ep_mul(EP *p) { double v = ep_un(p); for (;;) { ep_ws(p); char c = p->s[p->i]; if (p->err) return v; if (c == '*') { p->i++; v *= ep_un(p); } else if (c == '/') { p->i++; v /= ep_un(p); } else return v; } }
static double ep_add(EP *p) { double v = ep_mul(p); for (;;) { ep_ws(p); char c = p->s[p->i]; if (p->err) return v; if (c == '+') { p->i++; v += ep_mul(p); } else if (c == '-') { p->i++; v -= ep_mul(p); } else return v; } }
static int eval_expr(const char *s, double *out) { EP p = {s, 0, 0, 0}; double v = ep_add(&p); ep_ws(&p); if (p.err || s[p.i]) return 0; *out = v; return 1; }

/* ---------- percent: "15% of 80" ---------- */
static int tool_percent(const char *q, Sb *out) {
    const char *pc = strchr(q, '%'); if (!pc) return 0;
    const char *b = pc; while (b > q && (b[-1] == ' ')) b--;
    const char *st = b; while (st > q && (isdigit((unsigned char)st[-1]) || st[-1] == '.')) st--;
    if (st == b) return 0; if (st > q && st[-1] == '-') st--;
    double a = strtod(st, NULL); const char *r = pc + 1; while (*r == ' ') r++;
    if (strncmp(r, "of", 2)) return 0; r += 2; while (*r == ' ') r++;
    char *end; double c = strtod(r, &end); if (end == r) return 0;
    char na[40], nb[40], nr[40]; fmt_num(na, sizeof na, a, 12); fmt_num(nb, sizeof nb, c, 12); fmt_num(nr, sizeof nr, a / 100.0 * c, 12);
    sb_addf(out, "Mans did the sums: %s%% of %s = %s. Bare easy, dun know.", na, nb, nr); return 1;
}

/* ---------- calculator ---------- */
static int tool_calc(const char *q0, Sb *out) {
    char *e = lower_copy(q0);
    static const char *DROP[] = {"what's", "what\xe2\x80\x99s", "what is", "how much is", "calculate", "calc", "compute", "equals", "?", "="};
    for (int i = 0; i < 10; i++) str_apply(&e, DROP[i], " ");
    str_apply(&e, "multiplied by", "*"); str_apply(&e, "times", "*"); str_apply(&e, "\xc3\x97", "*");
    str_apply(&e, "divided by", "/"); str_apply(&e, "\xc3\xb7", "/"); str_apply(&e, "over", "/");
    str_apply(&e, "to the power of", "^"); str_apply(&e, "**", "^"); str_apply(&e, "squared", "^2"); str_apply(&e, "cubed", "^3");
    str_apply(&e, "plus", "+"); str_apply(&e, "minus", "-");
    /* digit x digit -> digit*digit */
    for (char *p = e; *p; p++) if (*p == 'x') { char *a = p; while (a > e && a[-1] == ' ') a--; char *b = p + 1; while (*b == ' ') b++; if (a > e && isdigit((unsigned char)a[-1]) && isdigit((unsigned char)*b)) *p = '*'; }
    /* square root of N -> sqrt(N) */
    for (int pass = 0; pass < 2; pass++) {
        const char *key = pass ? "sqrt of " : "square root of ", *f = strstr(e, key);
        while (f) { const char *n = f + strlen(key); char *end; strtod(n, &end); if (end == n) break;
            Sb t; sb_init(&t); sb_addn(&t, e, (size_t)(f - e)); sb_add(&t, "sqrt("); sb_addn(&t, n, (size_t)(end - n)); sb_addc(&t, ')'); sb_add(&t, end); free(e); e = t.s; f = strstr(e, key); }
    }
    collapse_ws(e);
    int ok = *e != 0, hasop = 0, hassq = strstr(e, "sqrt") != NULL;
    for (const char *p = e; *p && ok; ) { if (!strncmp(p, "sqrt", 4)) { p += 4; continue; } if (!(isdigit((unsigned char)*p) || strchr(" +-*/^().", *p))) ok = 0; p++; }
    if (ok) for (const char *p = e; *p; p++) if ((isdigit((unsigned char)*p) || *p == ')') ) { const char *r = p + 1; while (*r == ' ') r++; if (*r && strchr("+-*/^", *r)) hasop = 1; }
    if (!ok || !(hasop || hassq)) { free(e); return 0; }
    double v; int good = eval_expr(e, &v);
    if (!good) { if (hassq && strstr(e, "sqrt(-")) { sb_add(out, "A square root of a negative? That needeth imaginary numbers, fam, and mans keepeth it real."); free(e); return 1; } free(e); return 0; }
    if (isnan(v)) { if (strstr(e, "sqrt(-")) { sb_add(out, "A square root of a negative? That needeth imaginary numbers, fam, and mans keepeth it real."); free(e); return 1; } free(e); return 0; }
    if (!isfinite(v)) { sb_add(out, "Divide by zero?! Mans refuseth, fam. Even the TTC cannot run that route."); free(e); return 1; }
    Sb shown; sb_init(&shown);
    for (const char *p = e; *p; p++) { if (*p == '*') sb_add(&shown, "\xc3\x97"); else if (*p == '/') sb_add(&shown, "\xc3\xb7"); else sb_addc(&shown, *p); }
    char num[48]; fmt_num(num, sizeof num, v, 12); sb_addf(out, "Aye, fam: %s = %s.", shown.s, num); sb_free(&shown); free(e); return 1;
}

/* ---------- unit conversion ---------- */
typedef struct { const char *n; char cls; double f; } Unit;
static const Unit UNITS[] = {
    {"km", 'L', 1000}, {"kilometre", 'L', 1000}, {"kilometer", 'L', 1000}, {"m", 'L', 1}, {"metre", 'L', 1}, {"meter", 'L', 1}, {"cm", 'L', .01}, {"centimetre", 'L', .01}, {"centimeter", 'L', .01},
    {"mm", 'L', .001}, {"millimetre", 'L', .001}, {"millimeter", 'L', .001}, {"mi", 'L', 1609.344}, {"mile", 'L', 1609.344}, {"ft", 'L', .3048}, {"foot", 'L', .3048}, {"feet", 'L', .3048},
    {"in", 'L', .0254}, {"inch", 'L', .0254}, {"inche", 'L', .0254}, {"yd", 'L', .9144}, {"yard", 'L', .9144},
    {"kg", 'M', 1}, {"kilogram", 'M', 1}, {"g", 'M', .001}, {"gram", 'M', .001}, {"lb", 'M', .45359237}, {"pound", 'M', .45359237}, {"oz", 'M', .028349523125}, {"ounce", 'M', .028349523125},
    {"tonne", 'M', 1000}, {"l", 'V', 1}, {"litre", 'V', 1}, {"liter", 'V', 1}, {"ml", 'V', .001}, {"gallon", 'V', 3.785411784}, {"cup", 'V', .2365882365},
    {"c", 'T', 0}, {"celsius", 'T', 0}, {"f", 'T', 0}, {"fahrenheit", 'T', 0}, {"kelvin", 'T', 0}, {"k", 'T', 0},
    {"mph", 'S', .44704}, {"kph", 'S', .2777777778}, {"kmh", 'S', .2777777778},
    {"second", 'D', 1}, {"sec", 'D', 1}, {"minute", 'D', 60}, {"min", 'D', 60}, {"hour", 'D', 3600}, {"hr", 'D', 3600}, {"day", 'D', 86400}, {"week", 'D', 604800},
};
#define NUNITS ((int)(sizeof(UNITS) / sizeof(UNITS[0])))
static const Unit *unit_find(const char *w) {
    char b[32]; snprintf(b, sizeof b, "%s", w);
    for (int pass = 0; pass < 2; pass++) { for (int i = 0; i < NUNITS; i++) if (!strcmp(UNITS[i].n, b)) return &UNITS[i]; size_t n = strlen(b); if (n > 1 && b[n - 1] == 's') b[n - 1] = 0; else break; }
    return NULL;
}
static double temp_to_c(const char *u, double x) { if (!strcmp(u, "f") || !strcmp(u, "fahrenheit")) return (x - 32) * 5 / 9; if (!strcmp(u, "k") || !strcmp(u, "kelvin")) return x - 273.15; return x; }
static double temp_from_c(const char *u, double c) { if (!strcmp(u, "f") || !strcmp(u, "fahrenheit")) return c * 9 / 5 + 32; if (!strcmp(u, "k") || !strcmp(u, "kelvin")) return c + 273.15; return c; }
static int tool_units(const char *q0, Sb *out) {
    char *q = lower_copy(q0); str_apply(&q, "\xc2\xb0", ""); str_apply(&q, "degrees", " "); str_apply(&q, "degree", " ");
    Sb s; sb_init(&s);                                        /* split digits from letters: "20c" -> "20 c" */
    for (char *p = q; *p; p++) { char c = *p; if (p > q && isdigit((unsigned char)p[-1]) && isalpha((unsigned char)c)) sb_addc(&s, ' '); sb_addc(&s, (isalnum((unsigned char)c) || c == '.' || c == '-') ? c : ' '); }
    free(q); char *w[32]; int n = 0; for (char *t = strtok(s.s, " "); t && n < 32; t = strtok(NULL, " ")) w[n++] = t;
    int res = 0;
    for (int i = 0; i + 3 < n && !res; i++) {
        char *end; double x = strtod(w[i], &end); if (*end || end == w[i]) continue;
        if (strcmp(w[i + 2], "to") && strcmp(w[i + 2], "in") && strcmp(w[i + 2], "into")) continue;
        const Unit *a = unit_find(w[i + 1]), *b = unit_find(w[i + 3]); if (!a || !b || a->cls != b->cls) continue;
        double v; if (a->cls == 'T') { char ua[16], ub[16]; snprintf(ua, sizeof ua, "%s", w[i + 1]); snprintf(ub, sizeof ub, "%s", w[i + 3]); v = temp_from_c(ub, temp_to_c(ua, x)); } else v = x * a->f / b->f;
        char nx[40], nv[40]; fmt_num(nx, sizeof nx, x, 12); fmt_num(nv, sizeof nv, v, 6);
        sb_addf(out, "Mans converted it: %s %s = %s %s, fam.", nx, w[i + 1], nv, w[i + 3]); res = 1;
    }
    sb_free(&s); return res;
}

/* ---------- clock, coin, dice ---------- */
static int tool_misc(const char *q0, Rng *rng, Sb *out, const char **tag) {
    char *q = lower_copy(q0); int res = 0;
    static const char *TIME[] = {"what time is it", "what's the time", "what\xe2\x80\x99s the time", "what is the time", "current time", "what day is it", "what is today", "today's date", "today\xe2\x80\x99s date",
                                 "what's the date", "what\xe2\x80\x99s the date", "what is the date", "what date is it", "whats the time", "whats the date"};
    for (int i = 0; i < 15 && !res; i++) if (strstr(q, TIME[i])) {
        time_t t = time(NULL); struct tm *tm = localtime(&t); char tb[64], db[96]; strftime(tb, sizeof tb, "%I:%M %p", tm); strftime(db, sizeof db, "%A, %B %d, %Y", tm);
        const char *tp = tb[0] == '0' ? tb + 1 : tb; char *dd = strstr(db, " 0"); if (dd) memmove(dd + 1, dd + 2, strlen(dd + 2) + 1);
        sb_addf(out, "By thy device's clock it is %s on %s, fam.", tp, db); *tag = "Device clock"; res = 1; }
    if (!res && (strstr(q, "flip a coin") || strstr(q, "coin flip") || strstr(q, "toss a coin") || strstr(q, "heads or tails"))) {
        sb_addf(out, "Mans flippeth the coin... %s!", rng_f(rng) < 0.5 ? "heads" : "tails"); *tag = "Coin"; res = 1; }
    if (!res) { const char *r = strstr(q, "roll "); if (r) { r += 5; if (!strncmp(r, "a ", 2)) r += 2; else if (!strncmp(r, "an ", 3)) r += 3; else if (!strncmp(r, "the ", 4)) r += 4;
        int sides = 0; if (!strncmp(r, "die", 3) || !strncmp(r, "dice", 4)) sides = 6; else if (r[0] == 'd' && isdigit((unsigned char)r[1])) sides = atoi(r + 1);
        if (sides >= 2 && sides <= 1000) { sb_addf(out, "Mans rolleth a d%d... %d!", sides, 1 + rng_i(rng, sides)); *tag = "Dice"; res = 1; } } }
    free(q); return res;
}

/* returns 1 and fills out/tag when a tool handled the message */
static int tool_try(const char *text, Rng *rng, Sb *out, const char **tag) {
    char *q = lower_copy(text);
    /* strip thousands separators: 1,000 -> 1000 */
    for (char *p = q; *p; p++) if (*p == ',' && p > q && isdigit((unsigned char)p[-1]) && isdigit((unsigned char)p[1]) && isdigit((unsigned char)p[2]) && isdigit((unsigned char)p[3]) && !isdigit((unsigned char)p[4])) *p = ' ';
    { char *w = q; for (char *r = q; *r; r++) { if (*r == ' ' && r > q && isdigit((unsigned char)r[-1]) && r[1] && isdigit((unsigned char)r[1]) && 0) continue; *w++ = *r; } *w = 0; }
    int res = 0;
    if (tool_percent(q, out)) { *tag = "Built-in calculator"; res = 1; }
    else if (tool_calc(q, out)) { *tag = "Built-in calculator"; res = 1; }
    else if (tool_units(q, out)) { *tag = "Unit converter"; res = 1; }
    else res = tool_misc(q, rng, out, tag);
    free(q); return res;
}
#endif