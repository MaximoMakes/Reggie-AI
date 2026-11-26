/* Lexical side of Reggie's brain: vocabulary, fuzzy spell-correction, phrase/keyword scoring, related topics.
 * The neural net and this scorer are fused later (log-linear: net logits + beta * lexical score). */
#ifndef RG_LEX_H
#define RG_LEX_H
#include "pack.h"

#define SMAP_CAP 65536
typedef struct { char (*key)[TOK_LEN]; int *val; int n; } SMap;
static void smap_init(SMap *m) { m->key = (char (*)[TOK_LEN])xcalloc(SMAP_CAP, TOK_LEN); m->val = (int *)xcalloc(SMAP_CAP, sizeof(int)); m->n = 0; }
static void smap_free(SMap *m) { free(m->key); free(m->val); m->key = NULL; m->val = NULL; m->n = 0; }
static int *smap_get(const SMap *m, const char *k) {
    unsigned h = hmix(fnv32(k)) & (SMAP_CAP - 1);
    while (m->key[h][0]) { if (!strcmp(m->key[h], k)) return &m->val[h]; h = (h + 1) & (SMAP_CAP - 1); }
    return NULL;
}
static int *smap_put(SMap *m, const char *k) {
    int *g = smap_get(m, k); if (g) return g;
    if (m->n > SMAP_CAP * 7 / 10) return NULL;
    unsigned h = hmix(fnv32(k)) & (SMAP_CAP - 1);
    while (m->key[h][0]) h = (h + 1) & (SMAP_CAP - 1);
    strncpy(m->key[h], k, TOK_LEN - 1); m->val[h] = 0; m->n++; return &m->val[h];
}

typedef struct {
    SMap vocab;                 /* surface words -> count (for spell-correction) */
    SMap dfq, dfa;              /* stemmed word -> #topics whose title/kw/phrases / answer contain it */
    char (*vlist)[TOK_LEN]; int *vcnt; int nv;
    int N;
} Lex;

typedef struct {
    char w[TOK_MAX][TOK_LEN];   /* corrected surface tokens */
    char st[TOK_MAX][TOK_LEN];  /* stemmed corrected tokens */
    int n, ncorr;
} QTok;

static void vocab_add(Lex *L, const char *w) { int *c = smap_put(&L->vocab, w); if (c) (*c)++; }
static void lex_build(Lex *L, const Pack *P) {
    memset(L, 0, sizeof *L); smap_init(&L->vocab); smap_init(&L->dfq); smap_init(&L->dfa); L->N = P->nt ? P->nt : 1;
    Toks tk;
    for (int i = 0; i < P->nt; i++) {
        const Topic *t = &P->t[i];
        tokenize(t->title, &tk); for (int j = 0; j < tk.n; j++) vocab_add(L, tk.w[j]);
        if (t->kwraw) { tokenize(t->kwraw, &tk); for (int j = 0; j < tk.n; j++) vocab_add(L, tk.w[j]); }
        if (t->phraw) { tokenize(t->phraw, &tk); for (int j = 0; j < tk.n; j++) vocab_add(L, tk.w[j]); }
        tokenize(t->body, &tk); for (int j = 0; j < tk.n; j++) vocab_add(L, tk.w[j]);
        /* document frequencies over (title + keywords + phrase words) and over answers */
        char seen[160][TOK_LEN]; int ns = 0;
        for (int j = 0; j < t->ntw; j++) { strcpy(seen[ns++], t->tw[j]); }
        for (int j = 0; j < t->nkw && ns < 150; j++) { int d = 0; for (int k = 0; k < ns; k++) if (!strcmp(seen[k], t->kw[j])) d = 1; if (!d) strcpy(seen[ns++], t->kw[j]); }
        for (int j = 0; j < t->nph && ns < 150; j++) for (int k = 0; k < t->ph[j].nt && ns < 150; k++) { int d = 0; for (int m = 0; m < ns; m++) if (!strcmp(seen[m], t->ph[j].t[k])) d = 1; if (!d) strcpy(seen[ns++], t->ph[j].t[k]); }
        for (int j = 0; j < ns; j++) { int *c = smap_put(&L->dfq, seen[j]); if (c) (*c)++; }
        for (int j = 0; j < t->naw; j++) { int *c = smap_put(&L->dfa, t->aw[j]); if (c) (*c)++; }
    }
    for (int i = 0; i < P->ni; i++) for (int j = 0; j < P->in[i].nex; j++) { tokenize(P->in[i].ex[j], &tk); for (int k = 0; k < tk.n; k++) vocab_add(L, tk.w[k]); }
    L->vlist = (char (*)[TOK_LEN])xmalloc((size_t)(L->vocab.n + 1) * TOK_LEN); L->vcnt = (int *)xmalloc((size_t)(L->vocab.n + 1) * sizeof(int)); L->nv = 0;
    for (int h = 0; h < SMAP_CAP; h++) if (L->vocab.key[h][0]) { strcpy(L->vlist[L->nv], L->vocab.key[h]); L->vcnt[L->nv++] = L->vocab.val[h]; }
}
static void lex_free(Lex *L) { smap_free(&L->vocab); smap_free(&L->dfq); smap_free(&L->dfa); free(L->vlist); free(L->vcnt); memset(L, 0, sizeof *L); }

/* tokenise + spell-correct (only for words not in the vocabulary) */
static void lex_prepare(const Lex *L, const char *query, QTok *q) {
    Toks t; tokenize(query, &t); q->n = 0; q->ncorr = 0;
    for (int i = 0; i < t.n; i++) {
        char w[TOK_LEN]; strcpy(w, t.w[i]); int len = (int)strlen(w);
        int known_form = 0; { char alt[TOK_LEN]; /* plural / inflected forms of a known word are not typos ("cars" -> "car") */
            if (len >= 4) { strcpy(alt, w); if (alt[len - 1] == 's') { alt[len - 1] = 0; known_form |= smap_get(&L->vocab, alt) != NULL; } if (len >= 5 && !strcmp(w + len - 2, "es")) { strcpy(alt, w); alt[len - 2] = 0; known_form |= smap_get(&L->vocab, alt) != NULL; } } }
        if (!smap_get(&L->vocab, w) && !known_form && len >= 4 && !isdigit((unsigned char)w[0])) {
            int maxd = len >= 8 ? 2 : 1, best = maxd + 1, bi = -1, ties = 0;
            for (int j = 0; j < L->nv; j++) {
                int d = osa_dist(w, L->vlist[j], maxd); if (d > maxd) continue;
                if (L->vlist[j][0] != w[0]) continue;   /* people rarely mistype the first letter: "onion" is not "union" */
                if (len == 4 && (int)strlen(L->vlist[j]) != 5) continue;
                if (d < best || (d == best && L->vcnt[j] > L->vcnt[bi])) { best = d; bi = j; ties = 0; }
                else if (d == best && strcmp(L->vlist[j], L->vlist[bi])) ties++;
            }
            if (bi >= 0 && ties <= 1 && best <= maxd) { strcpy(w, L->vlist[bi]); q->ncorr++; }
        }
        strcpy(q->w[q->n], w); stem_word(w, q->st[q->n]); q->n++;
    }
}
static int qset_has(const QTok *q, const char *stem) { for (int i = 0; i < q->n; i++) if (!strcmp(q->st[i], stem) && !is_stop(q->w[i])) return 1; return 0; }

/* lexical evidence for every topic (>=0, original-file scale: ~18 for a phrase hit, ~12 for a title hit) */
static void lex_scores(const Lex *L, const Pack *P, const QTok *q, float *out) {
    for (int i = 0; i < P->nt; i++) {
        const Topic *t = &P->t[i]; float sc = 0; int phit = 0;
        for (int j = 0; j < t->nph && !phit; j++) if (phrase_in(&t->ph[j], (char (*)[TOK_LEN])q->st, q->n)) phit = 1;
        if (phit) sc += 18;
        if (t->tp.nt && phrase_in(&t->tp, (char (*)[TOK_LEN])q->st, q->n)) sc += 12;
        /* title coverage: when every content word of the query is a title word, the person asked for exactly this subject
         * ("spaced repetition" -> "Learning and spaced repetition"), so it outranks a broader sibling that merely has a phrase hit.
         * Shorter titles (closer to the query) get slightly more; extra title words cost a little. */
        if (t->ntw) {
            char cs[TOK_MAX][TOK_LEN]; int nc = 0, allin = 1;
            for (int a = 0; a < q->n; a++) {
                if (is_stop(q->w[a])) continue;
                int dup = 0; for (int b = 0; b < nc; b++) if (!strcmp(cs[b], q->st[a])) dup = 1;
                if (!dup) strcpy(cs[nc++], q->st[a]);
            }
            for (int a = 0; a < nc && allin; a++) { int f = 0; for (int b = 0; b < t->ntw; b++) if (!strcmp(cs[a], t->tw[b])) f = 1; if (!f) allin = 0; }
            if (allin && nc >= 2) sc += 8.0f + 8.0f * (float)nc / (float)t->ntw;
        }
        for (int j = 0; j < t->ntw; j++) if (qset_has(q, t->tw[j])) sc += 2.2f;
        for (int j = 0; j < t->nkw; j++) if (qset_has(q, t->kw[j])) { int *d = smap_get(&L->dfq, t->kw[j]); sc += (float)log(1.0 + (double)L->N / (d && *d ? *d : 1)); }
        for (int j = 0; j < t->naw; j++) {
            if (!qset_has(q, t->aw[j])) continue;
            int tit = 0; for (int k = 0; k < t->ntw; k++) if (!strcmp(t->tw[k], t->aw[j])) tit = 1;
            for (int k = 0; k < t->nkw; k++) if (!strcmp(t->kw[k], t->aw[j])) tit = 1;
            if (tit) continue;
            int *d = smap_get(&L->dfa, t->aw[j]); sc += 0.3f * (float)log(1.0 + (double)L->N / (d && *d ? *d : 1));
        }
        out[i] = sc;
    }
}

/* related topics: TF-IDF cosine over answer/keyword/title words */
static void lex_related(const Lex *L, Pack *P) {
    int N = P->nt; if (N < 4) return;
    float *norm = (float *)xcalloc((size_t)N, sizeof(float)), *acc = (float *)xmalloc((size_t)N * sizeof(float));
    /* postings */
    SMap pm; smap_init(&pm); int **post = (int **)xcalloc(SMAP_CAP, sizeof(int *)); int *pn = (int *)xcalloc(SMAP_CAP, sizeof(int));
    #define POSTID(w) ((int)(smap_put(&pm, (w)) - pm.val))
    for (int i = 0; i < N; i++) {
        const Topic *t = &P->t[i]; float s = 0;
        for (int j = 0; j < t->naw; j++) { int *d = smap_get(&L->dfa, t->aw[j]); float w = (float)log(1.0 + (double)N / (d && *d ? *d : 1)); s += w * w;
            int id = POSTID(t->aw[j]); post[id] = (int *)xrealloc(post[id], (size_t)(pn[id] + 1) * sizeof(int)); post[id][pn[id]++] = i; }
        norm[i] = (float)sqrt(s) + 1e-6f;
    }
    for (int i = 0; i < N; i++) {
        const Topic *t = &P->t[i]; memset(acc, 0, (size_t)N * sizeof(float));
        for (int j = 0; j < t->naw; j++) {
            int *d = smap_get(&L->dfa, t->aw[j]); float w = (float)log(1.0 + (double)N / (d && *d ? *d : 1)); int id = POSTID(t->aw[j]);
            for (int k = 0; k < pn[id]; k++) acc[post[id][k]] += w * w;
        }
        for (int r = 0; r < 3; r++) {
            int b = -1; float bs = 0.0f;
            for (int j = 0; j < N; j++) { if (j == i || (r > 0 && j == P->t[i].rel[0]) || (r > 1 && j == P->t[i].rel[1])) continue;
                float s = acc[j] / (norm[i] * norm[j]);
                int shared = 0; for (int a = 0; a < t->nkw; a++) for (int c = 0; c < P->t[j].nkw; c++) if (!strcmp(t->kw[a], P->t[j].kw[c])) { shared++; break; }
                for (int a = 0; a < t->ntw; a++) for (int c = 0; c < P->t[j].ntw; c++) if (!strcmp(t->tw[a], P->t[j].tw[c])) shared++;
                s += 0.06f * (float)(shared > 4 ? 4 : shared) + (!strcmp(t->cat, P->t[j].cat) ? 0.04f : 0.0f);
                if (s > bs) { bs = s; b = j; } }
            P->t[i].rel[r] = bs > 0.06f ? b : -1;
        }
    }
    #undef POSTID
    for (int i = 0; i < SMAP_CAP; i++) free(post[i]);
    free(post); free(pn); smap_free(&pm); free(norm); free(acc);
}
#endif