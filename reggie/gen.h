/* Tiny generative layer: word trigram LM over pack text for connective tissue.
 * Not a frontier transformer — a grounded Markov-style model so replies stay on facts
 * but are not pure copy-paste of pack sentences. Pure C, no deps. */
#ifndef RG_GEN_H
#define RG_GEN_H
#include "text.h"

#define GEN_VOC 4096
#define GEN_HASH 65536
typedef struct {
    char voc[GEN_VOC][TOK_LEN]; int nvoc;
    int *next; /* GEN_HASH buckets of (w1,w2)->count lists encoded compactly */
    int *cnt;
    int nent, cap;
    Rng rng;
} GenLM;

static unsigned gen_h2(const char *a, const char *b) {
    return hmix(fnv32(a) ^ (fnv32(b) * 0x9e3779b9u)) & (GEN_HASH - 1);
}

static int gen_find(const GenLM *G, const char *w) {
    for (int i = 0; i < G->nvoc; i++) if (!strcmp(G->voc[i], w)) return i;
    return -1;
}
static int gen_vocab_id(GenLM *G, const char *w) {
    for (int i = 0; i < G->nvoc; i++) if (!strcmp(G->voc[i], w)) return i;
    if (G->nvoc >= GEN_VOC) return -1;
    strncpy(G->voc[G->nvoc], w, TOK_LEN - 1); G->voc[G->nvoc][TOK_LEN - 1] = 0;
    return G->nvoc++;
}

static void gen_add_trigram(GenLM *G, int a, int b, int c) {
    if (a < 0 || b < 0 || c < 0) return;
    if (G->nent >= G->cap) {
        G->cap = G->cap ? G->cap * 2 : 8192;
        G->next = (int *)xrealloc(G->next, (size_t)G->cap * 4 * sizeof(int));
        /* each entry: hslot chain via linear scan stored as flat a,b,c,cnt */
    }
    /* flat store: search */
    for (int i = 0; i < G->nent; i++) {
        int *e = G->next + i * 4;
        if (e[0] == a && e[1] == b && e[2] == c) { e[3]++; return; }
    }
    if (G->nent >= G->cap) return;
    int *e = G->next + G->nent * 4;
    e[0] = a; e[1] = b; e[2] = c; e[3] = 1; G->nent++;
}

static void gen_train_text(GenLM *G, const char *text) {
    Toks tk; tokenize(text, &tk);
    if (tk.n < 3) return;
    int ids[TOK_MAX];
    for (int i = 0; i < tk.n; i++) ids[i] = gen_vocab_id(G, tk.w[i]);
    for (int i = 0; i + 2 < tk.n; i++) gen_add_trigram(G, ids[i], ids[i+1], ids[i+2]);
}

static void gen_build(GenLM *G, const Pack *P, uint64_t seed) {
    memset(G, 0, sizeof *G); rng_seed(&G->rng, seed ^ 0xC0FFEE);
    G->cap = 16384; G->next = (int *)xmalloc((size_t)G->cap * 4 * sizeof(int)); G->nent = 0;
    for (int i = 0; i < P->nt; i++) if (P->t[i].body) gen_train_text(G, P->t[i].body);
    for (int i = 0; i < P->ni; i++) for (int j = 0; j < P->in[i].nsay; j++) gen_train_text(G, P->in[i].say[j]);
}

static void gen_free(GenLM *G) { free(G->next); memset(G, 0, sizeof *G); }

/* sample next word id given two previous; return -1 if none */
static int gen_sample_next(GenLM *G, int a, int b) {
    int tot = 0; for (int i = 0; i < G->nent; i++) { int *e = G->next + i * 4; if (e[0]==a && e[1]==b) tot += e[3]; }
    if (!tot) return -1;
    int r = (int)(rng_u64(&G->rng) % (uint64_t)tot), acc = 0;
    for (int i = 0; i < G->nent; i++) {
        int *e = G->next + i * 4; if (e[0]!=a || e[1]!=b) continue;
        acc += e[3]; if (r < acc) return e[2];
    }
    return -1;
}

/* Generate a short bridge phrase (up to maxw words) starting from two seed words found in context.
 * Falls back to empty if LM is weak. */
static void gen_bridge(GenLM *G, const char *seed_text, int maxw, Sb *out) {
    Toks tk; tokenize(seed_text, &tk);
    if (tk.n < 2 || G->nvoc < 10) return;
    int a = gen_find(G, tk.w[tk.n > 2 ? tk.n-2 : 0]);
    int b = gen_find(G, tk.w[tk.n-1]);
    /* prefer starting from mid sentence tokens that exist in voc */
    for (int try = 0; try < 3; try++) {
        int i0 = (int)(rng_u64(&G->rng) % (uint64_t)(tk.n > 1 ? tk.n - 1 : 1));
        int aa = gen_find(G, tk.w[i0]);
        int bb = gen_find(G, tk.w[i0 + 1 < tk.n ? i0 + 1 : i0]);
        if (aa >= 0 && bb >= 0) { a = aa; b = bb; break; }
    }
    if (a < 0 || b < 0) return;
    int started = 0;
    for (int n = 0; n < maxw; n++) {
        int c = gen_sample_next(G, a, b);
        if (c < 0) break;
        if (started) sb_addc(out, ' ');
        sb_add(out, G->voc[c]); started = 1;
        a = b; b = c;
        if (c >= 0 && (strchr(G->voc[c], '.') || strchr(G->voc[c], '!'))) break;
    }
}
#endif
