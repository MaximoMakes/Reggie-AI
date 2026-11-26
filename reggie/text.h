/* Tokenising, light stemming and hashed n-gram featurisation shared by training and inference. */
#ifndef RG_TEXT_H
#define RG_TEXT_H
#include "common.h"

#define TOK_MAX 48
#define TOK_LEN 24
typedef struct { char w[TOK_MAX][TOK_LEN]; int n; } Toks;

static void tokenize(const char *s, Toks *t) {
    t->n = 0; char cur[TOK_LEN]; int cl = 0; const unsigned char *p = (const unsigned char *)s;
    for (;;) {
        int c = 0, end = (*p == 0);
        if (!end) c = fold_cp(utf8_dec(&p));
        if (c == '\'') continue;
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) { if (cl < TOK_LEN - 1) cur[cl++] = (char)c; }
        else { if (cl) { cur[cl] = 0; if (t->n < TOK_MAX) strcpy(t->w[t->n++], cur); cl = 0; } }
        if (end) break;
    }
}

/* ---- stop words ---- */
static int is_stop(const char *w) {
    static char tab[512][TOK_LEN]; static int init = 0;
    if (!init) {
        static const char *L = "the a an and or is are was were be been being what how why who whom do does did of to in on for with from me my your you i it this that tell explain "
            "about can could would should please there their they them he she we us our its into than then so if as at by but not no yes up out over more most some any each get got have has had will "
            "just also very much many whats hows lets let im ive id youre thats gonna want like know give need say said tellme show";
        char buf[1024]; strncpy(buf, L, sizeof buf - 1); buf[sizeof buf - 1] = 0;
        for (char *tk = strtok(buf, " "); tk; tk = strtok(NULL, " ")) {
            unsigned h = fnv32(tk) & 511;
            while (tab[h][0]) h = (h + 1) & 511;
            strncpy(tab[h], tk, TOK_LEN - 1);
        }
        init = 1;
    }
    unsigned h = fnv32(w) & 511;
    while (tab[h][0]) { if (!strcmp(tab[h], w)) return 1; h = (h + 1) & 511; }
    return 0;
}

/* ---- light stemming (same function on both sides, so consistency matters more than linguistics) ---- */
static void stem_word(const char *in, char *out) {
    static const char *ING_EXC[] = {"string", "spring", "during", "evening", "morning", "nothing", "something", "anything", "everything", "ceiling", "building", "bring", "pudding", "wedding", "sibling", NULL};
    int n = (int)strlen(in); strncpy(out, in, TOK_LEN - 1); out[TOK_LEN - 1] = 0; n = (int)strlen(out);
    int exc = 0; for (int i = 0; ING_EXC[i]; i++) if (!strcmp(out, ING_EXC[i])) exc = 1;
    if (!exc && n > 5 && !strcmp(out + n - 3, "ing")) { out[n - 3] = 0; n -= 3; if (n >= 3 && out[n - 1] == out[n - 2] && !strchr("aeioulsz", out[n - 1])) out[--n] = 0; }
    else if (n > 5 && !strcmp(out + n - 2, "ed")) { out[n - 2] = 0; n -= 2; if (n >= 3 && out[n - 1] == out[n - 2] && !strchr("aeioulsz", out[n - 1])) out[--n] = 0; }
    n = (int)strlen(out);
    /* -oes plurals of -o nouns ("volcanoes" -> "volcano"); a whitelist, because "shoes"/"canoes" must keep their e */
    { static const char *OES[] = {"volcanoes", "tomatoes", "potatoes", "heroes", "tornadoes", "echoes", "mosquitoes", "vetoes", "zeroes", "dominoes", "mangoes", "embargoes", NULL};
      for (int i = 0; OES[i]; i++) if (!strcmp(out, OES[i])) { out[n - 2] = 0; return; } }
    /* "eruption" -> "erupt", so a noun in the question still meets a verb in the pack (only long words: "region", "nation" stay whole) */
    if (n >= 8 && !strcmp(out + n - 3, "ion") && out[n - 4] != 'i' && out[n - 4] != 's') { out[n - 3] = 0; return; }
    if (n > 4 && !strcmp(out + n - 3, "ies")) { out[n - 3] = 'y'; out[n - 2] = 0; }
    else if (n > 4 && (ends_with(out, "ches") || ends_with(out, "shes") || ends_with(out, "xes") || ends_with(out, "sses") || ends_with(out, "zes"))) out[n - 2] = 0;
    else if (n > 3 && out[n - 1] == 's' && out[n - 2] != 's' && out[n - 2] != 'u' && out[n - 2] != 'i') out[n - 1] = 0;
}

/* ---- phrases (stemmed token sequences for contiguous matching) ---- */
#define PH_TOK 6
typedef struct { int nt; char t[PH_TOK][TOK_LEN]; } Phrase;
static void phrase_from_text(const char *txt, Phrase *p) {
    Toks t; tokenize(txt, &t); p->nt = 0;
    for (int i = 0; i < t.n && p->nt < PH_TOK; i++) stem_word(t.w[i], p->t[p->nt++]);
}
/* does phrase occur contiguously in stemmed sequence q[0..nq)? */
static int phrase_in(const Phrase *p, char q[][TOK_LEN], int nq) {
    if (p->nt == 0) return 0;
    for (int i = 0; i + p->nt <= nq; i++) { int ok = 1; for (int j = 0; j < p->nt; j++) if (strcmp(q[i + j], p->t[j])) { ok = 0; break; } if (ok) return 1; }
    return 0;
}

/* ---- hashed features: 3 fields = word unigrams | word bigrams | char 3-5 grams ---- */
#ifndef NB_BITS
#define NB_BITS 20          /* 1048576 buckets — ~100M+ params default */
#endif
#define NBUCK (1u << NB_BITS)
#define MAXF 512            /* more features for larger models */
typedef struct { uint32_t idx[3][MAXF]; int n[3]; } Feats;
static void feat_add(Feats *f, int fld, const char *s) { if (f->n[fld] < MAXF) f->idx[fld][f->n[fld]++] = hmix(fnv32(s)) & (NBUCK - 1); }
static void featurize(const char *text, Feats *f) {
    Toks t; tokenize(text, &t); f->n[0] = f->n[1] = f->n[2] = 0;
    char st[TOK_MAX][TOK_LEN], buf[72], w[TOK_LEN + 4];
    for (int i = 0; i < t.n; i++) stem_word(t.w[i], st[i]);
    for (int i = 0; i < t.n; i++) {
        snprintf(buf, sizeof buf, "u:%s", st[i]); feat_add(f, 0, buf);
        snprintf(buf, sizeof buf, "b:%s_%s", i ? st[i - 1] : "^", st[i]); feat_add(f, 1, buf);
        if (i == t.n - 1) { snprintf(buf, sizeof buf, "b:%s_$", st[i]); feat_add(f, 1, buf); }
        snprintf(w, sizeof w, "<%s>", t.w[i]); int L = (int)strlen(w);
        for (int n = 3; n <= 5; n++) for (int j = 0; j + n <= L; j++) {
            buf[0] = 'c'; buf[1] = ':'; memcpy(buf + 2, w + j, (size_t)n); buf[2 + n] = 0; feat_add(f, 2, buf);
        }
    }
}

/* ---- sentence helpers for the voice engine ---- */
static int is_vowel_start(const char *w) { return w && strchr("aeiouAEIOUhH", w[0]) && w[0]; }
#endif