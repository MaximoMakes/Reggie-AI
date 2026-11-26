/* Pack files: plain-text topics and intents. See pack/*.txt for the format.
 *   @topic Title      @cat sci|tech|math|hist|can|life|arts   @kw words   @ph phrase|phrase   body...
 *   @intent name      @mood happy|sad|neutral   @ex example | example   @say Reggie's reply (already in voice)   */
#ifndef RG_PACK_H
#define RG_PACK_H
#include "text.h"

#define MAXPH 24
#define MAXKW 40
#define MAXAW 256
typedef struct {
    char *title, *cat, *body, *kwraw, *phraw;
    Phrase ph[MAXPH]; int nph;
    Phrase tp;                         /* stemmed title tokens (leading "the" dropped) */
    char tw[12][TOK_LEN]; int ntw;     /* stemmed non-stop title words */
    char kw[MAXKW][TOK_LEN]; int nkw;  /* stemmed keywords */
    char aw[MAXAW][TOK_LEN]; int naw;  /* stemmed content words of the answer */
    int rel[3];
} Topic;
typedef struct { char *name; int mood; char **ex; int nex, cex; char **say; int nsay, csay; } Intent;
typedef struct { Topic *t; int nt, ct; Intent *in; int ni, ci; } Pack;

enum { MOOD_NEUTRAL = 0, MOOD_HAPPY = 1, MOOD_SAD = 2 };

static void strlist_add(char ***arr, int *n, int *cap, const char *s) {
    if (*n >= *cap) { *cap = *cap ? *cap * 2 : 8; *arr = (char **)xrealloc(*arr, (size_t)*cap * sizeof(char *)); }
    (*arr)[(*n)++] = xstrdup(s);
}
static void topic_finish(Topic *t) {
    Toks tk; char st[TOK_LEN];
    /* keywords */
    t->nkw = 0; if (t->kwraw) { tokenize(t->kwraw, &tk); for (int i = 0; i < tk.n && t->nkw < MAXKW; i++) { stem_word(tk.w[i], st); int dup = 0; for (int j = 0; j < t->nkw; j++) if (!strcmp(t->kw[j], st)) dup = 1; if (!dup) strcpy(t->kw[t->nkw++], st); } }
    /* phrases */
    t->nph = 0;
    if (t->phraw) { char *c = xstrdup(t->phraw); for (char *p = strtok(c, "|"); p && t->nph < MAXPH; p = strtok(NULL, "|")) { phrase_from_text(trim(p), &t->ph[t->nph]); if (t->ph[t->nph].nt) t->nph++; } free(c); }
    /* title */
    tokenize(t->title, &tk); t->tp.nt = 0; t->ntw = 0;
    for (int i = 0; i < tk.n; i++) {
        stem_word(tk.w[i], st);
        if (i == 0 && !strcmp(st, "the")) continue;
        if (t->tp.nt < PH_TOK) strcpy(t->tp.t[t->tp.nt++], st);
        if (!is_stop(tk.w[i]) && t->ntw < 12 && strcmp(st, "basic") && strcmp(st, "science")) strcpy(t->tw[t->ntw++], st);
    }
    /* answer content words */
    t->naw = 0; tokenize(t->body, &tk);
    for (int i = 0; i < tk.n; i++) {
        if (strlen(tk.w[i]) < 4 || is_stop(tk.w[i]) || isdigit((unsigned char)tk.w[i][0])) continue;
        stem_word(tk.w[i], st); int dup = 0; for (int j = 0; j < t->naw; j++) if (!strcmp(t->aw[j], st)) { dup = 1; break; }
        if (!dup && t->naw < MAXAW) strcpy(t->aw[t->naw++], st);
    }
    t->rel[0] = t->rel[1] = t->rel[2] = -1;
}

static void pack_parse(Pack *P, const char *text, const char *defcat) {
    char defc[16]; strncpy(defc, defcat ? defcat : "sci", 15); defc[15] = 0;
    Topic *cur = NULL; Intent *ci = NULL; Sb body; sb_init(&body); int pendingBreak = 0;
    const char *p = text;
#define FLUSH_TOPIC() do { if (cur) { while (body.n && (body.s[body.n-1]==' '||body.s[body.n-1]=='\n')) body.s[--body.n]=0; cur->body = xstrdup(body.s); topic_finish(cur); cur = NULL; } sb_clear(&body); pendingBreak = 0; } while (0)
    while (*p) {
        const char *e = strchr(p, '\n'); size_t len = e ? (size_t)(e - p) : strlen(p);
        char *line = xstrndup(p, len); p = e ? e + 1 : p + len;
        size_t ll = strlen(line); while (ll && (line[ll - 1] == '\r' || line[ll - 1] == ' ' || line[ll - 1] == '\t')) line[--ll] = 0;
        char *s = line;
        if (s[0] == '#') { free(line); continue; }
        if (s[0] == '@') {
            char *sp = strchr(s, ' '); char *arg = sp ? trim(sp + 1) : s + strlen(s); if (sp) *sp = 0;
            if (!strcmp(s, "@topic")) {
                FLUSH_TOPIC(); ci = NULL;
                if (P->nt >= P->ct) { P->ct = P->ct ? P->ct * 2 : 64; P->t = (Topic *)xrealloc(P->t, (size_t)P->ct * sizeof(Topic)); }
                cur = &P->t[P->nt++]; memset(cur, 0, sizeof *cur); cur->title = xstrdup(arg); cur->cat = xstrdup(defc);
            } else if (!strcmp(s, "@cat") && cur) { free(cur->cat); cur->cat = xstrdup(arg); }
            else if (!strcmp(s, "@kw") && cur) { if (cur->kwraw) { Sb t2; sb_init(&t2); sb_add(&t2, cur->kwraw); sb_addc(&t2, ' '); sb_add(&t2, arg); free(cur->kwraw); cur->kwraw = t2.s; } else cur->kwraw = xstrdup(arg); }
            else if (!strcmp(s, "@ph") && cur) { if (cur->phraw) { Sb t2; sb_init(&t2); sb_add(&t2, cur->phraw); sb_addc(&t2, '|'); sb_add(&t2, arg); free(cur->phraw); cur->phraw = t2.s; } else cur->phraw = xstrdup(arg); }
            else if (!strcmp(s, "@defcat")) { strncpy(defc, arg, 15); defc[15] = 0; }
            else if (!strcmp(s, "@intent")) {
                FLUSH_TOPIC();
                if (P->ni >= P->ci) { P->ci = P->ci ? P->ci * 2 : 32; P->in = (Intent *)xrealloc(P->in, (size_t)P->ci * sizeof(Intent)); }
                ci = &P->in[P->ni++]; memset(ci, 0, sizeof *ci); ci->name = xstrdup(arg); ci->mood = MOOD_HAPPY;
            } else if (!strcmp(s, "@mood") && ci) ci->mood = !strcmp(arg, "sad") ? MOOD_SAD : !strcmp(arg, "neutral") ? MOOD_NEUTRAL : MOOD_HAPPY;
            else if (!strcmp(s, "@ex") && ci) { char *c = xstrdup(arg); char *q = c; while (q) { char *bar = strstr(q, " | "); if (bar) *bar = 0; char *x = trim(q); if (*x) strlist_add(&ci->ex, &ci->nex, &ci->cex, x); q = bar ? bar + 3 : NULL; } free(c); }
            else if (!strcmp(s, "@say") && ci) strlist_add(&ci->say, &ci->nsay, &ci->csay, arg);
            free(line); continue;
        }
        if (cur) {
            if (!*s) { if (body.n) pendingBreak = 1; }
            else { if (body.n) sb_add(&body, pendingBreak ? "\n\n" : " "); pendingBreak = 0; sb_add(&body, s); }
        }
        free(line);
    }
    FLUSH_TOPIC();
#undef FLUSH_TOPIC
    sb_free(&body);
}

/* ---- duplicate-topic merging ----
 * Several pack files describe the same subject under near-identical titles ("Black holes", "Black holes deep",
 * "The Roman Empire", "Roman Empire"). As separate classes they split the net's probability mass and show up twice in
 * `find topics` lists, so after loading we fold them into one topic: keywords/phrases are unioned, bodies concatenated
 * (the answer composer picks the best sentences per query anyway). The first-loaded title wins, except a "... deep"
 * title, which yields to its plainer sibling. Returns the number of topics removed. */
static void topic_norm_key(const char *title, char *out, size_t cap) {
    char buf[256]; size_t n = 0;
    for (const char *p = title; *p && n + 1 < sizeof buf; p++) buf[n++] = isalnum((unsigned char)*p) ? (char)tolower((unsigned char)*p) : ' ';
    buf[n] = 0; out[0] = 0; size_t o = 0; char *save = NULL;
    for (char *w = strtok_r(buf, " ", &save); w; w = strtok_r(NULL, " ", &save)) {
        if (!strcmp(w, "the") || !strcmp(w, "deep") || !strcmp(w, "basics") || !strcmp(w, "of")) continue;
        size_t l = strlen(w); if (o + l + 2 >= cap) break; if (o) out[o++] = ' '; memcpy(out + o, w, l); o += l; out[o] = 0;
    }
}
static int ends_with_word(const char *s, const char *w) { size_t a = strlen(s), b = strlen(w); return a > b && !strcmp(s + a - b, w) && s[a - b - 1] == ' '; }
static void join_field(char **dst, const char *src, char sep) {
    if (!src || !*src) return;
    if (!*dst) { *dst = xstrdup(src); return; }
    Sb t; sb_init(&t); sb_add(&t, *dst); sb_addc(&t, sep); sb_add(&t, src); free(*dst); *dst = t.s;
}
static int pack_dedupe(Pack *P) {
    int removed = 0; char (*keys)[128] = (char (*)[128])xmalloc((size_t)(P->nt ? P->nt : 1) * 128);
    for (int i = 0; i < P->nt; i++) topic_norm_key(P->t[i].title, keys[i], 128);
    char *dead = (char *)xcalloc((size_t)P->nt + 1, 1);
    for (int i = 0; i < P->nt; i++) {
        if (dead[i] || !keys[i][0]) continue; Topic *a = &P->t[i]; int changed = 0;
        for (int j = i + 1; j < P->nt; j++) {
            if (dead[j] || strcmp(keys[i], keys[j])) continue; Topic *b = &P->t[j];
            if (ends_with_word(a->title, "deep") && !ends_with_word(b->title, "deep")) { char *t = a->title; a->title = b->title; b->title = t; }
            if (!strstr(a->body, b->body)) { Sb t; sb_init(&t); sb_add(&t, a->body); sb_add(&t, "\n\n"); sb_add(&t, b->body); free(a->body); a->body = t.s; }
            join_field(&a->kwraw, b->kwraw, ' '); join_field(&a->phraw, b->phraw, '|');
            free(b->title); free(b->cat); free(b->body); free(b->kwraw); free(b->phraw); memset(b, 0, sizeof *b);
            dead[j] = 1; removed++; changed = 1;
        }
        if (changed) topic_finish(a);
    }
    int w = 0; for (int i = 0; i < P->nt; i++) if (!dead[i]) { if (w != i) P->t[w] = P->t[i]; w++; }
    P->nt = w; free(dead); free(keys); return removed;
}

static int pack_find_intent(const Pack *P, const char *name) { for (int i = 0; i < P->ni; i++) if (!strcmp(P->in[i].name, name)) return i; return -1; }
static int pack_find_topic(const Pack *P, const char *title) { for (int i = 0; i < P->nt; i++) if (!strcmp(P->t[i].title, title)) return i; return -1; }

/* fingerprint of everything the neural net is trained on (not the replies) */
static uint64_t pack_hash(const Pack *P) {
    uint64_t h = 1469598103934665603ULL;
    for (int i = 0; i < P->ni; i++) { h = fnv64_add(h, P->in[i].name); for (int j = 0; j < P->in[i].nex; j++) h = fnv64_add(h, P->in[i].ex[j]); }
    for (int i = 0; i < P->nt; i++) { h = fnv64_add(h, P->t[i].title); h = fnv64_add(h, P->t[i].body); if (P->t[i].kwraw) h = fnv64_add(h, P->t[i].kwraw); if (P->t[i].phraw) h = fnv64_add(h, P->t[i].phraw); }
    return h;
}
#endif