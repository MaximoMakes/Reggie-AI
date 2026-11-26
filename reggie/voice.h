/* Sir Reggie's voice: a tiny learned style controller (ported from the web version's DIALECT-NN) plus a
 * deterministic rewriter that turns plain modern English into Shakespearean Toronto-man speech.
 *
 *   style net  : 6 context features -> 8 tanh -> 4 sigmoid outputs {slang, archaic, local colour, contractions}
 *   rewriter   : thou/thee/thy pronoun system with verb endings, -eth verbs, hath/doth, 'tis/'twas, prithee/verily...
 *                mixed with Toronto slang (bare, ting, 'cause, dun know, the 6ix, mandem, gassed...)
 *   guarantee  : every reply carries at least one Toronto marker and one archaic marker.
 * The rewriter is idempotent-ish: text that is already in voice is left alone apart from small touch-ups. */
#ifndef RG_VOICE_H
#define RG_VOICE_H
#include "text.h"

/* ====================== style net ====================== */
#define S_IN 6
#define S_H 8
#define S_OUT 4
typedef struct { float W1[S_IN * S_H], B1[S_H], W2[S_H * S_OUT], B2[S_OUT]; float mse; int epochs; } StyleNet;
typedef struct { float slang, archaic, local, contraction; } Style;

#define S_NPROF 10
static const float STYLE_PROFILES[S_NPROF][S_IN + S_OUT] = {
    /* casual toronto technical emotional short archaic-user |  slang archaic local contraction */
    {0, 0, 0, 0, 0, 0,        .18f, .18f, .08f, .08f},
    {1, 0, 0, 0, 0, 0,        .82f, .48f, .18f, .18f},
    {0, 1, 0, 0, 0, 0,        .92f, .38f, .92f, .34f},
    {0, 0, 1, 0, 0, 0,        .38f, .18f, .12f, .10f},
    {0, 0, 0, 1, 0, 0,        .52f, .22f, .08f, .12f},
    {0, 0, 0, 0, 1, 0,        .70f, .42f, .38f, .32f},
    {.6f, .5f, .2f, .2f, .2f, .8f, .90f, .50f, .22f, .82f},
    {.2f, .1f, .9f, .1f, .1f, .2f, .30f, .16f, .10f, .12f},
    {0, 0, 0, 0, 0, 1,        .50f, .95f, .30f, .20f},
    {0, 0, 1, 0, 1, 0,        .30f, .20f, .10f, .10f},
};

static void style_forward(const StyleNet *n, const float *x, float *h, float *y) {
    for (int j = 0; j < S_H; j++) { float z = n->B1[j]; for (int i = 0; i < S_IN; i++) z += x[i] * n->W1[i * S_H + j]; h[j] = tanhf(z); }
    for (int k = 0; k < S_OUT; k++) { float z = n->B2[k]; for (int j = 0; j < S_H; j++) z += h[j] * n->W2[j * S_OUT + k]; y[k] = 1.0f / (1.0f + expf(-z)); }
}
static void style_train(StyleNet *n, int epochs, float lr, uint64_t seed) {
    Rng r; rng_seed(&r, seed); memset(n, 0, sizeof *n);
    for (int i = 0; i < S_IN * S_H; i++) n->W1[i] = ((float)rng_f(&r) - 0.5f) * 0.7f;
    for (int i = 0; i < S_H * S_OUT; i++) n->W2[i] = ((float)rng_f(&r) - 0.5f) * 0.7f;
    for (int ep = 0; ep < epochs; ep++)
        for (int p = 0; p < S_NPROF; p++) {
            const float *x = STYLE_PROFILES[p], *t = STYLE_PROFILES[p] + S_IN; float h[S_H], y[S_OUT], err[S_OUT], dh[S_H];
            style_forward(n, x, h, y);
            for (int k = 0; k < S_OUT; k++) err[k] = (y[k] - t[k]) * y[k] * (1 - y[k]);
            for (int j = 0; j < S_H; j++) { float s = 0; for (int k = 0; k < S_OUT; k++) s += err[k] * n->W2[j * S_OUT + k]; dh[j] = s * (1 - h[j] * h[j]); }
            for (int j = 0; j < S_H; j++) { for (int k = 0; k < S_OUT; k++) n->W2[j * S_OUT + k] -= lr * h[j] * err[k]; n->B1[j] -= lr * dh[j]; }
            for (int i = 0; i < S_IN; i++) for (int j = 0; j < S_H; j++) n->W1[i * S_H + j] -= lr * x[i] * dh[j];
            for (int k = 0; k < S_OUT; k++) n->B2[k] -= lr * err[k];
        }
    double se = 0;
    for (int p = 0; p < S_NPROF; p++) { float h[S_H], y[S_OUT]; style_forward(n, STYLE_PROFILES[p], h, y); for (int k = 0; k < S_OUT; k++) { float d = y[k] - STYLE_PROFILES[p][S_IN + k]; se += d * d; } }
    n->mse = (float)(se / (S_NPROF * S_OUT)); n->epochs = epochs;
}

/* ====================== word helpers ====================== */
static int cp_is_word(int cp) {
    if (cp < 128) return isalpha(cp) || cp == '\'';
    if (cp == 0x2019 || cp == 0x2018) return 1;                         /* curly apostrophes */
    if (cp >= 0xC0 && cp <= 0xFF && cp != 0xD7 && cp != 0xF7) return 1;  /* latin-1 letters */
    if (cp == 0xB2 || cp == 0xB3 || cp == 0xB9) return 1;               /* superscript digits (formulas stay in one token) */
    if (cp >= 0x2070 && cp <= 0x209F) return 1;                         /* super/subscripts */
    return 0;
}
typedef struct { int s, e; unsigned char word; char lw[32]; } VTok;
typedef struct { VTok *t; int n, cap; } VToks;
static void vt_push(VToks *T, int s, int e, int word, const char *lw) {
    if (T->n >= T->cap) { T->cap = T->cap ? T->cap * 2 : 256; T->t = (VTok *)xrealloc(T->t, (size_t)T->cap * sizeof(VTok)); }
    VTok *t = &T->t[T->n++]; t->s = s; t->e = e; t->word = (unsigned char)word; strncpy(t->lw, lw ? lw : "", 31); t->lw[31] = 0;
}
static void vt_build(VToks *T, const char *src) {
    T->n = 0; const unsigned char *b = (const unsigned char *)src, *p = b;
    while (*p) {
        const unsigned char *q = p; int isw; { const unsigned char *t = p; int cp = utf8_dec(&t); isw = cp_is_word(cp); }
        for (;;) { const unsigned char *t = q; if (!*t) break; int cp = utf8_dec(&t); if (cp_is_word(cp) != isw) break; q = t; }
        if (q == p) { const unsigned char *t = p; utf8_dec(&t); q = t; }
        char lw[32]; lw[0] = 0;
        if (isw) {
            int n = 0, ok = 1; const unsigned char *t = p;
            while (t < q) { int cp = utf8_dec(&t); if (n >= 30) { ok = 0; break; } if (cp == 0x2019 || cp == 0x2018) lw[n++] = '\''; else if (cp < 128) lw[n++] = (char)tolower(cp); else { lw[n++] = '?'; } }
            lw[n] = 0; if (!ok || lw[0] == '\'' || (n && lw[n - 1] == '\'')) lw[0] = 0;
        }
        vt_push(T, (int)(p - b), (int)(q - b), isw, lw); p = q;
    }
}
static int vt_sentence_start(const VToks *T, const char *src, int i) {
    if (i == 0) return 1;
    const VTok *s = &T->t[i - 1]; if (s->word) return 1;
    for (int k = s->e - 1; k >= s->s; k--) { char c = src[k]; if (c == '.' || c == '!' || c == '?' || c == ':' || c == '\n') return 1; if (c != ' ' && c != '"' && c != ')') break; }
    return 0;
}
static const char *vt_prev(const VToks *T, int i) { return i >= 2 && T->t[i - 2].word ? T->t[i - 2].lw : ""; }
static const char *vt_next(const VToks *T, int i) { return i + 2 < T->n && T->t[i + 2].word ? T->t[i + 2].lw : ""; }

static int in_list(const char *w, const char *list) { /* exact word in space-separated list */
    size_t wl = strlen(w); if (!wl) return 0;
    for (const char *p = list; *p;) { while (*p == ' ') p++; const char *e = p; while (*e && *e != ' ') e++; if ((size_t)(e - p) == wl && !strncmp(p, w, wl)) return 1; p = e; }
    return 0;
}
static int count_listed(const char *text, const char *list) {
    VToks T = {0}; vt_build(&T, text); int c = 0;
    for (int i = 0; i < T.n; i++) if (T.t[i].word && in_list(T.t[i].lw, list)) c++;
    free(T.t); return c;
}
static int has_sub(const char *hay, const char *needle) { /* case-insensitive substring */
    size_t nl = strlen(needle); if (!nl) return 1;
    for (const char *p = hay; *p; p++) { size_t k = 0; while (k < nl && p[k] && tolower((unsigned char)p[k]) == tolower((unsigned char)needle[k])) k++; if (k == nl) return 1; }
    return 0;
}

/* ====================== voice markers ====================== */
static const char *TOR_MARK = "fam bruv bare ting tings wagwan mans mandem wasteman gassed wallahi timmies ttc 6ix dun allow yute gwan";
static const char *ARCH_MARK = "morrow fie thou thee thy thine thyself prithee verily forsooth hark mayhap 'tis 'twas doth hath aye nay anon ere o'er betwixt ne'er oft methinks wilt shalt canst dost hast wert whence hither thither wherefore amongst";
static void voice_markers(const char *text, int *tor, int *arch) {
    VToks T = {0}; vt_build(&T, text); *tor = *arch = 0;
    for (int i = 0; i < T.n; i++) {
        if (!T.t[i].word) continue; const char *w = T.t[i].lw; size_t l = strlen(w);
        if (in_list(w, TOR_MARK)) (*tor)++;
        if (in_list(w, ARCH_MARK) || (l >= 6 && !strcmp(w + l - 3, "eth")) || !strcmp(w, "art") ) (*arch)++;
    }
    /* "art" alone is ambiguous: only count it right after thou */
    free(T.t);
}
static int voice_has_both(const char *text) { int t, a; voice_markers(text, &t, &a); return t > 0 && a > 0; }

/* ====================== rewrite rules ====================== */
enum { K_ALWAYS = 0, K_ARCH, K_SLANG, K_CONTR, K_SLANG_LO };
typedef struct { const char *pat, *rep; int kind; } PhrRule;
static const PhrRule PHR[] = {
    /* ---- thou-forms: always applied so the pronoun system stays consistent ---- */
    {"you are", "thou art", K_ALWAYS}, {"you re", "thou art", K_ALWAYS}, {"you were", "thou wert", K_ALWAYS}, {"you have", "thou hast", K_ALWAYS},
    {"you had", "thou hadst", K_ALWAYS}, {"you will", "thou wilt", K_ALWAYS}, {"you shall", "thou shalt", K_ALWAYS}, {"you can", "thou canst", K_ALWAYS},
    {"you cannot", "thou canst not", K_ALWAYS}, {"you can't", "thou canst not", K_ALWAYS}, {"you could", "thou couldst", K_ALWAYS}, {"you would", "thou wouldst", K_ALWAYS},
    {"you should", "thou shouldst", K_ALWAYS}, {"you might", "thou mightest", K_ALWAYS}, {"you may", "thou mayest", K_ALWAYS}, {"you must", "thou must", K_ALWAYS},
    {"you do not", "thou dost not", K_ALWAYS}, {"you don't", "thou dost not", K_ALWAYS}, {"you do", "thou dost", K_ALWAYS}, {"you did", "thou didst", K_ALWAYS},
    {"you get", "thou gettest", K_ALWAYS}, {"you see", "thou seest", K_ALWAYS}, {"you know", "thou knowest", K_ALWAYS}, {"you need", "thou needest", K_ALWAYS},
    {"you want", "thou wantest", K_ALWAYS}, {"you think", "thou thinkest", K_ALWAYS}, {"you use", "thou usest", K_ALWAYS}, {"you make", "thou makest", K_ALWAYS},
    {"you take", "thou takest", K_ALWAYS}, {"you find", "thou findest", K_ALWAYS}, {"you feel", "thou feelest", K_ALWAYS}, {"you hear", "thou hearest", K_ALWAYS},
    {"you say", "thou sayest", K_ALWAYS}, {"you look", "thou lookest", K_ALWAYS}, {"you go", "thou goest", K_ALWAYS}, {"you come", "thou comest", K_ALWAYS},
    {"you give", "thou givest", K_ALWAYS}, {"you put", "thou puttest", K_ALWAYS}, {"you add", "thou addest", K_ALWAYS}, {"you keep", "thou keepest", K_ALWAYS},
    {"you start", "thou startest", K_ALWAYS}, {"you try", "thou triest", K_ALWAYS}, {"you pay", "thou payest", K_ALWAYS}, {"you borrow", "thou borrowest", K_ALWAYS},
    {"you wonder", "thou wonderest", K_ALWAYS}, {"you ve", "thou hast", K_ALWAYS}, {"you ll", "thou wilt", K_ALWAYS}, {"you d", "thou wouldst", K_ALWAYS},
    {"you're", "thou art", K_ALWAYS}, {"you've", "thou hast", K_ALWAYS}, {"you'll", "thou wilt", K_ALWAYS}, {"you'd", "thou wouldst", K_ALWAYS},
    {"yourself", "thyself", K_ALWAYS}, {"yours", "thine", K_ALWAYS}, {"thank you", "thank thee", K_ALWAYS},
    /* ---- archaic flavour ---- */
    {"i think", "methinks", K_ARCH}, {"it is", "'tis", K_ARCH}, {"it's", "'tis", K_ARCH}, {"it was", "'twas", K_ARCH},
    {"has", "hath", K_ARCH}, {"does", "doth", K_ARCH}, {"doesn't", "doth not", K_ARCH}, {"does not", "doth not", K_ARCH},
    {"yes", "aye", K_ARCH}, {"yeah", "aye", K_ARCH}, {"okay", "aye", K_ARCH}, {"hello", "well met", K_ARCH},
    {"please", "prithee", K_ARCH}, {"indeed", "verily", K_ARCH}, {"truly", "forsooth", K_ARCH}, {"perhaps", "mayhap", K_ARCH}, {"maybe", "mayhap", K_ARCH},
    {"before", "ere", K_ARCH}, {"soon", "anon", K_ARCH}, {"often", "oft", K_ARCH}, {"never", "ne'er", K_ARCH}, {"between", "betwixt", K_ARCH},
    {"among", "amongst", K_ARCH}, {"therefore", "thus", K_ARCH}, {"however", "mind you", K_ARCH}, {"why", "wherefore", K_ARCH},
    {"for example", "say, for instance", K_ARCH}, {"for instance", "say", K_ARCH}, {"in other words", "put plainly", K_ARCH}, {"as a result", "and so", K_ARCH},
    {"in the past", "in days of yore", K_ARCH}, {"a long time ago", "long ago, in days of yore", K_ARCH}, {"nowadays", "in these latter days", K_ARCH},
    {"to be honest", "in truth", K_ARCH}, {"i am", "I am", K_ARCH},
    /* ---- Toronto slang ---- */
    {"a lot of", "bare", K_SLANG}, {"lots of", "bare", K_SLANG}, {"a lot", "bare", K_SLANG}, {"really", "bare", K_SLANG}, {"kind of", "kinda", K_SLANG}, {"sort of", "sorta", K_SLANG},
    {"of course", "dun know", K_SLANG}, {"because", "'cause", K_SLANG}, {"excited", "gassed", K_SLANG}, {"friends", "fam", K_SLANG}, {"guys", "mandem", K_SLANG},
    {"tim hortons", "Timmies", K_SLANG}, {"thing", "ting", K_SLANG_LO}, {"things", "tings", K_SLANG_LO}, {"about", "'bout", K_SLANG_LO}, {"what's up", "wagwan", K_SLANG},
    {"let it go", "allow it", K_SLANG}, {"let me", "lemme", K_SLANG_LO}, {"give me", "gimme", K_SLANG_LO}, {"going to", "gonna", K_SLANG_LO},
    /* ---- contractions (casual register) ---- */
    {"do not", "don't", K_CONTR}, {"cannot", "can't", K_CONTR}, {"will not", "won't", K_CONTR}, {"is not", "isn't", K_CONTR}, {"are not", "aren't", K_CONTR},
    {"was not", "wasn't", K_CONTR}, {"would not", "wouldn't", K_CONTR}, {"could not", "couldn't", K_CONTR}, {"should not", "shouldn't", K_CONTR},
    {"that is", "that's", K_CONTR}, {"there is", "there's", K_CONTR}, {"what is", "what's", K_CONTR}, {"let us", "let's", K_CONTR}, {"they are", "they're", K_CONTR}, {"we are", "we're", K_CONTR},
};
#define NPHR ((int)(sizeof(PHR) / sizeof(PHR[0])))

/* third-person-singular verbs that take -eth; nouns that look the same (uses, works, needs...) are left out */
static const char *ETH[][2] = {
    {"makes", "maketh"}, {"gives", "giveth"}, {"takes", "taketh"}, {"holds", "holdeth"}, {"keeps", "keepeth"}, {"lets", "letteth"}, {"turns", "turneth"}, {"moves", "moveth"},
    {"pulls", "pulleth"}, {"pushes", "pusheth"}, {"carries", "carrieth"}, {"causes", "causeth"}, {"creates", "createth"}, {"produces", "produceth"}, {"releases", "releaseth"},
    {"absorbs", "absorbeth"}, {"converts", "converteth"}, {"determines", "determineth"}, {"describes", "describeth"}, {"explains", "explaineth"}, {"means", "meaneth"},
    {"says", "saith"}, {"shows", "showeth"}, {"tells", "telleth"}, {"helps", "helpeth"}, {"becomes", "becometh"}, {"comes", "cometh"}, {"goes", "goeth"}, {"gets", "getteth"},
    {"sits", "sitteth"}, {"runs", "runneth"}, {"sends", "sendeth"}, {"stores", "storeth"}, {"reads", "readeth"}, {"writes", "writeth"}, {"depends", "dependeth"},
    {"happens", "happeneth"}, {"requires", "requireth"}, {"follows", "followeth"}, {"allows", "alloweth"}, {"contains", "containeth"}, {"includes", "includeth"},
    {"wants", "wanteth"}, {"looks", "looketh"}, {"seems", "seemeth"}, {"remains", "remaineth"}, {"begins", "begineth"}, {"grows", "groweth"}, {"flows", "floweth"},
    {"travels", "traveleth"}, {"spreads", "spreadeth"}, {"builds", "buildeth"}, {"breaks", "breaketh"}, {"burns", "burneth"}, {"decides", "decideth"}, {"drives", "driveth"},
    {"enables", "enableth"}, {"ensures", "ensureth"}, {"finds", "findeth"}, {"lives", "liveth"}, {"learns", "learneth"}, {"leads", "leadeth"}, {"measures", "measureth"},
    {"occurs", "occurreth"}, {"passes", "passeth"}, {"plays", "playeth"}, {"rises", "riseth"}, {"splits", "spliteth"}, {"supports", "supporteth"}, {"tends", "tendeth"},
    {"treats", "treateth"}, {"uses", "useth"}, {"affects", "affecteth"}, {"carries", "carrieth"}, {"changes", "changeth"}, {"controls", "controlleth"}, {"forms", "formeth"},
    {"increases", "increaseth"}, {"reduces", "reduceth"}, {"reflects", "reflecteth"}, {"represents", "representeth"}, {"results", "resulteth"}, {"stays", "stayeth"},
    {"stops", "stoppeth"}, {"starts", "starteth"}, {"works", "worketh"}, {"needs", "needeth"}, {"ends", "endeth"}, {"fits", "fitteth"}, {"lies", "lieth"}, {"sets", "setteth"},
    {"points", "pointeth"}, {"matters", "matterth"}, {"turns", "turneth"}, {"gains", "gaineth"}, {"loses", "loseth"}, {"pays", "payeth"}, {"costs", "costeth"},
};
#define NETH ((int)(sizeof(ETH) / sizeof(ETH[0])))
/* words after which an -s word is a plural noun, not a verb */
static const char *NOUN_CTX = "the a an of his her its their these those many some all any two three four five several various other more no new key main most each every our my your thy such both few with without for in on at by from per";

static float vprob(uint32_t seed, int i, int rule) { return (float)(hmix(seed ^ (uint32_t)(i * 2654435761u) ^ (uint32_t)(rule * 0x85ebca6bu + 0x9e3779b9u)) / 4294967296.0); }

static int is_allcaps(const char *s, int e) { int up = 0, lo = 0; for (int i = 0; i < e; i++) { if (isupper((unsigned char)s[i])) up++; else if (islower((unsigned char)s[i])) lo++; } return up > 1 && !lo; }
static void emit_rep(Sb *o, const char *src_first, const char *rep) {
    if (isupper((unsigned char)*src_first) && islower((unsigned char)rep[0])) { sb_addc(o, (char)toupper((unsigned char)rep[0])); sb_add(o, rep + 1); } else sb_add(o, rep);
}
static int phr_match(const VToks *T, const char *src, int i, const char *pat, int *last) {
    int j = i; const char *p = pat;
    while (*p) {
        const char *sp = strchr(p, ' '); size_t wl = sp ? (size_t)(sp - p) : strlen(p);
        if (j >= T->n || !T->t[j].word || strlen(T->t[j].lw) != wl || strncmp(T->t[j].lw, p, wl)) return 0;
        *last = j; p += wl; if (!*p) break; p++;
        j++; if (j >= T->n || T->t[j].word) return 0;
        for (int b = T->t[j].s; b < T->t[j].e; b++) if (src[b] != ' ' && src[b] != '\t') return 0;
        j++;
    }
    return 1;
}
static int starts_vowel(const char *w) { return w && strchr("aeiou", w[0]) && w[0]; }

/* choose thou (subject) or thee (object) for a bare "you" */
static const char *you_form(const VToks *T, const char *src, int i) {
    static const char *SUBJ_AFTER = "can could will would shall should may might must are were have had do did get got see know need want think use make take find feel hear say look go come give put add keep start try pay often always never also just really";
    static const char *SUBJ_BEFORE = "if when that because and but so as how what where once while unless since though whether than then before after until which who whenever wherever or";
    const char *nx = vt_next(T, i), *pv = vt_prev(T, i);
    if (in_list(nx, SUBJ_AFTER)) return "thou";
    if (vt_sentence_start(T, src, i) || in_list(pv, SUBJ_BEFORE)) return "thou";
    return "thee";
}

/* returns replacement for a single word or NULL */
static const char *special_word(const VToks *T, const char *src, int i, const Style *st, uint32_t seed) {
    const char *w = T->t[i].lw, *nx = vt_next(T, i), *pv = vt_prev(T, i);
    if (!strcmp(w, "you")) return you_form(T, src, i);
    if (!strcmp(w, "your")) return starts_vowel(nx) ? "thine" : "thy";
    if (!strcmp(w, "my") && starts_vowel(nx) && vprob(seed, i, 901) < st->archaic) return "mine";
    if (!strcmp(w, "very")) { if (vprob(seed, i, 902) < st->slang * 0.7f) return "bare"; if (vprob(seed, i, 903) < st->archaic) return "most"; return NULL; }
    if (!strcmp(w, "toronto") && !in_list(pv, "the of in to from") && !(i + 2 < T->n && isupper((unsigned char)src[T->t[i + 2].s]) && T->t[i + 2].word) && vprob(seed, i, 904) < st->local * 0.55f) return "the 6ix";
    if (!strcmp(w, "want") && !in_list(nx, "the a an this that my your our his her their it some") && vprob(seed, i, 905) < st->slang * 0.6f && starts_with(nx, "") && nx[0] && 0) return NULL;
    if (!in_list(pv, NOUN_CTX) && vprob(seed, i, 906) < st->archaic * 0.8f)
        for (int k = 0; k < NETH; k++) if (!strcmp(w, ETH[k][0])) return ETH[k][1];
    return NULL;
}

static void voice_rewrite(const char *src, const Style *st, uint32_t seed, Sb *out) {
    VToks T = {0}; vt_build(&T, src);
    for (int i = 0; i < T.n;) {
        const VTok *tk = &T.t[i];
        if (!tk->word || !tk->lw[0] || is_allcaps(src + tk->s, tk->e - tk->s)) { sb_addn(out, src + tk->s, (size_t)(tk->e - tk->s)); i++; continue; }
        int done = 0;
        for (int r = 0; r < NPHR && !done; r++) {
            int last = i; if (!phr_match(&T, src, i, PHR[r].pat, &last)) continue;
            { const char *after = last + 2 < T.n && T.t[last + 2].word ? T.t[last + 2].lw : ""; if (!strcmp(PHR[r].rep, "bare") && !strcmp(after, "of")) continue; }
            /* a rule that matched but whose replacement equals its source (e.g. "i am") is a no-op: skip */
            float pr = PHR[r].kind == K_ALWAYS ? 1.0f : PHR[r].kind == K_ARCH ? st->archaic * 0.85f : PHR[r].kind == K_SLANG ? st->slang * 0.75f :
                       PHR[r].kind == K_SLANG_LO ? (st->slang > 0.6f ? st->slang * 0.55f : 0.0f) : st->contraction;
            if (vprob(seed, i, r) < pr) {
                if (!strcmp(PHR[r].pat, "has") && (in_list(vt_next(&T, i), "been") == 0 && 0)) continue;
                emit_rep(out, src + tk->s, PHR[r].rep); i = last + 1; done = 1;
            }
        }
        if (done) continue;
        const char *sp = special_word(&T, src, i, st, seed);
        if (sp) { emit_rep(out, src + tk->s, sp); i++; continue; }
        sb_addn(out, src + tk->s, (size_t)(tk->e - tk->s)); i++;
    }
    free(T.t);
}

/* ====================== context features ====================== */
static int voice_features(const char *user, const char *raw, float *x) {
    static const char *CASUAL = "yo hey fam bro bruv wagwan lol lmao nah yeah gonna wanna";
    static const char *TOR = "toronto 6ix ttc streetcar leafs raptors jays scarborough danforth gardiner kensington";
    static const char *TECH = "equation calculate physics chemistry algorithm function derivative voltage current molecule neural program code proof theorem";
    static const char *EMO = "sad stressed lonely worried afraid help anxious upset";
    static const char *ARCH = "thou thee forsooth prithee hark verily thy";
    char both[2048]; snprintf(both, sizeof both, "%s %s", user, raw);
    Toks tu; tokenize(user, &tu);
    x[0] = count_listed(user, CASUAL) > 0; x[1] = count_listed(both, TOR) > 0; x[2] = count_listed(both, TECH) > 0;
    x[3] = count_listed(user, EMO) > 0 || has_sub(user, "bad day"); x[4] = tu.n < 7; x[5] = count_listed(user, ARCH) > 0;
    return (int)x[3];
}

/* ====================== insertions ====================== */
static const char *OPEN_MIX[] = {"Now listen, fam. ", "Aye, so here's the ting. ", "Lemme break it down, bruv. ", "Right, so check it, fam. ", "Hark, fam! ", "Well met! Mans shall tell thee. ", "Gather 'round, bruv. ", "Prithee, pull up a stool, fam. "};
static const char *OPEN_ARCH[] = {"Prithee, attend. ", "Verily, hear me. ", "Hark! ", "Forsooth, listen. "};
static const char *OPEN_SOFT[] = {"Easy now, fam. ", "Take heart, bruv. ", "Hark, friend, mans is here. "};
static const char *CLOSE_TOR[] = {" Dun know, fam.", " That's the long and short of it, bruv.", " There thou hast it, fam.", " Mind the gap, bruv.", " Allow it, fam.", " Respect, bruv."};
static const char *ASIDE[][3] = {
    {"Bare science, fam, and not a streetcar in sight.", "Even the TTC obeyeth physics, mostly, dun know.", "Thy teachers would be proud, bruv."},        /* sci  */
    {"Bare clever ting, that, dun know.", "A computer is only as fast as the Gardiner is clear, fam.", "Mind the bugs, bruv, they bite worse than raccoons."},   /* tech */
    {"The numbers never lie, fam, unlike the TTC schedule.", "Mans likes a tidy proof, bruv.", "Bare elegant, dun know."},              /* math */
    {"History hath a way of repeatin', fam.", "Mans remembers it as if 'twere yesterday, bruv.", "The old days, dun know."},             /* hist */
    {"Only in the 6ix, fam.", "True north strong and free, bruv.", "That is Canada for thee, dun know."},                               /* can  */
    {"Be kind to thyself, fam.", "Small steps, bruv, like the Bluffs.", "Mans believeth in thee."},                                     /* life */
    {"Bare art in it, fam.", "Creativity is free as a Timmies refill, bruv.", "Mans loves a good craft, dun know."},                    /* arts */
};
static const int ARCH_OPEN_IDX[3] = {4, 5, 7};   /* OPEN_MIX entries that carry an archaic marker */
static const char *ARCH_CLOSE_SOFT[] = {" Hark, thou art not alone.", " Be of good cheer, friend; thou art heard.", " Prithee, be gentle with thyself."};
static const char *ARCH_CLOSE[] = {" Verily.", " Forsooth, so it is.", " Mark it well, forsooth.", " Thus saith mans, verily."};
static int cat_index(const char *cat) {
    static const char *C[] = {"sci", "tech", "math", "hist", "can", "life", "arts"};
    for (int i = 0; i < 7; i++) if (cat && !strcmp(cat, C[i])) return i;
    return 0;
}

static const char *MID[] = {" Mark that, fam.", " Bare important, dun know.", " Hark, 'tis true.", " Mans swears by it, bruv.", " Verily.", " Mind thee well, fam.", " Thou seest, bruv?", " Allow it, 'tis simple enough."};
static void add_interjections(const char *body, uint32_t seed, float p, Sb *o) {
    int nsent = 0, added = 0, k = 0;
    for (const char *c = body; *c; c++) if ((*c == '.' || *c == '!' || *c == '?') && c[1] == ' ') nsent++;
    for (const char *c = body; *c; c++) {
        sb_addc(o, *c);
        if ((*c == '.') && c[1] == ' ' && c > body && !isdigit((unsigned char)c[-1]) && !isupper((unsigned char)c[-1]) && nsent >= 3) {
            k++;
            if (k >= 2 && added < 2 && vprob(seed, k, 8100 + k) < p) { sb_add(o, MID[hmix(seed ^ (uint32_t)(k * 31)) % 8]); added++; }
        }
    }
}
/* Main entry: raw (plain or already voiced) -> Reggie's voice. `cat` may be NULL. */
static void voice_apply(const StyleNet *sn, const char *user, const char *raw, const char *cat, Sb *out) {
    float x[S_IN], h[S_H], y[S_OUT]; int emotional = voice_features(user, raw, x); style_forward(sn, x, h, y);
    Style st; st.slang = 0.60f + 0.40f * y[0]; st.archaic = 0.75f + 0.25f * y[1]; st.local = 0.45f + 0.55f * y[2]; st.contraction = y[3];
    uint32_t seed = 2166136261u; for (const char *p = user; *p; p++) { seed ^= (unsigned char)*p; seed *= 16777619u; } for (const char *p = raw; *p; p++) { seed ^= (unsigned char)*p; seed *= 16777619u; }
    int t0, a0; voice_markers(raw, &t0, &a0);
    int voiced = (t0 >= 2 && a0 >= 2) || (t0 >= 1 && a0 >= 1 && strlen(raw) < 220);          /* already in voice (authored that way) */
    Sb body; sb_init(&body); voice_rewrite(raw, &st, seed, &body);
    size_t len = body.n;
    if (!voiced && len > 60 && vprob(seed, 1, 7001) < (emotional ? 0.9f : 0.55f + 0.3f * y[0])) {
        const char *op = emotional ? OPEN_SOFT[hmix(seed) % 3] : (vprob(seed, 2, 7002) < 0.7f ? OPEN_MIX[hmix(seed ^ 77u) % 8] : OPEN_ARCH[hmix(seed ^ 99u) % 4]);
        sb_add(out, op);
    }
    if (!voiced && len > 200) { Sb mid; sb_init(&mid); add_interjections(body.s, seed, 0.30f + 0.25f * st.local, &mid); sb_add(out, mid.s); sb_free(&mid); } else sb_add(out, body.s);
    if (!voiced && len > 150 && st.local > 0.6f && vprob(seed, 3, 7003) < 0.30f) { sb_addc(out, ' '); sb_add(out, ASIDE[cat_index(cat)][hmix(seed ^ 5u) % 3]); }
    int t1, a1; voice_markers(out->s, &t1, &a1);
    if (!voiced && t1 == 0 && len > 40 && vprob(seed, 4, 7004) < 0.5f + 0.5f * st.slang) { sb_add(out, CLOSE_TOR[hmix(seed ^ 13u) % 6]); t1 = 1; }
    if (t1 == 0) { sb_add(out, CLOSE_TOR[hmix(seed ^ 17u) % 6]); }
    voice_markers(out->s, &t1, &a1);
    if (a1 == 0) {   /* guarantee one archaic marker: swap the opener for an archaic one, or close with one (never stack openers) */
        size_t ol = 0; int found = 0;
        for (int k = 0; k < 8 && !found; k++) { size_t l = strlen(OPEN_MIX[k]); if (!strncmp(out->s, OPEN_MIX[k], l)) { ol = l; found = 1; } }
        for (int k = 0; k < 3 && !found; k++) { size_t l = strlen(OPEN_SOFT[k]); if (!strncmp(out->s, OPEN_SOFT[k], l)) { ol = l; found = 1; } }
        if (found) { Sb tmp; sb_init(&tmp); sb_add(&tmp, OPEN_MIX[ARCH_OPEN_IDX[hmix(seed ^ 23u) % 3]]); sb_add(&tmp, out->s + ol); sb_clear(out); sb_add(out, tmp.s); sb_free(&tmp); }
        else if (emotional) sb_add(out, ARCH_CLOSE_SOFT[hmix(seed ^ 29u) % 3]);
        else sb_add(out, ARCH_CLOSE[hmix(seed ^ 29u) % 4]);
    }
    sb_free(&body);
}
#endif