/* Sir Reggie of the 6ix v2 - native build. One C11 file plus headers, no dependencies beyond libc/libm.
 * Linux (x86-64, arm64 incl. 16K-page Asahi) and Windows (MinGW-w64).
 *
 *   ./reggie                      chat
 *   ./reggie --ask "why is the sky blue"
 *   ./reggie --test tests/queries.txt     measure accuracy (and check the voice on every reply)
 *   ./reggie --demo | --info | --retrain | --pack DIR | --model FILE | --epochs N | --seed N | --no-color
 */
#include "lex.h"
#include "nn.h"
#include "voice.h"
#include "tools.h"
#include "mathtool.h"
#include "mathextra.h"
#include "gen.h"
#ifndef _WIN32
#include <dirent.h>
#include <sys/stat.h>
#endif

#define TRAIN_REV 5
#ifndef BETA_LEX
#define BETA_LEX 0.6f   /* net vs lexical fusion; 0.5-0.7 was the plateau on tests/queries.txt and a held-out set, 1.0 hurt */
#endif

/* ====================== brain ====================== */
typedef struct {
    Pack P; Lex L; Net N; StyleNet S;
    int KI, K, *cls_intent;           /* class c < KI -> intent index in P.in; class KI+t -> topic t */
    int *say_ct, i_unsure, i_sos;
    int ndup, evald, loaded, epochs, ntrain, nval; float tracc, vaacc, qacc; double secs; uint64_t seed, phash;
    char packdir[600], modelpath[600];
    Rng rng; int list[10], nlist, last_topic, lib_ct; float *lexv;
    int quiz_on, quiz_ct; char quiz_ans[48];   /* pending fill-in-the-blank quiz question */
    GenLM G;
} Brain;

/* ====================== platform ====================== */
static int g_color = 0;
static void console_init(void) {
#ifdef _WIN32
    SetConsoleOutputCP(65001); SetConsoleCP(65001);
    HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE); DWORD m = 0; if (GetConsoleMode(h, &m)) { SetConsoleMode(h, m | 0x0004); g_color = 1; }
#else
    g_color = isatty(1);
#endif
}
static int file_exists(const char *p) { FILE *f = fopen(p, "rb"); if (!f) return 0; fclose(f); return 1; }
static char *read_file(const char *path) {
    FILE *f = fopen(path, "rb"); if (!f) return NULL; Sb b; sb_init(&b); char buf[8192]; size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) sb_addn(&b, buf, n);
    fclose(f); return b.s;
}
static int cmp_str(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }
static int list_txt(const char *dir, char ***out) {
    char **names = NULL; int n = 0, cap = 0;
#ifdef _WIN32
    char pat[700]; snprintf(pat, sizeof pat, "%s\\*.txt", dir); WIN32_FIND_DATAA fd; HANDLE h = FindFirstFileA(pat, &fd);
    if (h != INVALID_HANDLE_VALUE) { do { if (n >= cap) { cap = cap ? cap * 2 : 16; names = (char **)xrealloc(names, (size_t)cap * sizeof(char *)); } names[n++] = xstrdup(fd.cFileName); } while (FindNextFileA(h, &fd)); FindClose(h); }
#else
    DIR *d = opendir(dir); struct dirent *e;
    if (d) { while ((e = readdir(d))) { size_t l = strlen(e->d_name); if (l > 4 && !strcmp(e->d_name + l - 4, ".txt")) { if (n >= cap) { cap = cap ? cap * 2 : 16; names = (char **)xrealloc(names, (size_t)cap * sizeof(char *)); } names[n++] = xstrdup(e->d_name); } } closedir(d); }
#endif
    if (n) qsort(names, (size_t)n, sizeof(char *), cmp_str);
    *out = names; return n;
}
static int find_packdir(const char *argv0, const char *forced, char *out, size_t cap) {
    char cand[20][700]; int nc = 0;
    if (forced) snprintf(cand[nc++], 700, "%s", forced);
    const char *env = getenv("REGGIE_PACK"); if (env) snprintf(cand[nc++], 700, "%s", env);
    snprintf(cand[nc++], 700, "pack");
    char dir[600]; snprintf(dir, sizeof dir, "%s", argv0 ? argv0 : ""); char *sl = strrchr(dir, '/'); char *bs = strrchr(dir, '\\'); if (bs > sl) sl = bs;
    if (sl) { *sl = 0; snprintf(cand[nc++], 700, "%s/pack", dir); snprintf(cand[nc++], 700, "%s/../pack", dir); snprintf(cand[nc++], 700, "%s/../share/reggie/pack", dir); }
#ifndef _WIN32
    { char ex[600]; ssize_t n = readlink("/proc/self/exe", ex, sizeof ex - 1);   /* works even when launched through PATH */
      if (n > 0) { ex[n] = 0; char *s2 = strrchr(ex, '/'); if (s2) { *s2 = 0; snprintf(cand[nc++], 700, "%s/pack", ex); snprintf(cand[nc++], 700, "%s/../share/reggie/pack", ex); } } }
    snprintf(cand[nc++], 700, "/usr/local/share/reggie/pack"); snprintf(cand[nc++], 700, "/usr/share/reggie/pack");
#endif
    snprintf(cand[nc++], 700, "../pack");
    for (int i = 0; i < nc; i++) { char t[800]; snprintf(t, sizeof t, "%.599s/intents.txt", cand[i]); if (file_exists(t)) { snprintf(out, cap, "%.599s", cand[i]); return 1; } }
    return 0;
}

/* ====================== pack loading ====================== */
static int load_pack(Brain *B) {
    char **names; int n = list_txt(B->packdir, &names); if (!n) return 0;
    for (int i = 0; i < n; i++) {
        char path[800]; snprintf(path, sizeof path, "%s/%s", B->packdir, names[i]); char *txt = read_file(path); if (!txt) continue;
        char defc[16] = "sci"; if (starts_with(names[i], "topics_")) { snprintf(defc, sizeof defc, "%.8s", names[i] + 7); char *dot = strchr(defc, '.'); if (dot) *dot = 0; if (starts_with(defc, "new")) strcpy(defc, "sci"); }
        pack_parse(&B->P, txt, defc); free(txt); free(names[i]);
    }
    free(names);
    B->ndup = pack_dedupe(&B->P);
    B->i_unsure = pack_find_intent(&B->P, "unsure"); B->i_sos = pack_find_intent(&B->P, "sos");
    B->KI = 0; B->cls_intent = (int *)xcalloc((size_t)B->P.ni + 1, sizeof(int));
    for (int i = 0; i < B->P.ni; i++) if (B->P.in[i].nex > 0) B->cls_intent[B->KI++] = i;
    B->K = B->KI + B->P.nt; B->say_ct = (int *)xcalloc((size_t)B->P.ni + 1, sizeof(int));
    B->lexv = (float *)xcalloc((size_t)B->P.nt + 1, sizeof(float));
    return B->P.nt > 0 && B->KI > 0;
}

/* ====================== training data ====================== */
static const char *QT[] = {"what is %s", "explain %s", "tell me about %s", "how does %s work", "can you explain %s", "i want to learn about %s", "%s please", "what is the deal with %s",
                           "help me understand %s", "why does %s matter", "%s explained", "teach me about %s"};
static const char *QV[] = {"whats %s", "give me an overview of %s", "describe %s", "info on %s", "what should i know about %s", "reggie what is %s", "do you know about %s"};
static const char *PRE[] = {"well", "honestly", "oh", "anyway", "just", "so", "hey reggie", "um", "reggie"};
static const char *SUF[] = {"please", "today", "really", "reggie", "fam", "thanks"};
static const char *PRE_V[] = {"yo", "quick question", "ok so", "hi reggie"};
static const char *SUF_V[] = {"mate", "sir", "if you can"};
#define NQT RG_ARRLEN(QT)
#define NQV RG_ARRLEN(QV)

static void add_text(SampleSet *S, const char *txt, int label) { static Feats f; featurize(txt, &f); if (f.n[0]) sset_add(S, &f, label); }
static void add_fmt(SampleSet *S, int label, const char *fmt, const char *arg) { char b[700]; snprintf(b, sizeof b, fmt, arg); add_text(S, b, label); }
static void typo(char *s, Rng *r) {
    int n = (int)strlen(s); if (n < 6) return; int p = rng_i(r, n - 2) + 1; if (!isalpha((unsigned char)s[p]) || !isalpha((unsigned char)s[p + 1])) return;
    if (rng_i(r, 2)) { char t = s[p]; s[p] = s[p + 1]; s[p + 1] = t; } else memmove(s + p, s + p + 1, strlen(s + p));
}
static int split_words(const char *s, char ***w) {
    int n = 0, cap = 64; *w = (char **)xmalloc((size_t)cap * sizeof(char *)); const char *p = s;
    while (*p) { while (*p && isspace((unsigned char)*p)) p++; const char *e = p; while (*e && !isspace((unsigned char)*e)) e++; if (e > p) {
        const char *a = p, *b = e; while (a < b && !isalnum((unsigned char)*a) && (unsigned char)*a < 128) a++; while (b > a && !isalnum((unsigned char)b[-1]) && (unsigned char)b[-1] < 128) b--;
        if (b > a) { if (n >= cap) { cap *= 2; *w = (char **)xrealloc(*w, (size_t)cap * sizeof(char *)); } (*w)[n++] = xstrndup(a, (size_t)(b - a)); } } p = e; }
    return n;
}
static void free_words(char **w, int n) { for (int i = 0; i < n; i++) free(w[i]); free(w); }

static void gen_intent(Brain *B, SampleSet *tr, SampleSet *va, Rng *r) {
    for (int c = 0; c < B->KI; c++) { const Intent *in = &B->P.in[B->cls_intent[c]];
        for (int e = 0; e < in->nex; e++) { const char *x = in->ex[e]; char b[500];
            add_text(tr, x, c);
            snprintf(b, sizeof b, "%s %s", PRE[rng_i(r, RG_ARRLEN(PRE))], x); add_text(tr, b, c);
            snprintf(b, sizeof b, "%s %s", x, SUF[rng_i(r, RG_ARRLEN(SUF))]); add_text(tr, b, c);
            snprintf(b, sizeof b, "%s %s %s", PRE[rng_i(r, RG_ARRLEN(PRE))], x, SUF[rng_i(r, RG_ARRLEN(SUF))]); add_text(tr, b, c);
            snprintf(b, sizeof b, "%s", x); typo(b, r); add_text(tr, b, c);
            if (rng_i(r, 4) == 0) { snprintf(b, sizeof b, "%s", x); typo(b, r); add_text(tr, b, c); }
            if (e % 3 == 0) { snprintf(b, sizeof b, "%s %s", PRE_V[rng_i(r, 4)], x); add_text(va, b, c); }
            else if (e % 3 == 1) { snprintf(b, sizeof b, "%s %s", x, SUF_V[rng_i(r, 3)]); add_text(va, b, c); }
        } }
}
static void gen_topic(Brain *B, int t, SampleSet *tr, SampleSet *va, Rng *r) {
    const Topic *T = &B->P.t[t]; int c = B->KI + t; char b[700];
    const char *title = T->title; const char *t1 = starts_with(title, "The ") ? title + 4 : title; const char *colon = strchr(title, ':'); const char *t2 = colon ? colon + 2 : NULL;
    add_text(tr, title, c); if (t1 != title) add_text(tr, t1, c); if (t2) add_text(tr, t2, c);
    for (int j = 0; j < (int)NQT; j++) add_fmt(tr, c, QT[j], t1);
    if (t2) for (int j = 0; j < 4; j++) add_fmt(tr, c, QT[rng_i(r, NQT)], t2);
    for (int j = 0; j < 3; j++) add_fmt(va, c, QV[rng_i(r, NQV)], t1);
    /* phrases */
    if (T->phraw) { char *cp = xstrdup(T->phraw); for (char *p = strtok(cp, "|"); p; p = strtok(NULL, "|")) { char *ph = trim(p); if (!*ph) continue;
        add_text(tr, ph, c); add_fmt(tr, c, QT[rng_i(r, NQT)], ph); add_fmt(tr, c, QT[rng_i(r, NQT)], ph); if (rng_i(r, 2)) add_fmt(va, c, QV[rng_i(r, NQV)], ph); } free(cp); }
    /* keywords */
    if (T->kwraw) { char **kw; int nk = split_words(T->kwraw, &kw);
        for (int j = 0; j < nk && j < 6; j++) { add_text(tr, kw[j], c); }
        for (int j = 0; j < 8 && nk >= 2; j++) { int a = rng_i(r, nk), d = rng_i(r, nk); if (a == d) continue; snprintf(b, sizeof b, "%s %s", kw[a], kw[d]); add_text(tr, b, c); if (j % 3 == 0) add_fmt(tr, c, QT[rng_i(r, NQT)], b); if (j == 5) add_fmt(va, c, QV[rng_i(r, NQV)], b); }
        for (int j = 0; j < 4 && nk >= 3; j++) { snprintf(b, sizeof b, "%s %s %s", kw[rng_i(r, nk)], kw[rng_i(r, nk)], kw[rng_i(r, nk)]); add_text(tr, b, c); }
        free_words(kw, nk); }
    /* windows of the answer text */
    { char **w; int nw = split_words(T->body, &w);
      for (int j = 0; j < 7 && nw > 6; j++) { int len = 3 + rng_i(r, 3), st = rng_i(r, nw - len); Sb s; sb_init(&s); for (int k = 0; k < len; k++) { if (k) sb_addc(&s, ' '); sb_add(&s, w[st + k]); }
          if (j < 5) { if (j % 2) add_text(tr, s.s, c); else add_fmt(tr, c, QT[rng_i(r, NQT)], s.s); } else add_text(va, s.s, c); sb_free(&s); }
      free_words(w, nw); }
}

/* ====================== train / load ====================== */
static const char *MSGS[] = {"Heatin' up the Timmies...", "Teachin' the net to say \"dun know\"...", "Stuffin' the neurons with poutine...", "Waitin' on the TTC... still waitin'...", "Tunin' thy weights, fam...", "Almost there, bruv, bare close..."};
typedef struct { double t0; int last; } Prog;
static void on_progress(float frac, int ep, float loss, float tr, float va, void *ud) {
    Prog *p = (Prog *)ud; int pct = (int)(frac * 100); if (pct == p->last && va < 0) return; p->last = pct;
    char bar[41]; int fill = pct * 40 / 100; for (int i = 0; i < 40; i++) bar[i] = i < fill ? '#' : '.'; bar[40] = 0;
    fprintf(stderr, "\r  [%s] %3d%%  epoch %d  loss %.3f  train %.0f%%", bar, pct, ep + 1, loss, tr * 100);
    if (va >= 0) fprintf(stderr, "  val %.0f%%", va * 100); fprintf(stderr, "  %-40s", MSGS[pct * 6 / 101 > 5 ? 5 : pct * 6 / 101]); fflush(stderr);
}
static uint64_t train_hash(const Brain *B) { return pack_hash(&B->P) ^ ((uint64_t)TRAIN_REV * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)B->epochs << 40) ^ (B->seed * 1315423911ULL); }
/* Train/validation accuracy is only a report card, so it is computed on demand (--info, /api/info) rather than on
 * every launch; regenerating and scoring ~32k samples used to cost ~1.5 s of startup even with a cached net. */
static void brain_eval(Brain *B) {
    if (B->evald) return; B->evald = 1;
    SampleSet tr = {0}, va = {0}; Rng r; rng_seed(&r, B->seed + 99);
    gen_intent(B, &tr, &va, &r); for (int t = 0; t < B->P.nt; t++) gen_topic(B, t, &tr, &va, &r);
    B->ntrain = tr.n; B->nval = va.n; B->tracc = net_accuracy(&B->N, &tr); B->vaacc = net_accuracy(&B->N, &va);
    sset_free(&tr); sset_free(&va);
}
static void brain_neural(Brain *B, int force_retrain, int quiet) {
    B->phash = train_hash(B);
    if (!force_retrain) { int rc = net_load(&B->N, B->modelpath, B->K, B->phash); if (rc == 0) { B->loaded = 1; } else if (!quiet && rc == 2) fprintf(stderr, "(model file is out of date for this pack, retraining)\n"); }
    if (B->loaded) return;
    if (quiet) fprintf(stderr, "(training the net, ~20 s; it is cached in %s afterwards)\n", B->modelpath);
    SampleSet tr = {0}, va = {0}; Rng r; rng_seed(&r, B->seed + 99);
    gen_intent(B, &tr, &va, &r); for (int t = 0; t < B->P.nt; t++) gen_topic(B, t, &tr, &va, &r);
    B->ntrain = tr.n; B->nval = va.n;
    net_alloc(&B->N, B->K); if (!quiet) fprintf(stderr, "  threads: %d\n", net_nthreads()); TrainCfg cfg = {B->epochs, 64, 0.0020f, 0.0060f, 0.05f, 0.12f, 0.0001f, B->seed}; /* batch 64: better MT throughput */ Prog pg = {(double)clock(), -1};
    clock_t c0 = clock(); if (!quiet) fprintf(stderr, "Wakin' up Sir Reggie's brain: %d samples, %d classes, %llu parameters\n", tr.n, B->K, ULL(B->N.nparams));
    net_train(&B->N, &tr, &va, &cfg, quiet ? NULL : on_progress, &pg); if (!quiet) fprintf(stderr, "\n");
    net_quantize_roundtrip(&B->N); B->secs = (double)(clock() - c0) / CLOCKS_PER_SEC;
    if (net_save(&B->N, B->modelpath, B->phash) && !quiet) fprintf(stderr, "(could not write %s; continuing without a cache)\n", B->modelpath);
    B->tracc = net_accuracy(&B->N, &tr); B->vaacc = net_accuracy(&B->N, &va); B->evald = 1;
    sset_free(&tr); sset_free(&va);
}

/* ====================== answering ====================== */
enum { R_INTENT, R_TOPIC, R_TOOL, R_HELP, R_LIST, R_FOLLOW, R_SOS, R_UNSURE };
typedef struct { char tag[220]; Sb raw, tail; int mood, kind, label, voice; const char *cat; float conf; } Reply;
typedef struct { int kind, idx; float p, lexbest; int lexidx, ncorr; } Pick;   /* kind 0 intent, 1 topic, 2 unsure */

static int has_any_sub(const char *t, const char **l, int n) { for (int i = 0; i < n; i++) if (has_sub(t, l[i])) return 1; return 0; }
static int is_sos(const char *t) {
    static const char *K[] = {"suicid", "kill myself", "end my life", "want to die", "hurt myself", "self harm", "self-harm", "selfharm", "end it all", "don't want to live", "dont want to live", "no reason to live", "don\xe2\x80\x99t want to live"};
    return has_any_sub(t, K, RG_ARRLEN(K));
}
#ifdef _WIN32
#define strncasecmp _strnicmp
#endif
static int prefix_word(const char *t, const char *p) { size_t l = strlen(p); while (isspace((unsigned char)*t)) t++; if (strncasecmp(t, p, l)) return 0; return !isalnum((unsigned char)t[l]); }


/* "who is phoebe in the catcher in the rye": the subject before "in/from/of..." outranks the work it sits in.
 * Finds a topic whose title is the tail of the question, re-scores only the head, and switches to a strongly
 * matching topic that is actually mentioned inside that work. Returns the new topic or -1. */
static int is_article(const char *w) { return !strcmp(w, "the") || !strcmp(w, "a") || !strcmp(w, "an"); }
static int subject_in_context(Brain *B, const QTok *q, int cur, float th) {
    static const char *PREP[] = {"in", "from", "of", "at", "on", "within", "inside", "about"};
    for (int s = 1; s < q->n - 1; s++) {
        int isp = 0; for (int i = 0; i < RG_ARRLEN(PREP); i++) if (!strcmp(q->w[s], PREP[i])) isp = 1;
        if (!isp) continue;
        int content = 0; for (int i = 0; i < s; i++) if (!is_stop(q->w[i])) content++;
        if (!content) continue;
        int spans = 0;   /* the preposition belongs to a topic title ("Standard Model of Particle Physics"): not a split */
        for (int t = 0; t < B->P.nt && !spans; t++) { const Phrase *tp = &B->P.t[t].tp; if (tp->nt < 3) continue;
            for (int i = (s - tp->nt + 1 > 0 ? s - tp->nt + 1 : 0); i <= s && !spans; i++) { if (i + tp->nt > q->n) break; int same = 1; for (int k = 0; k < tp->nt && same; k++) if (strcmp(tp->t[k], q->st[i + k])) same = 0; if (same && i < s && s < i + tp->nt) spans = 1; } }
        if (spans) continue;
        int a = s + 1; while (a < q->n && is_article(q->w[a])) a++;
        int ctx = -1;
        for (int t = 0; t < B->P.nt && ctx < 0; t++) { const Phrase *tp = &B->P.t[t].tp; int b = 0; while (b < tp->nt && is_article(tp->t[b])) b++;
            int len = tp->nt - b; if (len < 2 || a + len > q->n) continue; int same = 1; for (int k = 0; k < len && same; k++) if (strcmp(tp->t[b + k], q->st[a + k])) same = 0;
            if (same && t != cur) ctx = t; else if (same) ctx = t; }
        if (ctx < 0) continue;
        Sb hs; sb_init(&hs); for (int i = 0; i < s; i++) { if (i) sb_addc(&hs, ' '); sb_add(&hs, q->w[i]); }
        QTok hq; lex_prepare(&B->L, hs.s, &hq); sb_free(&hs);
        float *hl = (float *)xmalloc((size_t)B->P.nt * sizeof(float)); lex_scores(&B->L, &B->P, &hq, hl);
        char *cb = lower_copy(B->P.t[ctx].body); int best = -1; float bs = 0;
        for (int t = 0; t < B->P.nt; t++) { if (t == ctx || hl[t] < th || hl[t] <= bs) continue;
            int mentioned = 0; for (int i = 0; i < hq.n && !mentioned; i++) if (!is_stop(hq.w[i]) && strlen(hq.w[i]) >= 4 && strstr(cb, hq.w[i])) mentioned = 1;
            if (mentioned) { best = t; bs = hl[t]; } }
        free(cb); free(hl); if (best >= 0) return best;
    }
    return -1;
}
static int g_explain = 0;
static void classify(Brain *B, const char *text, Pick *pk) {
    QTok q; lex_prepare(&B->L, text, &q); Sb ct; sb_init(&ct); for (int i = 0; i < q.n; i++) { if (i) sb_addc(&ct, ' '); sb_add(&ct, q.w[i]); }
    static Feats f; static Act a; float *lg = (float *)xmalloc((size_t)B->K * sizeof(float)); featurize(ct.s, &f);
    float *lex = B->lexv; lex_scores(&B->L, &B->P, &q, lex);
    if (f.n[0]) net_forward(&B->N, &f, &a, lg); else memset(lg, 0, (size_t)B->K * sizeof(float));
    pk->lexbest = 0; pk->lexidx = -1; for (int t = 0; t < B->P.nt; t++) { lg[B->KI + t] += BETA_LEX * lex[t]; if (lex[t] > pk->lexbest) { pk->lexbest = lex[t]; pk->lexidx = t; } }
    if (g_explain) { float *raw = (float *)xmalloc((size_t)B->K * sizeof(float)); if (f.n[0]) net_forward(&B->N, &f, &a, raw); else memset(raw, 0, (size_t)B->K * sizeof(float)); softmax_inplace(raw, B->K);
        float *tmp = (float *)xmalloc((size_t)B->K * sizeof(float)); memcpy(tmp, lg, (size_t)B->K * sizeof(float)); softmax_inplace(tmp, B->K);
        fprintf(stderr, "[explain] corrected query: \"%s\"  (%d spelling fixes)\n", ct.s, q.ncorr);
        for (int r = 0; r < 5; r++) { int bi = 0; for (int k = 1; k < B->K; k++) if (tmp[k] > tmp[bi]) bi = k;
            const char *nm = bi < B->KI ? B->P.in[B->cls_intent[bi]].name : B->P.t[bi - B->KI].title;
            fprintf(stderr, "[explain]  %5.1f%% fused   %5.1f%% net   lex %5.1f   %s%s\n", tmp[bi] * 100, raw[bi] * 100, bi >= B->KI ? lex[bi - B->KI] : 0.0f, bi < B->KI ? "intent: " : "", nm); tmp[bi] = -1; }
        free(raw); free(tmp); }
    softmax_inplace(lg, B->K); int c = 0; for (int k = 1; k < B->K; k++) if (lg[k] > lg[c]) c = k;
    pk->p = lg[c]; pk->ncorr = q.ncorr; pk->kind = 2; pk->idx = -1;
    float TH = logf(1.0f + (float)B->P.nt) * 0.72f;
    if (c >= B->KI) { int t = c - B->KI; if (pk->p >= 0.25f || lex[t] >= TH) { pk->kind = 1; pk->idx = t; }
        else if (pk->lexbest >= TH) { pk->kind = 1; pk->idx = pk->lexidx; } }   /* weak net vote, but another topic has strong lexical evidence */
    else {
        if (pk->p >= 0.40f) { pk->kind = 0; pk->idx = c; if (pk->lexbest >= 18.0f && pk->p < 0.90f) { pk->kind = 1; pk->idx = pk->lexidx; } }
        else if (pk->lexbest >= TH) { pk->kind = 1; pk->idx = pk->lexidx; }
    }
    if (pk->kind == 0) { const Intent *in = &B->P.in[B->cls_intent[pk->idx]]; if (!strcmp(in->name, "slang") && !count_listed(text, "slang bare mandem wagwan dun fam ting thou thee old english toronto torontonian talk like")) pk->kind = 2; }
    /* exact title match is deterministic: "what is <Title>" / "explain <Title> please" always opens that topic, whatever the net thinks */
    if (pk->kind != 1 || pk->p < 0.999f) {
        static const char *FILL[] = {"what", "whats", "is", "are", "a", "an", "the", "tell", "me", "about", "explain", "describe", "define", "how", "does", "do", "can", "you", "please", "teach", "give", "overview", "of", "on", "info", "reggie", "hey", "yo"};
        static const char *TAIL[] = {"work", "works", "please", "explained", "mean", "means"};
        int a = 0, b = q.n; while (a < b) { int f = 0; for (int i = 0; i < RG_ARRLEN(FILL); i++) if (!strcmp(q.w[a], FILL[i])) f = 1; if (!f) break; a++; }
        while (b > a) { int f = 0; for (int i = 0; i < RG_ARRLEN(TAIL); i++) if (!strcmp(q.w[b - 1], TAIL[i])) f = 1; if (!f) break; b--; }
        int len = b - a; if (len >= 1) for (int t = 0; t < B->P.nt; t++) { const Phrase *tp = &B->P.t[t].tp; if (tp->nt != len) continue; int same = 1;
            for (int k = 0; k < len && same; k++) if (strcmp(tp->t[k], q.st[a + k])) same = 0;
            if (same) { pk->kind = 1; pk->idx = t; pk->p = 1.0f; break; } }
    }
    if (pk->kind == 1) { int alt = subject_in_context(B, &q, pk->idx, TH * 1.5f); if (alt >= 0 && alt != pk->idx) { pk->idx = alt; pk->p = 1.0f; } }
    if (pk->kind == 1) { lex_scores(&B->L, &B->P, &q, lex); }
    free(lg); sb_free(&ct);
}

static void related_line(Brain *B, int t, Sb *o) {
    const Topic *T = &B->P.t[t]; int ids[3], n = 0; for (int i = 0; i < 3; i++) if (T->rel[i] >= 0) ids[n++] = T->rel[i];
    if (!n) return; sb_add(o, "\n\nThou canst also ask me of: ");
    for (int i = 0; i < n; i++) { sb_add(o, B->P.t[ids[i]].title); sb_add(o, i == n - 2 ? " and " : i < n - 2 ? ", " : ""); } sb_add(o, ", fam.");
}
static void first_sentences(const char *s, int n, Sb *o) {
    int cnt = 0; for (const char *p = s; *p; p++) { sb_addc(o, *p); if ((*p == '.' || *p == '!' || *p == '?') && (p[1] == ' ' || p[1] == '\n' || !p[1]) && p > s && !isdigit((unsigned char)p[-1]) && ++cnt >= n) break; }
}

/* ---- generative composition: pull best sentences from the lexicon instead of dumping whole canned bodies ---- */
#define MAX_SENTS 48
#define MAX_PICK  6
typedef struct { const char *s; int len; float score; int src; } Sent;

static int split_sents(const char *body, Sent *out, int max) {
    int n = 0; const char *p = body;
    while (*p && n < max) {
        while (*p == ' ' || *p == '\n' || *p == '\t') p++;
        if (!*p) break;
        const char *start = p;
        while (*p) {
            if ((*p == '.' || *p == '!' || *p == '?') && (p[1] == ' ' || p[1] == '\n' || !p[1]) && p > start && !isdigit((unsigned char)p[-1]) && !(*p == '.' && isupper((unsigned char)p[-1]) && (p - 1 == start || p[-2] == ' ' || p[-2] == '.'))) {
                p++; break;
            }
            p++;
        }
        int len = (int)(p - start);
        while (len > 0 && (start[len-1] == ' ' || start[len-1] == '\n')) len--;
        if (len >= 28) { out[n].s = start; out[n].len = len; out[n].score = 0; out[n].src = -1; n++; }
    }
    return n;
}

static float score_sent(const QTok *q, const char *s, int len) {
    char buf[768]; if (len >= (int)sizeof buf) len = (int)sizeof buf - 1;
    memcpy(buf, s, (size_t)len); buf[len] = 0;
    Toks tk; tokenize(buf, &tk);
    float sc = 0; int hits = 0, qcov = 0;
    unsigned char qhit[64]; memset(qhit, 0, sizeof qhit);
    for (int i = 0; i < tk.n; i++) {
        char st[TOK_LEN]; stem_word(tk.w[i], st);
        if (is_stop(tk.w[i])) continue;
        for (int j = 0; j < q->n && j < 64; j++) {
            if (is_stop(q->w[j])) continue;
            if (!strcmp(st, q->st[j])) {
                sc += 2.6f; hits++;
                if (!qhit[j]) { qhit[j] = 1; qcov++; }
                break;
            }
            size_t ls = strlen(st), lq = strlen(q->st[j]);
            if (ls >= 6 && lq >= 6 && ls == lq && !strncmp(st, q->st[j], 5)) {
                sc += 0.8f; hits++;
                if (!qhit[j]) { qhit[j] = 1; qcov++; }
                break;
            }
        }
    }
    /* reward covering more distinct query terms (specificity) */
    sc += 1.4f * (float)qcov;
    if (len > 50 && len < 280) sc += 0.4f;
    if (hits == 0) sc -= 2.0f;
    return sc;
}

static void compose_from_topics(Brain *B, const QTok *q, int primary, int *extras, int nextra, Sb *out) {
    /* Prefer primary topic sentences. Only blend a secondary sentence if it scores
     * very high against the query AND the primary body is short. This keeps answers
     * on-topic while still allowing genuine multi-topic synthesis when useful. */
    Sent prim[MAX_SENTS]; int np = split_sents(B->P.t[primary].body, prim, MAX_SENTS);
    for (int i = 0; i < np; i++) {
        prim[i].score = score_sent(q, prim[i].s, prim[i].len) + 2.0f;
        prim[i].src = primary;
    }
    /* include strong primary sentences; keep more when query is specific */
    int pick[MAX_PICK], npick = 0;
    float best = 0; for (int i = 0; i < np; i++) if (prim[i].score > best) best = prim[i].score;
    float floor = (best > 6.0f) ? 2.0f : 1.0f; /* specific query -> lower floor, more sents */
    int lim = (best > 8.0f) ? MAX_PICK : (best > 5.0f ? 5 : 4);
    for (int i = 0; i < np && npick < lim; i++) {
        if (prim[i].score >= floor || np <= 3) pick[npick++] = i;
    }
    if (npick == 0) {
        sb_add(out, B->P.t[primary].body);
        return;
    }
    /* order by score within primary */
    for (int i = 0; i < npick; i++) for (int j = i + 1; j < npick; j++)
        if (prim[pick[j]].score > prim[pick[i]].score) { int t = pick[i]; pick[i] = pick[j]; pick[j] = t; }

    { int keep[MAX_PICK], nk = 0;   /* drop a sentence whose content words are almost all inside an earlier one */
      for (int i = 0; i < npick; i++) { char bi[768]; int li = prim[pick[i]].len < 767 ? prim[pick[i]].len : 767; memcpy(bi, prim[pick[i]].s, (size_t)li); bi[li] = 0; Toks ti; tokenize(bi, &ti);
        int dup = 0; for (int k = 0; k < nk && !dup; k++) { char bk[768]; int lk = prim[pick[keep[k]]].len < 767 ? prim[pick[keep[k]]].len : 767; memcpy(bk, prim[pick[keep[k]]].s, (size_t)lk); bk[lk] = 0; Toks tk; tokenize(bk, &tk);
            int cw = 0, in = 0; for (int a = 0; a < ti.n; a++) { if (is_stop(ti.w[a])) continue; cw++; for (int b = 0; b < tk.n; b++) if (!strcmp(ti.w[a], tk.w[b])) { in++; break; } }
            if (cw >= 3 && in * 10 >= cw * 8) dup = 1; }
        if (!dup) keep[nk++] = i; }
      for (int i = 0; i < nk; i++) pick[i] = pick[keep[i]]; npick = nk; }
    for (int i = 0; i < npick; i++) {
        if (i) sb_add(out, " ");
        sb_addn(out, prim[pick[i]].s, (size_t)prim[pick[i]].len);
    }

    /* optionally append one highly relevant secondary sentence if primary was thin */
    if (npick <= 2 && nextra > 0) {
        float best = 3.5f; int bt = -1;
        for (int e = 0; e < nextra; e++) {
            int t = extras[e]; if (t < 0 || t == primary) continue;
            Sent tmp[MAX_SENTS]; int ns = split_sents(B->P.t[t].body, tmp, MAX_SENTS);
            for (int i = 0; i < ns; i++) {
                float sc = score_sent(q, tmp[i].s, tmp[i].len);
                if (sc > best) { best = sc; bt = t;
                    /* stash in prim[0] temporarily for copy */
                    prim[0] = tmp[i]; prim[0].score = sc; prim[0].src = t;
                }
            }
        }
        if (bt >= 0) {
            sb_add(out, " ");
            sb_addn(out, prim[0].s, (size_t)prim[0].len);
        }
    }
}

static void set_topic_reply(Brain *B, int t, Reply *R, const char *tagpre, float conf) {
    /* legacy path (no query context) — keep for numbered picks etc. */
    R->kind = R_TOPIC; R->label = t; R->mood = MOOD_HAPPY; R->voice = 1; R->cat = B->P.t[t].cat; R->conf = conf; B->last_topic = t;
    sb_add(&R->raw, B->P.t[t].body); related_line(B, t, &R->tail); snprintf(R->tag, sizeof R->tag, "%s%s", tagpre, B->P.t[t].title);
}

static void set_topic_reply_q(Brain *B, int t, const QTok *q, Reply *R, const char *tagpre, float conf) {
    R->kind = R_TOPIC; R->label = t; R->mood = MOOD_HAPPY; R->voice = 1; R->cat = B->P.t[t].cat; R->conf = conf; B->last_topic = t;
    /* gather a few strong secondary topics via lexical scores already in B->lexv */
    int extras[4]; int ne = 0;
    float *lex = B->lexv;
    for (int pass = 0; pass < 4; pass++) {
        int bi = -1; float bs = -1;
        for (int i = 0; i < B->P.nt; i++) {
            if (i == t) continue;
            int used = 0; for (int j = 0; j < ne; j++) if (extras[j] == i) used = 1;
            if (used) continue;
            if (lex[i] > bs) { bs = lex[i]; bi = i; }
        }
        if (bi < 0 || bs < 4.0f) break;
        extras[ne++] = bi;
    }
    /* also include explicit related links */
    const Topic *T = &B->P.t[t];
    for (int i = 0; i < 3 && ne < 4; i++) if (T->rel[i] >= 0) {
        int already = 0; for (int j = 0; j < ne; j++) if (extras[j] == T->rel[i]) already = 1;
        if (!already) extras[ne++] = T->rel[i];
    }
    compose_from_topics(B, q, t, extras, ne, &R->raw);
    related_line(B, t, &R->tail);
    snprintf(R->tag, sizeof R->tag, "%s%s", tagpre, B->P.t[t].title);
}


/* ---- frontier-style skills: compare two subjects side by side, and quiz the person on the last topic ---- */
static const char *find_ci(const char *h, const char *n) {   /* case-insensitive strstr */
    size_t nl = strlen(n); if (!nl) return h;
    for (; *h; h++) if (!strncasecmp(h, n, nl)) return h;
    return NULL;
}
static int word_count(const char *s) { int n = 0, in = 0; for (; *s; s++) { if (isspace((unsigned char)*s)) in = 0; else if (!in) { in = 1; n++; } } return n; }
static void strip_tail_punct(char *s) { size_t l = strlen(s); while (l && (s[l - 1] == '?' || s[l - 1] == '.' || s[l - 1] == '!' || isspace((unsigned char)s[l - 1]))) s[--l] = 0; }

/* "X vs Y", "difference between X and Y", "compare X and Y", "how is X different from Y" -> the two sides */
static int split_compare(const char *text, char *a, char *b, size_t cap) {
    static const struct { const char *pre, *sep; } P[] = {
        {"difference between ", " and "}, {"differences between ", " and "}, {"difference of ", " and "}, {"difference in ", " and "},
        {"compare ", " and "}, {"compare ", " with "}, {"compare ", " to "}, {"compare ", " vs "}, {"compare ", " versus "},
        {"how is ", " different from "}, {"how are ", " different from "}, {"how does ", " differ from "}, {"how do ", " differ from "},
        {"", " versus "}, {"", " vs. "}, {"", " vs "}, {"", " compared to "}, {"", " compared with "}, {"", " different from "}, {"", " differ from "} };
    for (size_t i = 0; i < RG_ARRLEN(P); i++) {
        const char *s = text;
        if (*P[i].pre) { s = find_ci(text, P[i].pre); if (!s) continue; s += strlen(P[i].pre); }
        const char *m = find_ci(s, P[i].sep); if (!m || m == s) continue;
        size_t la = (size_t)(m - s), lb = strlen(m + strlen(P[i].sep));
        if (!la || !lb || la >= cap || lb >= cap) continue;
        memcpy(a, s, la); a[la] = 0; memcpy(b, m + strlen(P[i].sep), lb + 1);
        strip_tail_punct(a); strip_tail_punct(b);
        char *ta = trim(a), *tb = trim(b); if (ta != a) memmove(a, ta, strlen(ta) + 1); if (tb != b) memmove(b, tb, strlen(tb) + 1);
        if (!*a || !*b || word_count(a) > 7 || word_count(b) > 7) continue;
        return 1;
    }
    return 0;
}
static int try_compare(Brain *B, const char *text, Reply *R) {
    char a[256], b[256]; if (!split_compare(text, a, b, sizeof a)) return 0;
    /* a topic that is already about this very pairing ("The internet versus the World Wide Web") beats a stitched-together comparison */
    { Toks ta, tb; tokenize(a, &ta); tokenize(b, &tb);
      for (int t = 0; t < B->P.nt; t++) { const Topic *T = &B->P.t[t]; int all = 1;
          for (int side = 0; side < 2 && all; side++) { const Toks *k = side ? &tb : &ta; int any = 0;
              for (int i = 0; i < k->n && all; i++) { if (is_stop(k->w[i])) continue; char st[TOK_LEN]; stem_word(k->w[i], st); any = 1; int f = 0;
                  for (int j = 0; j < T->ntw; j++) if (!strcmp(T->tw[j], st)) f = 1; if (!f) all = 0; }
              if (!any) all = 0; }
          if (all) return 0; } }
    Pick pa, pb; classify(B, a, &pa); classify(B, b, &pb);
    if (pa.kind != 1 || pb.kind != 1 || pa.idx == pb.idx) return 0;
    const Topic *A = &B->P.t[pa.idx], *C = &B->P.t[pb.idx];
    R->kind = R_FOLLOW; R->label = pa.idx; R->cat = A->cat; R->mood = MOOD_HAPPY; R->voice = 1; R->conf = pa.p < pb.p ? pa.p : pb.p; B->last_topic = pa.idx; B->quiz_on = 0;
    snprintf(R->tag, sizeof R->tag, "Compared - %s vs %s", A->title, C->title);
    sb_addf(&R->raw, "Side by side, %s versus %s.\n\n%s: ", A->title, C->title, A->title); first_sentences(A->body, 2, &R->raw);
    sb_addf(&R->raw, "\n\n%s: ", C->title); first_sentences(C->body, 2, &R->raw);
    int rel = 0; for (int i = 0; i < 3; i++) if (A->rel[i] == pb.idx || C->rel[i] == pa.idx) rel = 1;
    sb_add(&R->raw, rel ? "\n\nThese two are close cousins in my library; ask about either by name for the full story." : "\n\nAsk about either by name for the full story.");
    return 1;
}

/* fill-in-the-blank quiz built from the last topic's own text; the answer is checked on the next message */
static int make_quiz(Brain *B, int t, Reply *R) {
    const Topic *T = &B->P.t[t]; const char *ss[32], *se[32]; int ns = 0; const char *start = T->body, *p;
    for (p = T->body; *p && ns < 32; p++) {
        if ((*p == '.' || *p == '!' || *p == '?') && (p[1] == ' ' || p[1] == '\n' || !p[1]) && p > start && !isdigit((unsigned char)p[-1])) {
            size_t len = (size_t)(p + 1 - start); if (len >= 45 && len <= 380) { ss[ns] = start; se[ns] = p + 1; ns++; }
            start = p + 1; while (*start == ' ' || *start == '\n') start++; } }
    if (!ns) return 0;
    int first = B->quiz_ct++ % ns;   /* a repeated "quiz me" walks through the topic's sentences */
    for (int tr = 0; tr < ns; tr++) {
        int k = (first + tr) % ns; char best[48] = ""; int bs = -1;
        for (const char *q = ss[k]; q < se[k]; ) {
            if (!isalpha((unsigned char)*q)) { q++; continue; }
            const char *w = q; while (q < se[k] && isalpha((unsigned char)*q)) q++;
            int len = (int)(q - w); if (len < 7 || len > 40) continue;   /* short words ("second", "system") make poor answers */
            char lw[48]; for (int i = 0; i < len; i++) lw[i] = (char)tolower((unsigned char)w[i]); lw[len] = 0;
            if (is_stop(lw)) continue;
            char st[TOK_LEN]; stem_word(lw, st); int sc = len * 3;
            for (int j = 0; j < T->nkw; j++) if (!strcmp(T->kw[j], st)) { sc += 30; break; }
            for (int j = 0; j < T->ntw; j++) if (!strcmp(T->tw[j], st)) { sc -= 40; break; }   /* the title word itself makes a dull answer */
            if (sc > bs) { bs = sc; strcpy(best, lw); } }
        if (bs < 0) continue;
        Sb q; sb_init(&q);
        for (const char *c = ss[k]; c < se[k]; ) {
            if (isalpha((unsigned char)*c)) { const char *w = c; while (c < se[k] && isalpha((unsigned char)*c)) c++;
                size_t len = (size_t)(c - w); int same = len == strlen(best); for (size_t i = 0; same && i < len; i++) if (tolower((unsigned char)w[i]) != best[i]) same = 0;
                if (same) sb_add(&q, "_____"); else sb_addn(&q, w, len); }
            else sb_addc(&q, *c++); }
        R->kind = R_FOLLOW; R->label = t; R->cat = T->cat; R->mood = MOOD_HAPPY; R->voice = 0; R->conf = 1.0f; B->last_topic = t;
        snprintf(R->tag, sizeof R->tag, "Quiz - %s", T->title);
        sb_addf(&R->raw, "Hark, quiz time on %s, fam! Fill in the blank:\n\n%s\n\nGive thy answer, or say \"answer\" and mans will reveal it.", T->title, q.s);
        strncpy(B->quiz_ans, best, sizeof B->quiz_ans - 1); B->quiz_ans[sizeof B->quiz_ans - 1] = 0; B->quiz_on = 1;
        sb_free(&q); return 1; }
    return 0;
}
static int try_quiz(Brain *B, const char *text, Reply *R) {
    static const char *REQ[] = {"quiz me", "test me", "test my knowledge", "give me a question", "ask me a question", "pop quiz", "another question"};
    static const char *GIVEUP[] = {"answer", "reveal", "give up", "i dont know", "i don't know", "idk", "dunno", "skip"};
    static const char *QW[] = {"what", "why", "how", "who", "when", "where", "explain", "tell", "define", "describe"};
    if (has_any_sub(text, REQ, RG_ARRLEN(REQ)) && word_count(text) <= 6) {
        if (B->last_topic < 0) { R->kind = R_UNSURE; R->mood = MOOD_NEUTRAL; R->voice = 1; snprintf(R->tag, sizeof R->tag, "Quiz: nothing to quiz on yet");
            sb_add(&R->raw, "Ask me about a subject first, like \"what is entropy\", then say \"quiz me\" and mans will test thee."); return 1; }
        return make_quiz(B, B->last_topic, R); }
    if (!B->quiz_on) return 0;
    int wc = word_count(text), give = has_any_sub(text, GIVEUP, RG_ARRLEN(GIVEUP)) && wc <= 5, qs = strchr(text, '?') != NULL;
    for (int i = 0; i < (int)RG_ARRLEN(QW); i++) if (prefix_word(text, QW[i])) qs = 1;
    if (!give && (wc > 3 || qs)) { B->quiz_on = 0; return 0; }   /* a real new question: drop the quiz and answer it normally */
    char st1[TOK_LEN], st2[TOK_LEN]; stem_word(B->quiz_ans, st1);
    int ok = 0; if (!give) { Toks tk; tokenize(text, &tk); for (int i = 0; i < tk.n; i++) { stem_word(tk.w[i], st2); if (!strcmp(st1, st2) || !strcmp(tk.w[i], B->quiz_ans)) ok = 1; } }
    R->kind = R_FOLLOW; R->label = B->last_topic; R->cat = B->P.t[B->last_topic].cat; R->voice = 0; R->mood = ok ? MOOD_HAPPY : MOOD_NEUTRAL; R->conf = 1.0f;
    snprintf(R->tag, sizeof R->tag, "Quiz - %s", ok ? "correct" : give ? "revealed" : "not quite");
    if (ok) sb_addf(&R->raw, "Correct, fam! It was \"%s\". Say \"quiz me\" for another, or ask me aught else.", B->quiz_ans);
    else sb_addf(&R->raw, "%s The word was \"%s\". Say \"quiz me\" to try another, or ask me aught else, fam.", give ? "No stress, fam." : "Not quite, fam.", B->quiz_ans);
    B->quiz_on = 0; return 1;
}

static void answer(Brain *B, const char *text0, Reply *R) {
    memset(R, 0, sizeof *R); sb_init(&R->raw); sb_init(&R->tail); R->label = -1; R->mood = MOOD_HAPPY; R->voice = 1;
    char *tx = xstrdup(text0); char *text = trim(tx);
    if (is_sos(text)) { R->kind = R_SOS; R->mood = MOOD_SAD; R->voice = 0; snprintf(R->tag, sizeof R->tag, "Safety check");
        sb_add(&R->raw, B->i_sos >= 0 && B->P.in[B->i_sos].nsay ? B->P.in[B->i_sos].say[0] : "I'm really sorry you're hurting. In Canada you can call or text 9-8-8 any time."); free(tx); return; }
    { Sb mx; sb_init(&mx); if (mathextra_try(text, &mx)) { R->kind = R_TOOL; R->voice = 0; snprintf(R->tag, sizeof R->tag, "Maths engine (exact, offline)"); sb_add(&R->raw, mx.s); sb_free(&mx); free(tx); return; } sb_free(&mx); }
    { const char *tag = ""; if (tool_try(text, &B->rng, &R->raw, &tag)) { R->kind = R_TOOL; snprintf(R->tag, sizeof R->tag, "%s", tag); free(tx); return; } }
    { Sb mo; sb_init(&mo); if (math_try(text, &mo)) { R->kind = R_TOOL; R->voice = 0; snprintf(R->tag, sizeof R->tag, "Maths engine (computed offline)"); sb_add(&R->raw, mo.s); sb_free(&mo); free(tx); return; } sb_free(&mo); }
    /* numbered pick from the last topic search */
    { int allnum = *text != 0 && strlen(text) <= 2; for (const char *p = text; *p; p++) if (!isdigit((unsigned char)*p)) allnum = 0;
      if (allnum && B->nlist) { int k = atoi(text); if (k >= 1 && k <= B->nlist) { set_topic_reply(B, B->list[k - 1], R, "Library: ", 1.0f); free(tx); return; } } }
    static const char *HELPS[] = {"help", "topics", "menu", "what can you do", "what can you explain", "what can you help with", "what can you teach", "what do you know", "what can i ask"};
    for (int i = 0; i < (int)RG_ARRLEN(HELPS); i++) if (prefix_word(text, HELPS[i])) {
        R->kind = R_HELP; snprintf(R->tag, sizeof R->tag, "Library index");
        sb_addf(&R->raw, "Mans can explain %d offline topics across science, engineering, maths, computing, history, Canadian civics, Indigenous history, geography, economics, philosophy, modern AI and frontier science, writing, photography, music, cooking, coffee, health, skiing and more. Ask a direct question, or say \"find topics about energy\". Try \"compare stoicism and existentialism\", then \"tell me more\", \"tldr\" or \"quiz me\". I also do sums (\"15%% of 80\", \"(3+4)*5\", \"square root of 144\"), convert units (\"10 km to miles\", \"20 c to f\"), tell the time, flip a coin and roll dice. And I natter about food, hockey, the TTC, the weather, jokes and the old days. I cannot fetch live facts or browse the web, fam.", B->P.nt);
        free(tx); return; }
    static const char *FINDS[] = {"find topics", "search topics", "topics about", "what topics cover", "show topics about"};
    for (int i = 0; i < (int)RG_ARRLEN(FINDS); i++) if (prefix_word(text, FINDS[i])) {
        const char *rest = text; while (isspace((unsigned char)*rest)) rest++; rest += strlen(FINDS[i]);
        QTok q; lex_prepare(&B->L, rest, &q); float *lex = B->lexv; lex_scores(&B->L, &B->P, &q, lex);
        int ord[10], n = 0; float sc[10];   /* keep the 10 best, sorted descending */
        for (int t = 0; t < B->P.nt; t++) { if (lex[t] <= 0 || (n == 10 && lex[t] <= sc[9])) continue;
            int pos = n < 10 ? n++ : 9; ord[pos] = t; sc[pos] = lex[t];
            while (pos > 0 && sc[pos] > sc[pos - 1]) { float fs = sc[pos]; sc[pos] = sc[pos - 1]; sc[pos - 1] = fs; int ft = ord[pos]; ord[pos] = ord[pos - 1]; ord[pos - 1] = ft; pos--; } }
        while (n > 1 && sc[n - 1] < 0.25f * sc[0]) n--;   /* drop weak tail matches */
        if (n) { R->kind = R_LIST; snprintf(R->tag, sizeof R->tag, "Knowledge index - %d matches", n); B->nlist = n; sb_add(&R->raw, "Mans found these entries, fam:\n\n");
            for (int k = 0; k < n; k++) { B->list[k] = ord[k]; sb_addf(&R->raw, "%d. %s\n", k + 1, B->P.t[ord[k]].title); } sb_add(&R->raw, "\nSay the number for the full explanation."); free(tx); return; }
        break; }
    if (try_quiz(B, text, R)) { free(tx); return; }
    if (try_compare(B, text, R)) { free(tx); return; }
    /* follow-ups about the last topic */
    if (B->last_topic >= 0) {
        static const char *MORE[] = {"explain more", "go deeper", "tell me more", "more detail", "elaborate", "what about that", "why is that", "how so", "go on"};
        static const char *SIMPLE[] = {"simpler", "in simple terms", "explain simply", "eli5", "simple terms"};
        const Topic *T = &B->P.t[B->last_topic];
        static const char *TLDR[] = {"tl;dr", "tldr", "summarise", "summarize", "in one sentence", "key takeaway", "key point", "in a nutshell"};
        if (has_any_sub(text, TLDR, RG_ARRLEN(TLDR)) && word_count(text) <= 8) { R->kind = R_FOLLOW; R->label = B->last_topic; R->cat = T->cat; snprintf(R->tag, sizeof R->tag, "Follow-up - %s", T->title);
            sb_add(&R->raw, "In a nutshell: "); first_sentences(T->body, 1, &R->raw); free(tx); return; }
        if (has_any_sub(text, SIMPLE, RG_ARRLEN(SIMPLE))) { R->kind = R_FOLLOW; R->label = B->last_topic; R->cat = T->cat; snprintf(R->tag, sizeof R->tag, "Follow-up - %s", T->title); sb_add(&R->raw, "In plain terms: "); first_sentences(T->body, 2, &R->raw); free(tx); return; }
        if (has_any_sub(text, MORE, RG_ARRLEN(MORE))) { R->kind = R_FOLLOW; R->label = B->last_topic; R->cat = T->cat; snprintf(R->tag, sizeof R->tag, "Follow-up - %s", T->title); int any = 0;
            sb_addf(&R->raw, "Here is where %s leads next.", T->title);
            for (int i = 0; i < 3; i++) if (T->rel[i] >= 0) { any = 1; sb_addf(&R->raw, "\n\n%s: ", B->P.t[T->rel[i]].title); first_sentences(B->P.t[T->rel[i]].body, 1, &R->raw); }
            if (!any) sb_add(&R->raw, " Ask me a more specific question and I will narrow it down."); else sb_add(&R->raw, "\n\nAsk me about any of those by name for the full story."); free(tx); return; }
    }
    { static const char *MORE0[] = {"explain more", "go deeper", "tell me more", "more detail", "elaborate", "simpler", "eli5"};
      if (B->last_topic < 0 && has_any_sub(text, MORE0, RG_ARRLEN(MORE0)) && strlen(text) < 24) { R->kind = R_UNSURE; R->mood = MOOD_NEUTRAL; snprintf(R->tag, sizeof R->tag, "Follow-up: nothing to expand yet");
          sb_add(&R->raw, "More of what, fam? Mans hath not explained aught yet. Ask me a question first, like \"why is the sky blue\", then say \"tell me more\"."); free(tx); return; } }
    Pick pk; classify(B, text, &pk);
    if (pk.kind == 1) {
        char pre[64]; snprintf(pre, sizeof pre, "Library%s: ", pk.ncorr ? " (spelling fixed)" : "");
        QTok q; lex_prepare(&B->L, text, &q);
        /* recompute lex scores so composition can pull related topics */
        lex_scores(&B->L, &B->P, &q, B->lexv);
        set_topic_reply_q(B, pk.idx, &q, R, pre, pk.p);
        free(tx); return;
    }
    if (pk.kind == 0) {
        int ii = B->cls_intent[pk.idx]; Intent *in = &B->P.in[ii]; R->kind = R_INTENT; R->label = ii; R->conf = pk.p; R->mood = in->mood;
        if (!in->nsay) sb_add(&R->raw, "..."); else sb_add(&R->raw, in->say[B->say_ct[ii]++ % in->nsay]);
        snprintf(R->tag, sizeof R->tag, "Neural net reads: %s - %d%%", in->name, (int)(pk.p * 100 + 0.5f)); free(tx); return; }
    /* unsure */
    R->kind = R_UNSURE; R->mood = MOOD_NEUTRAL; snprintf(R->tag, sizeof R->tag, "Neural net reads: unclear");
    if (B->i_unsure >= 0 && B->P.in[B->i_unsure].nsay) sb_add(&R->raw, B->P.in[B->i_unsure].say[B->say_ct[B->i_unsure]++ % B->P.in[B->i_unsure].nsay]); else sb_add(&R->raw, "I did not catch that.");
    sb_add(&R->raw, " Try asking me to explain "); int st = (B->lib_ct++ * 4) % B->P.nt;
    for (int i = 0; i < 4; i++) { sb_add(&R->raw, B->P.t[(st + i * 7) % B->P.nt].title); sb_add(&R->raw, i == 2 ? ", or " : i < 2 ? ", " : ""); } sb_add(&R->raw, "; or say \"help\" for the full list.");
    free(tx);
}

/* ====================== output ====================== */
static void print_wrapped(FILE *o, const char *s, int indent, int width) {
    int col = indent; const char *p = s;
    for (int i = 0; i < indent; i++) fputc(' ', o);
    while (*p) {
        if (*p == '\n') { fputc('\n', o); for (int i = 0; i < indent; i++) fputc(' ', o); col = indent; p++; continue; }
        if (*p == ' ') { p++; continue; }
        const char *e = p; int wl = 0; while (*e && *e != ' ' && *e != '\n') { if (((unsigned char)*e & 0xC0) != 0x80) wl++; e++; }
        if (col > indent && col + 1 + wl > width) { fputc('\n', o); for (int i = 0; i < indent; i++) fputc(' ', o); col = indent; } else if (col > indent) { fputc(' ', o); col++; }
        fwrite(p, 1, (size_t)(e - p), o); col += wl; p = e;
    }
    fputc('\n', o);
}
static const char *face(int mood) { return mood == MOOD_SAD ? "(;_;)" : mood == MOOD_NEUTRAL ? "(-_-)" : "(^_^)"; }
static void speak(Brain *B, const char *user, Reply *R, Sb *spoken) {
    sb_init(spoken);
    if (!R->voice) sb_add(spoken, R->raw.s); else voice_apply(&B->S, user, R->raw.s, R->cat, spoken);
    if (R->tail.n) sb_add(spoken, R->tail.s);
}
static void print_reply(Brain *B, const char *user, Reply *R, int show_tag) {
    Sb sp; speak(B, user, R, &sp);
    if (g_color) printf("\x1b[1;31mReggie\x1b[0m %s\n", face(R->mood)); else printf("Reggie %s\n", face(R->mood));
    print_wrapped(stdout, sp.s, 2, 78);
    if (show_tag) { if (g_color) printf("\x1b[2m"); print_wrapped(stdout, R->tag, 2, 78); if (g_color) printf("\x1b[0m"); }
    printf("\n"); sb_free(&sp);
}
static void reply_free(Reply *R) { sb_free(&R->raw); sb_free(&R->tail); }

static void print_info(Brain *B) {
    brain_eval(B);
    printf("Sir Reggie of the 6ix v%s\n", RG_VERSION);
    printf("  ReggieNet: %llu parameters (%u hashed buckets x %d dims = %llu embedding weights, dense %llu), %d classes (%d intents + %d topics)\n", ULL(B->N.nparams), (unsigned)NBUCK, EMB_DIM, ULL((size_t)NBUCK * EMB_DIM), ULL(B->N.nd), B->K, B->KI, B->P.nt);
    printf("  trained on %d samples, validation on %d unseen phrasings: train %.1f%%, validation %.1f%%%s\n", B->ntrain, B->nval, B->tracc * 100, B->vaacc * 100, B->loaded ? " (model loaded from cache)" : "");
    if (!B->loaded) printf("  training took %.1f s\n", B->secs);
    printf("  voice: style net %d-%d-%d (fit error %.4f after %d epochs) + rewriter with %d phrase rules and %d -eth verbs\n", S_IN, S_H, S_OUT, B->S.mse, B->S.epochs, NPHR, NETH);
    printf("  memory: page size %llu bytes, %llu bytes in %llu page-aligned allocations\n", ULL(sys_page_size()), ULL(g_page_bytes), ULL(g_page_allocs));
    printf("  pack: %s (%d topics after merging %d duplicates, %d intents)   model: %s\n", B->packdir, B->P.nt, B->ndup, B->P.ni, B->modelpath);
}

#include "serve.h"

/* ====================== modes ====================== */
static int run_chat(Brain *B, int show_tag) {
    printf("\n"); Reply R; answer(B, "hello", &R); reply_free(&R);
    Sb g; sb_init(&g); sb_add(&g, "Good morrow, fair stranger! Wagwan? I am Sir Reggie of the 6ix. Ask me to explain science, engineering, maths, computing, history, geography, Canadian civics, coffee and more; do sums, convert units, or just natter. Say \"help\" for my whole library. I live entirely on thy machine, dun know.");
    print_wrapped(stdout, g.s, 2, 78); printf("\n"); sb_free(&g);
    char line[2048];
    for (;;) {
        printf(g_color ? "\x1b[1myou>\x1b[0m " : "you> "); fflush(stdout);
        if (!fgets(line, sizeof line, stdin)) { printf("\n"); break; }
        char *t = trim(line); if (!*t) continue;
        if (!strcmp(t, "/quit") || !strcmp(t, "/exit") || !strcmp(t, "quit") || !strcmp(t, "exit")) break;
        if (!strcmp(t, "/info")) { print_info(B); continue; }
        printf("\n"); answer(B, t, &R); print_reply(B, t, &R, show_tag); reply_free(&R);
    }
    printf("Fare thee well, fam!\n"); return 0;
}
static int run_test(Brain *B, const char *file) {
    char *txt = read_file(file); if (!txt) { fprintf(stderr, "cannot read %s\n", file); return 2; }
    int n = 0, ok = 0, voice_ok = 0; char *save = NULL;
    for (char *ln = strtok_r(txt, "\n", &save); ln; ln = strtok_r(NULL, "\n", &save)) {
        char *l = trim(ln); if (!*l || *l == '#') continue; char *arrow = strstr(l, " => "); if (!arrow) continue; *arrow = 0; char *q = trim(l), *want = trim(arrow + 4);
        Reply R; B->last_topic = -1; B->nlist = 0; answer(B, q, &R); n++;
        char got[220]; const char *lab = R.kind == R_TOPIC ? B->P.t[R.label].title : R.kind == R_INTENT ? B->P.in[R.label].name : R.kind == R_TOOL ? "tool" : R.kind == R_HELP ? "help" : R.kind == R_LIST ? "list" : R.kind == R_SOS ? "sos" : R.kind == R_UNSURE ? "unsure" : "other";
        snprintf(got, sizeof got, "%s", lab);
        int good = 0; { char *alts = xstrdup(want), *sv2 = NULL; for (char *a = alts; a; a = sv2) { char *bar = strstr(a, " | "); if (bar) { *bar = 0; sv2 = bar + 3; } else sv2 = NULL; char *w = trim(a);
              if (!strcmp(got, w) || (*w == '~' && has_sub(got, w + 1))) { good = 1; break; } } free(alts); }   /* "want" may list alternatives: A | B */
        Sb sp; speak(B, q, &R, &sp); int both = R.kind == R_SOS ? 1 : voice_has_both(sp.s); voice_ok += both;
        if (good) ok++; else printf("MISS  %-48s  want %-28s got %s (%.0f%%)\n", q, want, got, R.conf * 100);
        if (!both) printf("NOVOICE %s\n", q);
        sb_free(&sp); reply_free(&R);
    }
    printf("\nrouting: %d/%d correct (%.1f%%)   voice markers present: %d/%d\n", ok, n, n ? 100.0 * ok / n : 0, voice_ok, n); free(txt);
    return ok == n && voice_ok == n ? 0 : 1;
}
/* --lint: find pack problems without writing queries by hand. (1) every topic must answer to "what is <its title>";
 * (2) a phrase claimed by two topics is a coin flip. Exit status 1 if anything is flagged. */
static int run_lint(Brain *B) {
    int bad = 0, n = B->P.nt;
    for (int t = 0; t < n; t++) {
        const char *ti = B->P.t[t].title; const char *core = starts_with(ti, "The ") ? ti + 4 : ti; char q[400]; snprintf(q, sizeof q, "what is %s", core);
        Reply R; B->last_topic = -1; B->nlist = 0; answer(B, q, &R);
        if (!(R.kind == R_TOPIC && R.label == t)) { const char *got = R.kind == R_TOPIC ? B->P.t[R.label].title : R.kind == R_INTENT ? B->P.in[R.label].name : "(no topic)";
            printf("ROUTE   \"%s\" -> %s%s\n", q, got, B->P.t[t].nph ? "" : "   [topic has no @ph; add one]"); bad++; }
        reply_free(&R);
    }
    for (int a = 0; a < n; a++) for (int i = 0; i < B->P.t[a].nph; i++) for (int b = a + 1; b < n; b++) for (int j = 0; j < B->P.t[b].nph; j++) {
        const Phrase *x = &B->P.t[a].ph[i], *y = &B->P.t[b].ph[j]; int same = x->nt == y->nt; for (int k = 0; same && k < x->nt; k++) if (strcmp(x->t[k], y->t[k])) same = 0;
        if (same) { printf("PHRASE  \"%s %s\" claimed by \"%s\" and \"%s\"\n", x->t[0], x->nt > 1 ? x->t[1] : "", B->P.t[a].title, B->P.t[b].title); bad++; } }
    printf("\nlint: %d topics checked, %d problem%s\n", n, bad, bad == 1 ? "" : "s"); return bad ? 1 : 0;
}
static int run_demo(Brain *B) {
    static const char *Q[] = {"hello", "how are you", "who are you", "why is the sky blue", "explain how vaccines work", "what is 15% of 80", "(3+4)*5", "convert 20 c to f", "10 km to miles", "roll a d20",
                              "tell me about the cn tower", "what is a black hole", "how do I study for exams", "tell me a joke", "you are awesome", "what is the deal with the raptors", "i feel lonely", "tell me more", "asdf qwerty zxcv"};
    for (int i = 0; i < (int)RG_ARRLEN(Q); i++) { printf("you> %s\n", Q[i]); Reply R; answer(B, Q[i], &R); print_reply(B, Q[i], &R, 1); reply_free(&R); }
    return 0;
}

int main(int argc, char **argv) {
    console_init(); Brain *B = (Brain *)xcalloc(1, sizeof(Brain)); B->epochs = 20; B->seed = 7; B->last_topic = -1;
    const char *pack = NULL, *model = NULL, *askq = NULL, *testf = NULL; int retrain = 0, lint = 0, info = 0, demo = 0, tags = 1, quiet = 0, serve = 0, gui = 0, port = 8686; const char *host = "127.0.0.1";
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--pack") && i + 1 < argc) pack = argv[++i]; else if (!strcmp(argv[i], "--model") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "--ask") && i + 1 < argc) askq = argv[++i]; else if (!strcmp(argv[i], "--test") && i + 1 < argc) testf = argv[++i];
        else if (!strcmp(argv[i], "--epochs") && i + 1 < argc) B->epochs = atoi(argv[++i]); else if (!strcmp(argv[i], "--seed") && i + 1 < argc) B->seed = (uint64_t)atoll(argv[++i]);
        else if (!strcmp(argv[i], "--retrain")) retrain = 1; else if (!strcmp(argv[i], "--info")) info = 1; else if (!strcmp(argv[i], "--lint")) lint = 1; else if (!strcmp(argv[i], "--demo")) demo = 1;
        else if (!strcmp(argv[i], "--no-color")) g_color = 0; else if (!strcmp(argv[i], "--no-tags")) tags = 0; else if (!strcmp(argv[i], "--quiet")) quiet = 1; else if (!strcmp(argv[i], "--explain")) g_explain = 1;
        else if (!strcmp(argv[i], "--serve")) serve = 1; else if (!strcmp(argv[i], "--gui")) { serve = 1; gui = 1; }
        else if (!strcmp(argv[i], "--port") && i + 1 < argc) { port = atoi(argv[++i]); if (port < 1 || port > 65535) { fprintf(stderr, "bad --port\n"); return 2; } }
        else if (!strcmp(argv[i], "--host") && i + 1 < argc) host = argv[++i];
        else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) { printf("usage: %s [--ask TEXT] [--test FILE] [--demo] [--info] [--retrain] [--pack DIR] [--model FILE] [--epochs N] [--seed N] [--no-color] [--no-tags] [--quiet] [--explain]\n       %s --gui | --serve [--port N] [--host IP]    (graphical chat in thy browser; --serve skips opening it)\n", argv[0], argv[0]); return 0; }
        else { fprintf(stderr, "unknown option %s (try --help)\n", argv[i]); return 2; }
    }
    if (B->epochs < 1) B->epochs = 1;
    if (!find_packdir(argv[0], pack, B->packdir, sizeof B->packdir)) { fprintf(stderr, "Reggie cannot find his pack/ folder (needs pack/intents.txt). Use --pack DIR or set REGGIE_PACK.\n"); return 1; }
    { const char *env = getenv("REGGIE_MODEL"); snprintf(B->modelpath, sizeof B->modelpath, "%s", model ? model : env ? env : "reggie.nn");
#ifndef _WIN32
      if (serve && !model && !env) {   /* GUI/server mode may start from anywhere (menu, systemd): keep the trained net in the per-user cache */
          const char *xc = getenv("XDG_CACHE_HOME"), *home = getenv("HOME"); char d[560] = "";
          if (xc && *xc) snprintf(d, sizeof d, "%s/reggie", xc); else if (home && *home) snprintf(d, sizeof d, "%s/.cache/reggie", home);
          if (*d) { char p[580]; snprintf(p, sizeof p, "%s", d); for (char *c = p + 1; *c; c++) if (*c == '/') { *c = 0; mkdir(p, 0755); *c = '/'; } mkdir(p, 0755);
              snprintf(B->modelpath, sizeof B->modelpath, "%s/reggie.nn", d); }
      }
#endif
    }
    rng_seed(&B->rng, (uint64_t)time(NULL)); rng_seed(&B->rng, B->rng.s ^ (uint64_t)clock());
    if (!load_pack(B)) { fprintf(stderr, "pack folder %s has no usable topics/intents\n", B->packdir); return 1; }
    lex_build(&B->L, &B->P);
    gen_build(&B->G, &B->P, B->seed); lex_related(&B->L, &B->P); style_train(&B->S, 4000, 0.20f, 7);
    brain_neural(B, retrain, quiet || lint);
    int rc = 0;
    if (info) { print_info(B); }
    else if (serve) rc = run_serve(B, host, port, gui);
    else if (askq) { Reply R; answer(B, askq, &R); print_reply(B, askq, &R, tags); reply_free(&R); }
    else if (lint) rc = run_lint(B);
    else if (testf) rc = run_test(B, testf);
    else if (demo) rc = run_demo(B);
    else { print_info(B); rc = run_chat(B, tags); }
    return rc;
}