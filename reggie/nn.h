/* ReggieNet v2: fastText-style hashed n-gram embedding bag (3 fields) -> 2 ReLU layers -> softmax.
 * Most parameters live in the hashed embedding table (NBUCK x EMB_DIM); the dense part is small and fast.
 * Training: minibatch Adam (lazy/sparse for embeddings), feature dropout, label smoothing, cosine LR. */
#ifndef RG_NN_H
#define RG_NN_H
#include "text.h"
#ifndef _WIN32
#include <pthread.h>
#include <unistd.h>
#else
#include <windows.h>
#endif

static int net_nthreads(void) {
#ifdef _WIN32
    SYSTEM_INFO si; GetSystemInfo(&si); int n = (int)si.dwNumberOfProcessors; return n > 0 ? n : 1;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN); return n > 0 ? (int)n : 1;
#endif
}

/* parallel range helper for Adam / accuracy */
typedef struct { void (*fn)(int, int, void *); void *ud; int lo, hi; } NetParJob;
static void *net_par_worker(void *p) {
    NetParJob *j = (NetParJob *)p; j->fn(j->lo, j->hi, j->ud); return NULL;
}
static void net_parallel(int n, void (*fn)(int, int, void *), void *ud) {
    int T = net_nthreads(); if (T < 1) T = 1; if (T > 16) T = 16; if (n < T * 64) T = 1;
    if (T == 1) { fn(0, n, ud); return; }
    pthread_t th[16]; NetParJob jobs[16];
    int chunk = (n + T - 1) / T;
    for (int t = 0; t < T; t++) {
        jobs[t].fn = fn; jobs[t].ud = ud; jobs[t].lo = t * chunk; jobs[t].hi = jobs[t].lo + chunk; if (jobs[t].hi > n) jobs[t].hi = n;
        if (jobs[t].lo >= jobs[t].hi) { jobs[t].lo = jobs[t].hi = 0; }
#ifndef _WIN32
        if (t == T - 1) fn(jobs[t].lo, jobs[t].hi, ud);
        else pthread_create(&th[t], NULL, net_par_worker, &jobs[t]);
#else
        fn(jobs[t].lo, jobs[t].hi, ud);
#endif
    }
#ifndef _WIN32
    for (int t = 0; t < T - 1; t++) if (jobs[t].hi > jobs[t].lo) pthread_join(th[t], NULL);
#endif
}


#ifndef EMB_DIM
#define EMB_DIM 96
#endif
#ifndef H1
#define H1 320
#endif
#ifndef H2
#define H2 256
#endif
#define IN_DIM (3 * EMB_DIM)

typedef struct {
    int K;
    float *emb;                         /* NBUCK * EMB_DIM (page-aligned) */
    float *dense;                       /* all dense params, contiguous */
    float *W1, *b1, *W2, *b2, *W3, *b3; /* views into dense */
    size_t nd, nparams;
} Net;

static size_t net_dense_count(int K) { return (size_t)IN_DIM * H1 + H1 + (size_t)H1 * H2 + H2 + (size_t)H2 * (size_t)K + (size_t)K; }
static void net_views(Net *n) {
    float *p = n->dense; n->W1 = p; p += IN_DIM * H1; n->b1 = p; p += H1; n->W2 = p; p += H1 * H2; n->b2 = p; p += H2; n->W3 = p; p += (size_t)H2 * n->K; n->b3 = p;
}
static void net_alloc(Net *n, int K) {
    memset(n, 0, sizeof *n); n->K = K; n->nd = net_dense_count(K); n->nparams = (size_t)NBUCK * EMB_DIM + n->nd;
    n->emb = (float *)page_alloc((size_t)NBUCK * EMB_DIM * sizeof(float)); n->dense = (float *)page_alloc(n->nd * sizeof(float)); net_views(n);
}
static void net_free(Net *n) { page_free(n->emb); page_free(n->dense); memset(n, 0, sizeof *n); }

static inline float dotf(const float *a, const float *b, int n) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0; int i = 0;
    for (; i + 8 <= n; i += 8) { s0 += a[i] * b[i]; s1 += a[i + 1] * b[i + 1]; s2 += a[i + 2] * b[i + 2]; s3 += a[i + 3] * b[i + 3]; s4 += a[i + 4] * b[i + 4]; s5 += a[i + 5] * b[i + 5]; s6 += a[i + 6] * b[i + 6]; s7 += a[i + 7] * b[i + 7]; }
    float s = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)); for (; i < n; i++) s += a[i] * b[i]; return s;
}
static inline void axpyf(float *y, float a, const float *x, int n) { for (int i = 0; i < n; i++) y[i] += a * x[i]; }

typedef struct { float P[IN_DIM]; float z1[H1], h1[H1], z2[H2], h2[H2]; } Act;

static void net_forward(const Net *N, const Feats *f, Act *a, float *logits) {
    for (int fl = 0; fl < 3; fl++) {
        float *P = a->P + fl * EMB_DIM; memset(P, 0, EMB_DIM * sizeof(float)); int n = f->n[fl];
        if (!n) continue;
        for (int i = 0; i < n; i++) axpyf(P, 1.0f, N->emb + (size_t)f->idx[fl][i] * EMB_DIM, EMB_DIM);
        float sc = 1.0f / sqrtf((float)n); for (int d = 0; d < EMB_DIM; d++) P[d] *= sc;
    }
    memcpy(a->z1, N->b1, H1 * sizeof(float));
    for (int i = 0; i < IN_DIM; i++) if (a->P[i] != 0.0f) axpyf(a->z1, a->P[i], N->W1 + (size_t)i * H1, H1);
    for (int j = 0; j < H1; j++) a->h1[j] = a->z1[j] > 0 ? a->z1[j] : 0;
    memcpy(a->z2, N->b2, H2 * sizeof(float));
    for (int i = 0; i < H1; i++) if (a->h1[i] != 0.0f) axpyf(a->z2, a->h1[i], N->W2 + (size_t)i * H2, H2);
    for (int j = 0; j < H2; j++) a->h2[j] = a->z2[j] > 0 ? a->z2[j] : 0;
    memcpy(logits, N->b3, (size_t)N->K * sizeof(float));
    for (int i = 0; i < H2; i++) if (a->h2[i] != 0.0f) axpyf(logits, a->h2[i], N->W3 + (size_t)i * N->K, N->K);
}
static void softmax_inplace(float *z, int K) {
    float m = z[0]; for (int i = 1; i < K; i++) if (z[i] > m) m = z[i];
    float s = 0; for (int i = 0; i < K; i++) { z[i] = expf(z[i] - m); s += z[i]; } for (int i = 0; i < K; i++) z[i] /= s;
}

/* ---------- training data ---------- */
typedef struct { int label; uint16_t n[3]; uint32_t *idx; } Sample;
typedef struct { Sample *s; int n, cap; } SampleSet;
static void sset_add(SampleSet *S, const Feats *f, int label) {
    if (S->n >= S->cap) { S->cap = S->cap ? S->cap * 2 : 1024; S->s = (Sample *)xrealloc(S->s, (size_t)S->cap * sizeof(Sample)); }
    Sample *s = &S->s[S->n++]; s->label = label; int tot = f->n[0] + f->n[1] + f->n[2];
    for (int i = 0; i < 3; i++) s->n[i] = (uint16_t)f->n[i];
    s->idx = (uint32_t *)xmalloc((size_t)(tot ? tot : 1) * sizeof(uint32_t)); int o = 0;
    for (int i = 0; i < 3; i++) { memcpy(s->idx + o, f->idx[i], (size_t)f->n[i] * sizeof(uint32_t)); o += f->n[i]; }
}
static void sset_free(SampleSet *S) { for (int i = 0; i < S->n; i++) free(S->s[i].idx); free(S->s); memset(S, 0, sizeof *S); }
static void sample_to_feats(const Sample *s, Feats *f) { int o = 0; for (int i = 0; i < 3; i++) { f->n[i] = s->n[i]; memcpy(f->idx[i], s->idx + o, (size_t)s->n[i] * sizeof(uint32_t)); o += s->n[i]; } }

typedef struct { int epochs, batch; float lr_dense, lr_emb, smooth, drop, wd; uint64_t seed; } TrainCfg;
typedef void (*ProgressFn)(float frac, int epoch, float loss, float tracc, float vaacc, void *ud);

static int net_argmax_sample(const Net *N, const Sample *s, Act *a, float *lg) { Feats f; sample_to_feats(s, &f); net_forward(N, &f, a, lg); int b = 0; for (int k = 1; k < N->K; k++) if (lg[k] > lg[b]) b = k; return b; }
typedef struct { const Net *N; const SampleSet *S; int *ok; } AccCtx;
static void acc_range(int lo, int hi, void *ud) {
    AccCtx *c = (AccCtx *)ud; Act a; float *lg = (float *)xmalloc((size_t)c->N->K * sizeof(float));
    int local = 0;
    for (int i = lo; i < hi; i++) if (net_argmax_sample(c->N, &c->S->s[i], &a, lg) == c->S->s[i].label) local++;
    free(lg); __sync_fetch_and_add(c->ok, local);
}
static float net_accuracy(const Net *N, const SampleSet *S) {
    if (!S->n) return 0; int ok = 0; AccCtx c = { N, S, &ok }; net_parallel(S->n, acc_range, &c); return (float)ok / (float)S->n;
}

static void net_init_random(Net *N, const SampleSet *S, Rng *r) {
    memset(N->emb, 0, (size_t)NBUCK * EMB_DIM * sizeof(float));
    unsigned char *used = (unsigned char *)xcalloc(NBUCK, 1);
    for (int i = 0; i < S->n; i++) { int tot = S->s[i].n[0] + S->s[i].n[1] + S->s[i].n[2]; for (int j = 0; j < tot; j++) used[S->s[i].idx[j]] = 1; }
    for (uint32_t b = 0; b < NBUCK; b++) if (used[b]) for (int d = 0; d < EMB_DIM; d++) N->emb[(size_t)b * EMB_DIM + d] = 0.3f * rng_gauss(r);
    free(used);
    float s1 = sqrtf(2.0f / IN_DIM), s2 = sqrtf(2.0f / H1), s3 = 0.5f * sqrtf(1.0f / H2);
    for (int i = 0; i < IN_DIM * H1; i++) N->W1[i] = s1 * rng_gauss(r);
    for (int i = 0; i < H1 * H2; i++) N->W2[i] = s2 * rng_gauss(r);
    for (size_t i = 0; i < (size_t)H2 * N->K; i++) N->W3[i] = s3 * rng_gauss(r);
    memset(N->b1, 0, H1 * sizeof(float)); memset(N->b2, 0, H2 * sizeof(float)); memset(N->b3, 0, (size_t)N->K * sizeof(float));
}


typedef struct {
    float *gd, *md, *vd, *dense; size_t lo, hi; float lrd, wd, b1c, b2c, eps;
} DenseAdamArg;
static void *dense_adam_th(void *p) {
    DenseAdamArg *a = (DenseAdamArg *)p;
    for (size_t i = a->lo; i < a->hi; i++) {
        float gi = a->gd[i];
        a->md[i] = a->b1c * a->md[i] + (1 - a->b1c) * gi;
        a->vd[i] = a->b2c * a->vd[i] + (1 - a->b2c) * gi * gi;
        a->dense[i] -= a->lrd * (a->md[i] / (sqrtf(a->vd[i]) + a->eps) + a->wd * a->dense[i]);
        a->gd[i] = 0;
    }
    return NULL;
}
typedef struct {
    float *gE, *mE, *vE, *emb; uint32_t *touched; int lo, hi; float lre, b1c, b2c, eps;
} EmbAdamArg;
static void *emb_adam_th(void *p) {
    EmbAdamArg *a = (EmbAdamArg *)p;
    for (int t = a->lo; t < a->hi; t++) {
        size_t o = (size_t)a->touched[t] * EMB_DIM;
        for (int d = 0; d < EMB_DIM; d++) {
            float gi = a->gE[o + d];
            a->mE[o + d] = a->b1c * a->mE[o + d] + (1 - a->b1c) * gi;
            a->vE[o + d] = a->b2c * a->vE[o + d] + (1 - a->b2c) * gi * gi;
            a->emb[o + d] -= a->lre * a->mE[o + d] / (sqrtf(a->vE[o + d]) + a->eps);
            a->gE[o + d] = 0;
        }
    }
    return NULL;
}
static void adam_dense_parallel(float *gd, float *md, float *vd, float *dense, size_t nd, float lrd, float wd, float b1c, float b2c, float eps) {
    int T = net_nthreads(); if (T > 8) T = 8; if ((int)nd < T * 2048) T = 1;
    if (T <= 1) { DenseAdamArg a = { gd, md, vd, dense, 0, nd, lrd, wd, b1c, b2c, eps }; dense_adam_th(&a); return; }
#ifndef _WIN32
    pthread_t th[8]; DenseAdamArg args[8]; size_t chunk = (nd + (size_t)T - 1) / (size_t)T;
    for (int t = 0; t < T; t++) {
        args[t] = (DenseAdamArg){ gd, md, vd, dense, (size_t)t * chunk, 0, lrd, wd, b1c, b2c, eps };
        args[t].hi = args[t].lo + chunk; if (args[t].hi > nd) args[t].hi = nd;
        if (t == T - 1) dense_adam_th(&args[t]);
        else pthread_create(&th[t], NULL, dense_adam_th, &args[t]);
    }
    for (int t = 0; t < T - 1; t++) pthread_join(th[t], NULL);
#else
    DenseAdamArg a = { gd, md, vd, dense, 0, nd, lrd, wd, b1c, b2c, eps }; dense_adam_th(&a);
#endif
}
static void adam_emb_parallel(float *gE, float *mE, float *vE, float *emb, uint32_t *touched, int nt, float lre, float b1c, float b2c, float eps) {
    int T = net_nthreads(); if (T > 8) T = 8; if (nt < T * 8) T = 1;
    if (T <= 1) { EmbAdamArg a = { gE, mE, vE, emb, touched, 0, nt, lre, b1c, b2c, eps }; emb_adam_th(&a); return; }
#ifndef _WIN32
    pthread_t th[8]; EmbAdamArg args[8]; int chunk = (nt + T - 1) / T;
    for (int t = 0; t < T; t++) {
        args[t] = (EmbAdamArg){ gE, mE, vE, emb, touched, t * chunk, 0, lre, b1c, b2c, eps };
        args[t].hi = args[t].lo + chunk; if (args[t].hi > nt) args[t].hi = nt;
        if (t == T - 1) emb_adam_th(&args[t]);
        else pthread_create(&th[t], NULL, emb_adam_th, &args[t]);
    }
    for (int t = 0; t < T - 1; t++) pthread_join(th[t], NULL);
#else
    EmbAdamArg a = { gE, mE, vE, emb, touched, 0, nt, lre, b1c, b2c, eps }; emb_adam_th(&a);
#endif
}

/* ---- parallel minibatch worker (one thread handles a slice of the batch) ---- */
typedef struct {
    const Net *N;
    const Sample *samples; /* pre-resolved pointers for this slice */
    int ns, K, bid;
    float drop, smooth, inv;
    float *gd;               /* thread-local dense grads, size nd */
    size_t nd;
    /* emb updates deferred: list of (row, scale, dP_field0..2) */
    uint32_t *erow; float *esc; float *edP; int ne, ne_cap; /* ne updates, edP is ne * IN_DIM */
    double loss; int ok;
    uint64_t seed;
} BatchSlice;

static void batch_slice_run(BatchSlice *W) {
    Rng rng; rng_seed(&rng, W->seed);
    Act act; Feats f, g;
    float *pp = (float *)xmalloc((size_t)W->K * sizeof(float));
    float *dz3 = (float *)xmalloc((size_t)W->K * sizeof(float));
    float dh2[H2], dz2[H2], dh1[H1], dz1[H1], dP[IN_DIM];
    float *gW1 = W->gd, *gb1 = gW1 + IN_DIM * H1, *gW2 = gb1 + H1, *gb2 = gW2 + H1 * H2, *gW3 = gb2 + H2, *gb3 = gW3 + (size_t)H2 * W->K;
    for (int si = 0; si < W->ns; si++) {
        const Sample *s = &W->samples[si];
        sample_to_feats(s, &f);
        for (int fl = 0; fl < 3; fl++) {
            int m = 0;
            for (int i = 0; i < f.n[fl]; i++)
                if (rng_f(&rng) >= W->drop || (f.n[fl] - i) == 1)
                    g.idx[fl][m++] = f.idx[fl][i];
            if (!m && f.n[fl]) g.idx[fl][m++] = f.idx[fl][0];
            g.n[fl] = m;
        }
        net_forward(W->N, &g, &act, pp); softmax_inplace(pp, W->K);
        int best = 0; for (int k = 1; k < W->K; k++) if (pp[k] > pp[best]) best = k;
        W->ok += best == s->label;
        float eps_s = W->smooth, off = eps_s / (float)W->K, on = 1.0f - eps_s + off;
        W->loss += -log((double)pp[s->label] + 1e-9);
        for (int k = 0; k < W->K; k++) dz3[k] = (pp[k] - (k == s->label ? on : off)) * W->inv;
        for (int i = 0; i < H2; i++) {
            dh2[i] = 0;
            if (act.z2[i] > 0) { axpyf(gW3 + (size_t)i * W->K, act.h2[i], dz3, W->K); dh2[i] = dotf(W->N->W3 + (size_t)i * W->K, dz3, W->K); }
        }
        for (int k = 0; k < W->K; k++) gb3[k] += dz3[k];
        for (int j = 0; j < H2; j++) { dz2[j] = dh2[j]; gb2[j] += dz2[j]; }
        for (int i = 0; i < H1; i++) {
            dh1[i] = 0;
            if (act.z1[i] > 0) { axpyf(gW2 + (size_t)i * H2, act.h1[i], dz2, H2); dh1[i] = dotf(W->N->W2 + (size_t)i * H2, dz2, H2); }
        }
        for (int j = 0; j < H1; j++) { dz1[j] = dh1[j]; gb1[j] += dz1[j]; }
        for (int i = 0; i < IN_DIM; i++) {
            if (act.P[i] != 0.0f) axpyf(gW1 + (size_t)i * H1, act.P[i], dz1, H1);
            dP[i] = dotf(W->N->W1 + (size_t)i * H1, dz1, H1);
        }
        for (int fl = 0; fl < 3; fl++) {
            int n = g.n[fl]; if (!n) continue;
            float sc = 1.0f / sqrtf((float)n);
            for (int i = 0; i < n; i++) {
                if (W->ne >= W->ne_cap) {
                    W->ne_cap = W->ne_cap ? W->ne_cap * 2 : 256;
                    W->erow = (uint32_t *)xrealloc(W->erow, (size_t)W->ne_cap * sizeof(uint32_t));
                    W->esc = (float *)xrealloc(W->esc, (size_t)W->ne_cap * sizeof(float));
                    W->edP = (float *)xrealloc(W->edP, (size_t)W->ne_cap * EMB_DIM * sizeof(float));
                }
                W->erow[W->ne] = g.idx[fl][i];
                W->esc[W->ne] = sc;
                memcpy(W->edP + (size_t)W->ne * EMB_DIM, dP + fl * EMB_DIM, EMB_DIM * sizeof(float));
                W->ne++;
            }
        }
    }
    free(pp); free(dz3);
}
static void *batch_slice_th(void *p) { batch_slice_run((BatchSlice *)p); return NULL; }

static void net_train(Net *N, const SampleSet *tr, const SampleSet *va, const TrainCfg *cfg, ProgressFn cb, void *ud) {
    Rng r; rng_seed(&r, cfg->seed); net_init_random(N, tr, &r);
    int K = N->K, B = cfg->batch; size_t nd = N->nd, ne = (size_t)NBUCK * EMB_DIM;
    float *gd = (float *)page_alloc(nd * sizeof(float)), *md = (float *)page_alloc(nd * sizeof(float)), *vd = (float *)page_alloc(nd * sizeof(float));
    float *gE = (float *)page_alloc(ne * sizeof(float)), *mE = (float *)page_alloc(ne * sizeof(float)), *vE = (float *)page_alloc(ne * sizeof(float));
    uint32_t *stamp = (uint32_t *)xcalloc(NBUCK, sizeof(uint32_t)), *touched = (uint32_t *)xmalloc(NBUCK * sizeof(uint32_t));
    int *order = (int *)xmalloc((size_t)tr->n * sizeof(int)); for (int i = 0; i < tr->n; i++) order[i] = i;
    long step = 0; int nbatch_total = cfg->epochs * ((tr->n + B - 1) / B), bid = 0;
    const float b1c = 0.9f, b2c = 0.999f, eps = 1e-8f;
    int Tmax = net_nthreads(); if (Tmax < 1) Tmax = 1; if (Tmax > 16) Tmax = 16;
#ifdef _WIN32
    Tmax = 1; /* keep Windows path simple; Adam still parallel on Linux */
#endif

    Sample *slice_buf = (Sample *)xmalloc((size_t)B * sizeof(Sample));

    for (int ep = 0; ep < cfg->epochs; ep++) {
        for (int i = tr->n - 1; i > 0; i--) { int j = rng_i(&r, i + 1); int t = order[i]; order[i] = order[j]; order[j] = t; }
        double lossSum = 0; int ok = 0, seen = 0;
        for (int b0 = 0; b0 < tr->n; b0 += B) {
            int b1 = b0 + B < tr->n ? b0 + B : tr->n; int nb = b1 - b0; int nt = 0; bid++;
            memset(gd, 0, nd * sizeof(float));
            float inv = 1.0f / (float)nb;

            int T = Tmax; if (nb < T * 2) T = 1; if (T > nb) T = nb;
            BatchSlice ws[16]; pthread_t th[16];
            int chunk = (nb + T - 1) / T;
            for (int t = 0; t < T; t++) {
                int lo = t * chunk, hi = lo + chunk; if (hi > nb) hi = nb;
                ws[t].N = N; ws[t].ns = hi - lo; ws[t].K = K; ws[t].bid = bid;
                ws[t].drop = cfg->drop; ws[t].smooth = cfg->smooth; ws[t].inv = inv;
                ws[t].nd = nd; ws[t].gd = (float *)xmalloc(nd * sizeof(float)); memset(ws[t].gd, 0, nd * sizeof(float));
                ws[t].erow = NULL; ws[t].esc = NULL; ws[t].edP = NULL; ws[t].ne = 0; ws[t].ne_cap = 0;
                ws[t].loss = 0; ws[t].ok = 0;
                ws[t].seed = cfg->seed + (uint64_t)ep * 100003ULL + (uint64_t)bid * 97ULL + (uint64_t)t * 13ULL;
                /* copy sample structs for this slice (Sample is POD of indices) */
                Sample *mys = (Sample *)xmalloc((size_t)ws[t].ns * sizeof(Sample));
                for (int i = 0; i < ws[t].ns; i++) mys[i] = tr->s[order[b0 + lo + i]];
                ws[t].samples = mys;
            }
            if (T == 1) {
                batch_slice_run(&ws[0]);
            } else {
                for (int t = 0; t < T - 1; t++) pthread_create(&th[t], NULL, batch_slice_th, &ws[t]);
                batch_slice_run(&ws[T - 1]);
                for (int t = 0; t < T - 1; t++) pthread_join(th[t], NULL);
            }
            /* reduce dense grads + emb updates */
            for (int t = 0; t < T; t++) {
                for (size_t i = 0; i < nd; i++) gd[i] += ws[t].gd[i];
                lossSum += ws[t].loss; ok += ws[t].ok; seen += ws[t].ns;
                for (int u = 0; u < ws[t].ne; u++) {
                    uint32_t row = ws[t].erow[u];
                    if (stamp[row] != (uint32_t)bid) { stamp[row] = (uint32_t)bid; touched[nt++] = row; }
                    axpyf(gE + (size_t)row * EMB_DIM, ws[t].esc[u], ws[t].edP + (size_t)u * EMB_DIM, EMB_DIM);
                }
                free(ws[t].gd); free((void *)ws[t].samples); free(ws[t].erow); free(ws[t].esc); free(ws[t].edP);
            }

            step++; float prog = (float)step / (float)nbatch_total, cosf_ = 0.03f + 0.97f * 0.5f * (1.0f + cosf(3.14159265f * prog));
            float bc = sqrtf(1.0f - powf(b2c, (float)step)) / (1.0f - powf(b1c, (float)step));
            float lrd = cfg->lr_dense * cosf_ * bc, lre = cfg->lr_emb * cosf_ * bc;
            adam_dense_parallel(gd, md, vd, N->dense, nd, lrd, cfg->wd, b1c, b2c, eps);
            adam_emb_parallel(gE, mE, vE, N->emb, touched, nt, lre, b1c, b2c, eps);
            if (cb && (bid % 20 == 0)) cb((float)step / (float)nbatch_total, ep, (float)(lossSum / (seen ? seen : 1)), (float)ok / (float)(seen ? seen : 1), -1.0f, ud);
        }
        float vacc = va && va->n ? net_accuracy(N, va) : -1.0f;
        if (cb) cb((float)(ep + 1) / (float)cfg->epochs, ep, (float)(lossSum / (seen ? seen : 1)), (float)ok / (float)(seen ? seen : 1), vacc, ud);
    }
    free(slice_buf);
    page_free(gd); page_free(md); page_free(vd); page_free(gE); page_free(mE); page_free(vE); free(stamp); free(touched); free(order);
}

/* ---------- save / load (embedding rows int8 + per-row scale, all-zero rows skipped; dense float32) ---------- */
#define NN_MAGIC "REGGIENN"
typedef struct { char magic[8]; uint32_t ver, nbits, edim, h1, h2, K; uint64_t packhash, nparams; } NNHeader;

static void net_quantize_roundtrip(Net *N) {
    for (uint32_t b = 0; b < NBUCK; b++) {
        float *row = N->emb + (size_t)b * EMB_DIM, mx = 0; for (int d = 0; d < EMB_DIM; d++) { float v = fabsf(row[d]); if (v > mx) mx = v; }
        if (mx == 0) continue; float sc = mx / 127.0f; for (int d = 0; d < EMB_DIM; d++) row[d] = roundf(row[d] / sc) * sc;
    }
}
static int net_save(const Net *N, const char *path, uint64_t packhash) {
    FILE *fp = fopen(path, "wb"); if (!fp) return 1;
    NNHeader h; memset(&h, 0, sizeof h); memcpy(h.magic, NN_MAGIC, 8); h.ver = 2; h.nbits = NB_BITS; h.edim = EMB_DIM; h.h1 = H1; h.h2 = H2; h.K = (uint32_t)N->K; h.packhash = packhash; h.nparams = N->nparams;
    fwrite(&h, sizeof h, 1, fp);
    for (uint32_t b = 0; b < NBUCK; b++) {
        const float *row = N->emb + (size_t)b * EMB_DIM; float mx = 0; for (int d = 0; d < EMB_DIM; d++) { float v = fabsf(row[d]); if (v > mx) mx = v; }
        float sc = mx / 127.0f; fwrite(&sc, 4, 1, fp);
        if (mx > 0) { signed char q[EMB_DIM]; for (int d = 0; d < EMB_DIM; d++) q[d] = (signed char)lrintf(row[d] / sc); fwrite(q, 1, EMB_DIM, fp); }
    }
    fwrite(N->dense, sizeof(float), N->nd, fp); int bad = ferror(fp); fclose(fp); return bad;
}
/* 0 ok, 1 missing, 2 incompatible (different architecture / topic set) */
static int net_load(Net *N, const char *path, int K, uint64_t packhash) {
    FILE *fp = fopen(path, "rb"); if (!fp) return 1;
    NNHeader h; if (fread(&h, sizeof h, 1, fp) != 1 || memcmp(h.magic, NN_MAGIC, 8) || h.ver != 2 || h.nbits != NB_BITS || h.edim != EMB_DIM || h.h1 != H1 || h.h2 != H2 || (int)h.K != K || h.packhash != packhash) { fclose(fp); return 2; }
    net_alloc(N, K);
    for (uint32_t b = 0; b < NBUCK; b++) {
        float sc; if (fread(&sc, 4, 1, fp) != 1) { fclose(fp); net_free(N); return 2; }
        if (sc != 0) { signed char q[EMB_DIM]; if (fread(q, 1, EMB_DIM, fp) != EMB_DIM) { fclose(fp); net_free(N); return 2; } float *row = N->emb + (size_t)b * EMB_DIM; for (int d = 0; d < EMB_DIM; d++) row[d] = (float)q[d] * sc; }
    }
    if (fread(N->dense, sizeof(float), N->nd, fp) != N->nd) { fclose(fp); net_free(N); return 2; }
    fclose(fp); return 0;
}
#endif