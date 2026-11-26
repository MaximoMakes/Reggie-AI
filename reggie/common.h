/* Sir Reggie of the 6ix - common utilities.
 * Plain C11, no dependencies beyond the C library. Works the same on Linux (x86-64, arm64 incl.
 * 16K-page Asahi) and Windows (MinGW-w64). Nothing in here assumes a 4 KiB page. */
#ifndef RG_COMMON_H
#define RG_COMMON_H
#ifndef _WIN32
#define _GNU_SOURCE
#define _POSIX_C_SOURCE 200809L
#else
#define __USE_MINGW_ANSI_STDIO 1
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdarg.h>
#include <math.h>
#include <time.h>
#include <ctype.h>
#include <errno.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <windows.h>
#include <malloc.h>
#else
#include <unistd.h>
#endif

#define RG_VERSION "3.1.0-100M"
#define RG_ARRLEN(a) ((int)(sizeof(a) / sizeof((a)[0])))
#define ULL(x) ((unsigned long long)(x))

/* ---------- memory ---------- */
static void *xmalloc(size_t n) { void *p = malloc(n ? n : 1); if (!p) { fprintf(stderr, "Reggie ran out of memory (%llu bytes)\n", ULL(n)); exit(2); } return p; }
static void *xcalloc(size_t n, size_t m) { void *p = calloc(n ? n : 1, m ? m : 1); if (!p) { fprintf(stderr, "Reggie ran out of memory\n"); exit(2); } return p; }
static void *xrealloc(void *q, size_t n) { void *p = realloc(q, n ? n : 1); if (!p) { fprintf(stderr, "Reggie ran out of memory\n"); exit(2); } return p; }
static char *xstrdup(const char *s) { size_t n = strlen(s) + 1; char *p = (char *)xmalloc(n); memcpy(p, s, n); return p; }
static char *xstrndup(const char *s, size_t n) { char *p = (char *)xmalloc(n + 1); memcpy(p, s, n); p[n] = 0; return p; }

/* ---------- page-size awareness (16K pages on Apple Silicon / Asahi, 64K on some arm64 servers) ----------
 * Big tensors are allocated page-aligned and page-rounded using the *runtime* page size. We never
 * hard-code 4096 and never mmap at fixed offsets. REGGIE_PAGE_SIZE_TEST lets tests pretend the page size is
 * larger (to exercise the alignment arithmetic on a machine that actually has 4K pages). */
static size_t sys_page_size(void) {
    const char *e = getenv("REGGIE_PAGE_SIZE_TEST");
    if (e && atol(e) >= 4096) return (size_t)atol(e);
#ifdef _WIN32
    SYSTEM_INFO si; GetSystemInfo(&si); return si.dwPageSize ? (size_t)si.dwPageSize : 4096;
#else
    long p = sysconf(_SC_PAGESIZE); return p > 0 ? (size_t)p : 4096;
#endif
}
static size_t g_page_bytes = 0, g_page_allocs = 0;
static void *page_alloc(size_t bytes) {
    size_t pg = sys_page_size(), sz = ((bytes + pg - 1) / pg) * pg; void *p = NULL;
    if (!sz) sz = pg;
#ifdef _WIN32
    p = _aligned_malloc(sz, pg);
#else
    if (posix_memalign(&p, pg, sz)) p = NULL;
#endif
    if (!p) { fprintf(stderr, "Reggie ran out of memory (%llu bytes)\n", ULL(sz)); exit(2); }
    memset(p, 0, sz); g_page_bytes += sz; g_page_allocs++; return p;
}
static void page_free(void *p) {
    if (!p) return;
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

/* ---------- RNG (xorshift64*) ---------- */
typedef struct { uint64_t s; } Rng;
static void rng_seed(Rng *r, uint64_t s) { r->s = s * 0x9E3779B97F4A7C15ULL + 0x1234567ULL; if (!r->s) r->s = 1; }
static uint64_t rng_u64(Rng *r) { uint64_t x = r->s; x ^= x >> 12; x ^= x << 25; x ^= x >> 27; r->s = x; return x * 0x2545F4914F6CDD1DULL; }
static double rng_f(Rng *r) { return (double)(rng_u64(r) >> 11) * (1.0 / 9007199254740992.0); }
static int rng_i(Rng *r, int n) { return n <= 0 ? 0 : (int)(rng_u64(r) % (uint64_t)n); }
static float rng_gauss(Rng *r) { double u = rng_f(r) + 1e-12, v = rng_f(r); return (float)(sqrt(-2.0 * log(u)) * cos(6.283185307179586 * v)); }

/* ---------- growable string ---------- */
typedef struct { char *s; size_t n, cap; } Sb;
static void sb_init(Sb *b) { b->cap = 256; b->n = 0; b->s = (char *)xmalloc(b->cap); b->s[0] = 0; }
static void sb_reserve(Sb *b, size_t add) { if (b->n + add + 1 > b->cap) { while (b->n + add + 1 > b->cap) b->cap *= 2; b->s = (char *)xrealloc(b->s, b->cap); } }
static void sb_addn(Sb *b, const char *s, size_t l) { sb_reserve(b, l); memcpy(b->s + b->n, s, l); b->n += l; b->s[b->n] = 0; }
static void sb_add(Sb *b, const char *s) { sb_addn(b, s, strlen(s)); }
static void sb_addc(Sb *b, char c) { sb_addn(b, &c, 1); }
static void sb_addf(Sb *b, const char *fmt, ...) {
    char tmp[1024]; va_list ap; va_start(ap, fmt); int n = vsnprintf(tmp, sizeof tmp, fmt, ap); va_end(ap);
    if (n < 0) return;
    if ((size_t)n < sizeof tmp) { sb_addn(b, tmp, (size_t)n); return; }
    char *big = (char *)xmalloc((size_t)n + 1); va_start(ap, fmt); vsnprintf(big, (size_t)n + 1, fmt, ap); va_end(ap);
    sb_addn(b, big, (size_t)n); free(big);
}
static void sb_free(Sb *b) { free(b->s); b->s = NULL; b->n = b->cap = 0; }
static void sb_clear(Sb *b) { b->n = 0; b->s[0] = 0; }

/* ---------- hashing ---------- */
static uint32_t fnv32(const char *s) { uint32_t h = 2166136261u; for (; *s; s++) { h ^= (unsigned char)*s; h *= 16777619u; } return h; }
static uint32_t hmix(uint32_t h) { h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13; h *= 0xc2b2ae35u; h ^= h >> 16; return h; }
static uint64_t fnv64_add(uint64_t h, const char *s) { for (; *s; s++) { h ^= (unsigned char)*s; h *= 1099511628211ULL; } return h; }

/* ---------- UTF-8 folding (accents -> ASCII, curly quotes -> apostrophe) ---------- */
static int utf8_dec(const unsigned char **pp) {
    const unsigned char *p = *pp; int c = *p;
    if (c < 0x80) { (*pp)++; return c; }
    if ((c & 0xE0) == 0xC0 && (p[1] & 0xC0) == 0x80) { *pp += 2; return ((c & 0x1F) << 6) | (p[1] & 0x3F); }
    if ((c & 0xF0) == 0xE0 && (p[1] & 0xC0) == 0x80 && (p[2] & 0xC0) == 0x80) { *pp += 3; return ((c & 0x0F) << 12) | ((p[1] & 0x3F) << 6) | (p[2] & 0x3F); }
    if ((c & 0xF8) == 0xF0 && (p[1] & 0xC0) == 0x80 && (p[2] & 0xC0) == 0x80 && (p[3] & 0xC0) == 0x80) { *pp += 4; return 0xFFFD; }
    (*pp)++; return 0xFFFD;
}
/* returns lowercase ascii char, '\'' for apostrophes, or 0 for "separator" */
static int fold_cp(int cp) {
    static const char L1[] = "AAAAAAACEEEEIIIIDNOOOOO*OUUUUYTsaaaaaaaceeeeiiiidnooooo/ouuuuyty";
    if (cp < 128) { if (cp >= 'A' && cp <= 'Z') return cp + 32; return cp; }
    if (cp == 0x2019 || cp == 0x2018 || cp == 0x02BC) return '\'';
    if (cp >= 0xC0 && cp <= 0xFF) { int c = L1[cp - 0xC0]; if (c == '*' || c == '/') return 0; return c >= 'A' && c <= 'Z' ? c + 32 : c; }
    if (cp == 0x153 || cp == 0x152) return 'o';
    return 0;
}

/* ---------- edit distance (optimal string alignment), early exit ---------- */
static int osa_dist(const char *a, const char *b, int maxd) {
    int la = (int)strlen(a), lb = (int)strlen(b);
    if (abs(la - lb) > maxd) return maxd + 1;
    if (la > 30 || lb > 30) return maxd + 1;
    int d0[32], d1[32], d2[32], *p2 = d0, *p1 = d1, *cu = d2;
    for (int j = 0; j <= lb; j++) p1[j] = j;
    for (int i = 1; i <= la; i++) {
        cu[0] = i; int rowmin = cu[0];
        for (int j = 1; j <= lb; j++) {
            int cost = a[i - 1] == b[j - 1] ? 0 : 1;
            int v = p1[j] + 1; if (cu[j - 1] + 1 < v) v = cu[j - 1] + 1; if (p1[j - 1] + cost < v) v = p1[j - 1] + cost;
            if (i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] && p2[j - 2] + 1 < v) v = p2[j - 2] + 1;
            cu[j] = v; if (v < rowmin) rowmin = v;
        }
        if (rowmin > maxd) return maxd + 1;
        int *t = p2; p2 = p1; p1 = cu; cu = t;
    }
    return p1[lb];
}

/* ---------- misc ---------- */
static int starts_with(const char *s, const char *p) { return strncmp(s, p, strlen(p)) == 0; }
static int ends_with(const char *s, const char *p) { size_t a = strlen(s), b = strlen(p); return a >= b && !strcmp(s + a - b, p); }
static char *trim(char *s) { while (*s && isspace((unsigned char)*s)) s++; char *e = s + strlen(s); while (e > s && isspace((unsigned char)e[-1])) *--e = 0; return s; }
static void lower_ascii(char *s) { for (; *s; s++) if (*s >= 'A' && *s <= 'Z') *s += 32; }
static int g_quiet = 0;
#endif