/* Sir Reggie of the 6ix - built-in local web server (the GUI).
 * Pure POSIX sockets, no libraries. The UI (ui/index.html) is compiled into the binary via ui_html.h.
 * Single-threaded on purpose: Brain keeps conversation state and is not thread-safe.
 * Safe by default: binds to 127.0.0.1, rejects foreign Host/Origin headers (DNS-rebinding / CSRF),
 * and requires application/json for POSTs. */
#ifndef RG_SERVE_H
#define RG_SERVE_H
#ifdef _WIN32
static int run_serve(Brain *B, const char *host, int port, int open_browser) { (void)B; (void)host; (void)port; (void)open_browser; fprintf(stderr, "--serve/--gui is not available in the Windows build\n"); return 2; }
#else
#include <sys/socket.h>
#include <sys/wait.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <signal.h>
#include <pthread.h>
#include "ui_html.h"

#define SV_MAX_REQ 16384

static volatile sig_atomic_t g_stop = 0;
static pthread_mutex_t g_brain_mu = PTHREAD_MUTEX_INITIALIZER;   /* Brain holds conversation state: one request thinks at a time */
static volatile int g_nconn = 0;
static void sv_on_signal(int s) { (void)s; g_stop = 1; }

static void sv_json_str(Sb *o, const char *s) {
    sb_addc(o, '"');
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        switch (*p) {
            case '"': sb_add(o, "\\\""); break; case '\\': sb_add(o, "\\\\"); break;
            case '\n': sb_add(o, "\\n"); break; case '\r': sb_add(o, "\\r"); break; case '\t': sb_add(o, "\\t"); break;
            default: if (*p < 0x20) sb_addf(o, "\\u%04x", *p); else sb_addc(o, (char)*p);
        }
    }
    sb_addc(o, '"');
}

/* Extract the string value of "key" from a flat JSON object. Returns malloc'd UTF-8 or NULL. */
static char *sv_json_get(const char *js, const char *key) {
    char pat[64]; snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(js, pat); if (!p) return NULL;
    p += strlen(pat); while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    if (*p != ':') return NULL; p++;
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') p++;
    if (*p != '"') return NULL; p++;
    Sb o; sb_init(&o);
    while (*p && *p != '"') {
        if (*p != '\\') { sb_addc(&o, *p++); continue; }
        p++;
        switch (*p) {
            case 'n': sb_addc(&o, '\n'); p++; break; case 't': sb_addc(&o, '\t'); p++; break; case 'r': sb_addc(&o, '\r'); p++; break;
            case 'b': case 'f': sb_addc(&o, ' '); p++; break;
            case 'u': {
                unsigned cp = 0; int ok = 1; for (int i = 1; i <= 4; i++) { int c = p[i]; if (!isxdigit(c)) { ok = 0; break; } cp = cp * 16 + (unsigned)(c <= '9' ? c - '0' : (c | 32) - 'a' + 10); }
                if (!ok) { p++; break; }
                p += 5;
                if (cp >= 0xD800 && cp < 0xDC00 && p[0] == '\\' && p[1] == 'u') {   /* surrogate pair */
                    unsigned lo = 0; int ok2 = 1; for (int i = 2; i <= 5; i++) { int c = p[i]; if (!isxdigit(c)) { ok2 = 0; break; } lo = lo * 16 + (unsigned)(c <= '9' ? c - '0' : (c | 32) - 'a' + 10); }
                    if (ok2 && lo >= 0xDC00 && lo < 0xE000) { cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00); p += 6; }
                }
                if (cp < 0x80) sb_addc(&o, (char)cp);
                else if (cp < 0x800) { sb_addc(&o, (char)(0xC0 | (cp >> 6))); sb_addc(&o, (char)(0x80 | (cp & 0x3F))); }
                else if (cp < 0x10000) { sb_addc(&o, (char)(0xE0 | (cp >> 12))); sb_addc(&o, (char)(0x80 | ((cp >> 6) & 0x3F))); sb_addc(&o, (char)(0x80 | (cp & 0x3F))); }
                else { sb_addc(&o, (char)(0xF0 | (cp >> 18))); sb_addc(&o, (char)(0x80 | ((cp >> 12) & 0x3F))); sb_addc(&o, (char)(0x80 | ((cp >> 6) & 0x3F))); sb_addc(&o, (char)(0x80 | (cp & 0x3F))); }
                break; }
            default: if (*p) sb_addc(&o, *p++); break;   /* \" \\ \/ and anything else */
        }
    }
    return o.s;
}

static void sv_send(int fd, int code, const char *status, const char *ctype, const char *body, size_t len) {
    char h[512];
    int n = snprintf(h, sizeof h, "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nCache-Control: no-store\r\n"
                     "X-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\n"
                     "Content-Security-Policy: default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src 'self' data:; connect-src 'self'\r\n"
                     "Connection: close\r\n\r\n", code, status, ctype, len);
    (void)!write(fd, h, (size_t)n);
    size_t off = 0; while (off < len) { ssize_t w = write(fd, body + off, len - off); if (w <= 0) break; off += (size_t)w; }
}
static void sv_err(int fd, int code, const char *status, const char *msg) {
    Sb o; sb_init(&o); sb_add(&o, "{\"error\":"); sv_json_str(&o, msg); sb_addc(&o, '}');
    sv_send(fd, code, status, "application/json; charset=utf-8", o.s, o.n); sb_free(&o);
}

/* case-insensitive header lookup inside the header block; copies value (trimmed) to out */
static int sv_header(const char *hdrs, const char *name, char *out, size_t cap) {
    size_t nl = strlen(name); const char *p = hdrs;
    while (p && *p) {
        const char *eol = strstr(p, "\r\n"); size_t ll = eol ? (size_t)(eol - p) : strlen(p);
        if (ll > nl && p[nl] == ':' && !strncasecmp(p, name, nl)) {
            const char *v = p + nl + 1; while (v < p + ll && (*v == ' ' || *v == '\t')) v++;
            size_t vl = (size_t)(p + ll - v); if (vl >= cap) vl = cap - 1; memcpy(out, v, vl); out[vl] = 0; return 1;
        }
        p = eol ? eol + 2 : NULL;
    }
    out[0] = 0; return 0;
}

/* "host:port" / "[::1]:port" -> bare host, lowercase */
static void sv_bare_host(const char *in, char *out, size_t cap) {
    const char *s = strstr(in, "://"); s = s ? s + 3 : in;
    size_t i = 0;
    if (*s == '[') { s++; while (*s && *s != ']' && i + 1 < cap) out[i++] = (char)tolower((unsigned char)*s++); }
    else while (*s && *s != ':' && *s != '/' && i + 1 < cap) out[i++] = (char)tolower((unsigned char)*s++);
    out[i] = 0;
}
static int sv_is_loopback_name(const char *h) { return !strcmp(h, "localhost") || !strcmp(h, "127.0.0.1") || !strcmp(h, "::1"); }

typedef struct { int loopback_only; } SvCfg;

static void sv_handle(Brain *B, int fd, const SvCfg *cfg) {
    struct timeval tv = {5, 0}; setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv); setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
    char *buf = (char *)xmalloc(SV_MAX_REQ + 1); size_t got = 0; char *hend = NULL;
    while (got < SV_MAX_REQ) {
        ssize_t r = read(fd, buf + got, SV_MAX_REQ - got); if (r <= 0) break; got += (size_t)r; buf[got] = 0;
        if ((hend = strstr(buf, "\r\n\r\n"))) break;
    }
    if (!hend) { if (got) sv_err(fd, 400, "Bad Request", "incomplete request"); free(buf); return; }
    *hend = 0; char *body = hend + 4; size_t have = got - (size_t)(body - buf);
    char method[8] = {0}, path[256] = {0};
    if (sscanf(buf, "%7s %255s", method, path) != 2) { sv_err(fd, 400, "Bad Request", "bad request line"); free(buf); return; }
    char *q = strchr(path, '?'); if (q) *q = 0;
    const char *hdrs = strstr(buf, "\r\n"); hdrs = hdrs ? hdrs + 2 : "";
    char host[200], origin[300], ctype[100], clen[32];
    sv_header(hdrs, "Host", host, sizeof host); sv_header(hdrs, "Origin", origin, sizeof origin);
    sv_header(hdrs, "Content-Type", ctype, sizeof ctype); sv_header(hdrs, "Content-Length", clen, sizeof clen);
    /* DNS-rebinding guard: a loopback-only server only answers to loopback host names */
    if (cfg->loopback_only) { char bh[200]; sv_bare_host(host, bh, sizeof bh); if (!sv_is_loopback_name(bh)) { sv_err(fd, 403, "Forbidden", "bad Host header"); free(buf); return; } }
    /* CSRF guard: if the browser sent an Origin, it must match the Host we were addressed by */
    if (origin[0] && strcmp(origin, "null") != 0) { char oh[300], hh[200]; sv_bare_host(origin, oh, sizeof oh); sv_bare_host(host, hh, sizeof hh); if (strcmp(oh, hh)) { sv_err(fd, 403, "Forbidden", "cross-origin request refused"); free(buf); return; } }

    if (!strcmp(method, "GET") && (!strcmp(path, "/") || !strcmp(path, "/index.html"))) {
        sv_send(fd, 200, "OK", "text/html; charset=utf-8", (const char *)UI_HTML, UI_HTML_LEN);
    } else if (!strcmp(method, "GET") && !strcmp(path, "/favicon.ico")) {
        sv_send(fd, 204, "No Content", "image/x-icon", "", 0);
    } else if (!strcmp(method, "GET") && !strcmp(path, "/api/info")) {
        Sb o; sb_init(&o); pthread_mutex_lock(&g_brain_mu); brain_eval(B);
        sb_addf(&o, "{\"version\":\"%s\",\"params\":%llu,\"classes\":%d,\"intents\":%d,\"topics\":%d,\"train\":%d,\"val\":%d,\"train_acc\":%.4f,\"val_acc\":%.4f,\"page_size\":%llu,\"cached\":%s,\"pack\":",
                RG_VERSION, ULL(B->N.nparams), B->K, B->KI, B->P.nt, B->ntrain, B->nval, (double)B->tracc, (double)B->vaacc, ULL(sys_page_size()), B->loaded ? "true" : "false");
        sv_json_str(&o, B->packdir); sb_addc(&o, '}'); pthread_mutex_unlock(&g_brain_mu);
        sv_send(fd, 200, "OK", "application/json; charset=utf-8", o.s, o.n); sb_free(&o);
    } else if (!strcmp(method, "POST") && !strcmp(path, "/api/reset")) {
        if (!strstr(ctype, "application/json")) { sv_err(fd, 415, "Unsupported Media Type", "send application/json"); }
        else { pthread_mutex_lock(&g_brain_mu); B->last_topic = -1; B->nlist = 0; pthread_mutex_unlock(&g_brain_mu); sv_send(fd, 200, "OK", "application/json", "{\"ok\":true}", 11); }
    } else if (!strcmp(method, "POST") && !strcmp(path, "/api/chat")) {
        size_t want = (size_t)atol(clen);
        if (!strstr(ctype, "application/json")) { sv_err(fd, 415, "Unsupported Media Type", "send application/json"); }
        else if (want == 0 || want > 8192 || (size_t)(body - buf) + want > SV_MAX_REQ) { sv_err(fd, 413, "Payload Too Large", "message must be 1-8192 bytes"); }
        else {
            while (have < want) { ssize_t r = read(fd, buf + (body - buf) + have, want - have); if (r <= 0) break; have += (size_t)r; }
            body[have < want ? have : want] = 0;
            char *text = sv_json_get(body, "text");
            if (!text || !*trim(text)) { sv_err(fd, 400, "Bad Request", "missing \"text\""); }
            else {
                char *t = trim(text); Reply R; Sb sp;
                struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
                pthread_mutex_lock(&g_brain_mu); answer(B, t, &R); speak(B, t, &R, &sp); pthread_mutex_unlock(&g_brain_mu);
                clock_gettime(CLOCK_MONOTONIC, &t1);
                double ms = (t1.tv_sec - t0.tv_sec) * 1000.0 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
                int nchars = (int)sp.n; double tps = (ms > 0.5) ? (nchars / 4.0) / (ms / 1000.0) : 0;
                Sb o; sb_init(&o); sb_add(&o, "{\"reply\":"); sv_json_str(&o, sp.s);
                sb_add(&o, ",\"tag\":"); sv_json_str(&o, R.tag);
                sb_addf(&o, ",\"mood\":%d,\"face\":", R.mood); sv_json_str(&o, face(R.mood));
                sb_addf(&o, ",\"kind\":%d,\"conf\":%.3f,\"ms\":%.1f,\"tps\":%.0f,\"chars\":%d}", R.kind, (double)R.conf, ms, tps, nchars);
                sv_send(fd, 200, "OK", "application/json; charset=utf-8", o.s, o.n);
                sb_free(&o); sb_free(&sp); reply_free(&R);
            }
            free(text);
        }
    } else if (!strcmp(path, "/") || !strncmp(path, "/api/", 5)) {
        sv_err(fd, 405, "Method Not Allowed", "method not allowed");
    } else {
        sv_err(fd, 404, "Not Found", "not found");
    }
    free(buf);
}

typedef struct { Brain *B; int fd; SvCfg cfg; } SvConn;
static void *sv_thread(void *arg) {
    SvConn *c = (SvConn *)arg; sv_handle(c->B, c->fd, &c->cfg); close(c->fd); free(c);
    __sync_fetch_and_sub(&g_nconn, 1); return NULL;
}

static void sv_open_browser(const char *url) {
    pid_t pid = fork();
    if (pid == 0) {   /* child: detach, silence, try the usual openers */
        setsid(); if (!freopen("/dev/null", "w", stdout)) _exit(1); if (!freopen("/dev/null", "w", stderr)) _exit(1);
        execlp("xdg-open", "xdg-open", url, (char *)NULL); execlp("gio", "gio", "open", url, (char *)NULL);
        execlp("sensible-browser", "sensible-browser", url, (char *)NULL); _exit(1);
    }
}

static int run_serve(Brain *B, const char *host, int port, int open_browser) {
    signal(SIGPIPE, SIG_IGN);
    struct sigaction sa; memset(&sa, 0, sizeof sa); sa.sa_handler = sv_on_signal; sigemptyset(&sa.sa_mask); sigaction(SIGINT, &sa, NULL); sigaction(SIGTERM, &sa, NULL);
    signal(SIGCHLD, SIG_IGN);
    struct in_addr ia; if (!inet_pton(AF_INET, host, &ia)) { fprintf(stderr, "--host must be an IPv4 address (e.g. 127.0.0.1 or 0.0.0.0)\n"); return 2; }
    int ls = socket(AF_INET, SOCK_STREAM, 0); if (ls < 0) { perror("socket"); return 1; }
    int one = 1; setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    int bound = 0, p;
    for (p = port; p < port + 20 && p < 65536; p++) {
        struct sockaddr_in a; memset(&a, 0, sizeof a); a.sin_family = AF_INET; a.sin_addr = ia; a.sin_port = htons((uint16_t)p);
        if (bind(ls, (struct sockaddr *)&a, sizeof a) == 0) { bound = 1; break; }
        if (errno != EADDRINUSE) break;
    }
    if (!bound) { fprintf(stderr, "could not bind %s:%d (%s)\n", host, port, strerror(errno)); close(ls); return 1; }
    if (listen(ls, 16) < 0) { perror("listen"); close(ls); return 1; }
    SvCfg cfg = { ntohl(ia.s_addr) >> 24 == 127 };
    char url[128]; snprintf(url, sizeof url, "http://%s:%d/", cfg.loopback_only ? "localhost" : host, p);
    fprintf(stderr, "\nSir Reggie is open for business at %s\n", url);
    if (!cfg.loopback_only) fprintf(stderr, "WARNING: listening on %s - anyone on thy network can chat with Reggie (no login).\n", host);
    fprintf(stderr, "Press Ctrl+C to stop.\n");
    if (open_browser) sv_open_browser(url);
    while (!g_stop) {
        struct sockaddr_in ca; socklen_t cl = sizeof ca; int fd = accept(ls, (struct sockaddr *)&ca, &cl);
        if (fd < 0) { if (errno == EINTR) continue; if (errno == EMFILE || errno == ENFILE) { usleep(100000); continue; } break; }
        if (g_nconn >= 64) { close(fd); continue; }   /* cap concurrent connections */
        SvConn *c = (SvConn *)xmalloc(sizeof *c); c->B = B; c->fd = fd; c->cfg = cfg;
        pthread_attr_t at; pthread_attr_init(&at); pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED); pthread_attr_setstacksize(&at, 256 * 1024);
        __sync_fetch_and_add(&g_nconn, 1); pthread_t th;
        if (pthread_create(&th, &at, sv_thread, c)) { __sync_fetch_and_sub(&g_nconn, 1); close(fd); free(c); }
        pthread_attr_destroy(&at);
    }
    close(ls); fprintf(stderr, "\nFare thee well, fam!\n"); return 0;
}
#endif
#endif
