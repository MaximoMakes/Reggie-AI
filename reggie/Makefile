# Sir Reggie of the 6ix - native build (Linux x86-64 / arm64 incl. 16K-page Asahi; Windows via MinGW-w64)
CC      ?= gcc
CFLAGS  ?= -O2 -std=gnu11 -Wall -Wno-misleading-indentation -Wno-comment
LDLIBS   = -lm -pthread
HDRS     = common.h text.h pack.h lex.h nn.h voice.h tools.h cas.h calc.h mathtool.h mathextra.h serve.h ui_html.h

# Install locations (override: make install PREFIX=$HOME/.local)
PREFIX  ?= /usr/local
DESTDIR ?=

# Model size (defaults are now ~100M: NB_BITS=20, EMB_DIM=96, H1=320, H2=256)
# Smaller / larger variants (they change the model, so it retrains automatically):
#   make EXTRA="-DNB_BITS=17 -DEMB_DIM=32 -DH1=192 -DH2=160"   -> original ~4.3M
#   make EXTRA="-DNB_BITS=19 -DEMB_DIM=64 -DH1=256 -DH2=192"   -> ~33.8M (previous XL)
#   make EXTRA="-DNB_BITS=20 -DEMB_DIM=80 -DH1=320 -DH2=256"   -> ~84M
#   make EXTRA="-DNB_BITS=21 -DEMB_DIM=96"                     -> ~200M+ (needs lots of RAM)
EXTRA   ?=

all: reggie

# the GUI page is compiled into the binary; edit ui/index.html and run make
ui_html.h: ui/index.html tools/embed.c
	$(CC) -O1 -o tools/embed tools/embed.c
	./tools/embed ui/index.html ui_html.h UI_HTML
	rm -f tools/embed

reggie: reggie.c $(HDRS)
	$(CC) $(CFLAGS) $(EXTRA) -o $@ reggie.c $(LDLIBS)

# native tuning for this machine (x86-64 AVX2, arm64 NEON, etc.)
fast: reggie.c $(HDRS)
	$(CC) $(CFLAGS) -O3 -march=native $(EXTRA) -o reggie reggie.c $(LDLIBS)

test: reggie
	./reggie --test tests/queries.txt --no-color --quiet

# pack self-check: every topic must answer to its own title; flags phrases claimed by two topics
lint: reggie
	./reggie --lint --no-color

# 16K / 64K page-size arithmetic check on a 4K machine
pagetest: reggie
	REGGIE_PAGE_SIZE_TEST=16384 ./reggie --info --quiet --no-color | grep -i "page size"
	REGGIE_PAGE_SIZE_TEST=65536 ./reggie --info --quiet --no-color | grep -i "page size"

asan: reggie.c $(HDRS)
	$(CC) -O1 -g -std=gnu11 -w -fsanitize=address,undefined -fno-omit-frame-pointer -o reggie_asan reggie.c $(LDLIBS)

# cross-build a Windows exe from Linux with MinGW-w64 (CLI only; the GUI server is Linux/POSIX)
windows: reggie.c $(HDRS)
	x86_64-w64-mingw32-gcc $(CFLAGS) $(EXTRA) -o reggie.exe reggie.c -lm -static

# system/user install: binary, knowledge pack, desktop launcher, icon
install: reggie
	install -d $(DESTDIR)$(PREFIX)/bin $(DESTDIR)$(PREFIX)/share/reggie/pack \
	           $(DESTDIR)$(PREFIX)/share/applications $(DESTDIR)$(PREFIX)/share/icons/hicolor/scalable/apps
	install -m 755 reggie $(DESTDIR)$(PREFIX)/bin/reggie
	install -m 644 pack/*.txt $(DESTDIR)$(PREFIX)/share/reggie/pack/
	install -m 644 packaging/reggie.desktop $(DESTDIR)$(PREFIX)/share/applications/reggie.desktop
	install -m 644 packaging/reggie.svg $(DESTDIR)$(PREFIX)/share/icons/hicolor/scalable/apps/reggie.svg
	-update-desktop-database $(DESTDIR)$(PREFIX)/share/applications 2>/dev/null
	-gtk-update-icon-cache -q -t $(DESTDIR)$(PREFIX)/share/icons/hicolor 2>/dev/null
	@echo "installed. Launch 'Sir Reggie' from thy app menu, or run: reggie --gui"

uninstall:
	rm -f $(DESTDIR)$(PREFIX)/bin/reggie $(DESTDIR)$(PREFIX)/share/applications/reggie.desktop \
	      $(DESTDIR)$(PREFIX)/share/icons/hicolor/scalable/apps/reggie.svg
	rm -rf $(DESTDIR)$(PREFIX)/share/reggie

clean:
	rm -f reggie reggie.exe reggie_asan reggie.nn tools/embed

.PHONY: all fast test lint pagetest asan windows install uninstall clean
