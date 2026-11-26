@echo off
rem Sir Reggie of the 6ix - Windows build (MinGW-w64: gcc must be on PATH, e.g. from MSYS2 or winlibs)
gcc -O2 -std=gnu11 -Wall -Wno-misleading-indentation -Wno-comment -o reggie.exe reggie.c -lm -static
if errorlevel 1 (echo build failed & exit /b 1)
echo built reggie.exe - run:  reggie.exe   (keep the pack\ folder next to it)
