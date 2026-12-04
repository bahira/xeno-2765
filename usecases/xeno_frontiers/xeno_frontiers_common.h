#ifndef XENO_FRONTIERS_COMMON_H
#define XENO_FRONTIERS_COMMON_H

// Small platform shim for the frontier experiments: monotonic clock and peak
// RSS. Linux uses clock_gettime + /proc/self/status; Windows uses
// QueryPerformanceCounter + GetProcessMemoryInfo (link -lpsapi).
#include <time.h>

#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
static double now_s(void) {
    LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f.QuadPart;
}
static long peak_rss_kb(void) {
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc)))
        return (long)(pmc.PeakWorkingSetSize / 1024);
    return -1;
}
#else
#include <stdio.h>
#include <string.h>
static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static long peak_rss_kb(void) {
    FILE* f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256]; long val = -1;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmHWM:", 6) == 0) { sscanf(line + 6, "%ld", &val); break; }
    }
    fclose(f);
    return val;
}
#endif

#endif
