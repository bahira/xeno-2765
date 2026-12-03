// xenofs_win.c - XENO-OS: transparent VFS layer for Windows (IAT hook of CreateFileW/A).
// If <path> does not exist but <path>.xn27 (or <path>.xeno) does, decompress it to a
// temp file opened with FILE_FLAG_DELETE_ON_CLOSE and hand back that handle.
// shortcut: only CreateFileW/A are hooked; tools that probe GetFileAttributesW first
// (certutil) don't see the virtual file - upgrade by hooking the attributes APIs too.
// Build: gcc -O2 -mavx2 -mbmi2 -mfma -shared -o xenofs.dll xenofs_win.c -lpsapi
// Test:  xenofs.exe <program> [args]   (see osfs/win/test_xenofs.ps1)
#include <windows.h>
#include <psapi.h>
#include <stdio.h>
#include <string.h>
#include "xeno_core.h"

typedef HANDLE (WINAPI *pCreateFileW)(LPCWSTR, DWORD, DWORD, LPSECURITY_ATTRIBUTES, DWORD, DWORD, HANDLE);
typedef HANDLE (WINAPI *pCreateFileA)(LPCSTR, DWORD, DWORD, LPSECURITY_ATTRIBUTES, DWORD, DWORD, HANDLE);

static pCreateFileW real_cfw;
static pCreateFileA real_cfa;
static HANDLE WINAPI hook_CreateFileW(LPCWSTR, DWORD, DWORD, LPSECURITY_ATTRIBUTES, DWORD, DWORD, HANDLE);
static HANDLE WINAPI hook_CreateFileA(LPCSTR, DWORD, DWORD, LPSECURITY_ATTRIBUTES, DWORD, DWORD, HANDLE);

static HANDLE logh;
static void logtxt(const char *s)
{
    if (!getenv("XENOFS_LOG")) return;
    if (logh == NULL) logh = real_cfa("xenofs.log", GENERIC_WRITE, FILE_SHARE_READ, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (logh == NULL || logh == INVALID_HANDLE_VALUE) return;
    DWORD wr; SetFilePointer(logh, 0, NULL, FILE_END);
    WriteFile(logh, s, (DWORD)strlen(s), &wr, NULL);
}
static void logw(const char *what, LPCWSTR name, DWORD acc, DWORD disp, DWORD err, int served)
{
    if (!getenv("XENOFS_LOG")) return;
    char nb[MAX_PATH * 2] = "?";
    if (name) WideCharToMultiByte(CP_ACP, 0, name, -1, nb, sizeof(nb), NULL, NULL);
    char line[1200]; int n = snprintf(line, sizeof(line), "%s acc=%08lx disp=%lu err=%lu served=%d %s\r\n", what, acc, disp, err, served, nb);
    if (!getenv("XENOFS_LOG")) return;
    if (logh == NULL) logh = real_cfa("xenofs.log", GENERIC_WRITE, FILE_SHARE_READ, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (logh == NULL || logh == INVALID_HANDLE_VALUE) return;
    DWORD wr; SetFilePointer(logh, 0, NULL, FILE_END);
    WriteFile(logh, line, (DWORD)n, &wr, NULL);
}

// Decompress <path>.xn27 / <path>.xeno. Returns a read handle or INVALID_HANDLE_VALUE.
static HANDLE try_xeno_w(LPCWSTR path)
{
    static const wchar_t *suf[] = { L".xn27", L".xeno" };
    for (int s = 0; s < 2; s++) {
        wchar_t xp[MAX_PATH * 2];
        int n = _snwprintf(xp, MAX_PATH * 2 - 1, L"%s%s", path, suf[s]);
        if (n <= 0 || n >= MAX_PATH * 2 - 1) continue;
        HANDLE h = real_cfw(xp, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        if (h == INVALID_HANDLE_VALUE) continue;
        LARGE_INTEGER sz; if (!GetFileSizeEx(h, &sz) || sz.QuadPart < 9 || sz.QuadPart > (63LL << 30)) { CloseHandle(h); continue; }
        uint8_t *in = malloc((size_t)sz.QuadPart); DWORD rd = 0;
        if (!in || !ReadFile(h, in, (DWORD)sz.QuadPart, &rd, NULL) || rd != (DWORD)sz.QuadPart) { free(in); CloseHandle(h); continue; }
        CloseHandle(h);
        if (memcmp(in, "XN27", 4) != 0) { free(in); continue; }
        uint64_t on = 0; uint8_t mb = in[4] & 0x7F;
        if (in[4] & 0x80) memcpy(&on, in + 5, 8); else { uint32_t o32; memcpy(&o32, in + 5, 4); on = o32; }
        if ((mb == 0 && on > rd) || on > (63ULL << 30)) { free(in); continue; }
        uint8_t *out = malloc((size_t)on + 64);
        size_t got = out ? xeno_decompress_auto(in, rd, out) : 0;
        free(in);
        if (!out || got != on) { free(out); continue; }

        wchar_t tmpdir[MAX_PATH], tmppath[MAX_PATH];
        if (!GetTempPathW(MAX_PATH, tmpdir) || !GetTempFileNameW(tmpdir, L"xfs", 0, tmppath)) { free(out); continue; }
        HANDLE th = real_cfw(tmppath, GENERIC_WRITE | GENERIC_READ, 0, NULL, CREATE_ALWAYS,
                             FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, NULL);
        if (th == INVALID_HANDLE_VALUE) { free(out); DeleteFileW(tmppath); continue; }
        DWORD wr = 0; BOOL ok = WriteFile(th, out, (DWORD)on, &wr, NULL);
        free(out);
        if (!ok || wr != on) { CloseHandle(th); continue; }
        SetFilePointer(th, 0, NULL, FILE_BEGIN);
        return th; // DELETE_ON_CLOSE: disappears when the client closes it
    }
    return INVALID_HANDLE_VALUE;
}

static HANDLE WINAPI hook_CreateFileW(LPCWSTR name, DWORD acc, DWORD share, LPSECURITY_ATTRIBUTES sa,
                                      DWORD disp, DWORD flags, HANDLE tmpl)
{
    logw("E", name, acc, disp, 0, 0);
    HANDLE h = real_cfw(name, acc, share, sa, disp, flags, tmpl);
    logw("R", name, acc, disp, GetLastError(), 0);
    if (h == INVALID_HANDLE_VALUE && name && (acc & GENERIC_READ) && disp == OPEN_EXISTING) {
        HANDLE t = try_xeno_w(name);
        if (t != INVALID_HANDLE_VALUE) { logw("W", name, acc, disp, GetLastError(), 1); return t; }
    }
    logw("W", name, acc, disp, GetLastError(), 0);
    return h;
}

static HANDLE WINAPI hook_CreateFileA(LPCSTR name, DWORD acc, DWORD share, LPSECURITY_ATTRIBUTES sa,
                                      DWORD disp, DWORD flags, HANDLE tmpl)
{
    HANDLE h = real_cfa(name, acc, share, sa, disp, flags, tmpl);
    if (h == INVALID_HANDLE_VALUE && name && (acc & GENERIC_READ) && disp == OPEN_EXISTING) {
        wchar_t w[MAX_PATH * 2];
        if (MultiByteToWideChar(CP_ACP, 0, name, -1, w, MAX_PATH * 2) > 0) {
            HANDLE t = try_xeno_w(w);
            if (t != INVALID_HANDLE_VALUE) return t;
        }
    }
    return h;
}

static void patch_iat(HMODULE m)
{
    char mn[MAX_PATH]; if (!GetModuleFileNameA(m, mn, MAX_PATH)) return;
    const char *bn = strrchr(mn, '\\'); bn = bn ? bn + 1 : mn;
    // never hook the DLLs that implement the file API itself
    if (!_stricmp(bn, "kernel32.dll") || !_stricmp(bn, "kernelbase.dll") || !_stricmp(bn, "ntdll.dll")) return;
    uint8_t *base = (uint8_t *)m;
    IMAGE_DOS_HEADER *dos = (IMAGE_DOS_HEADER *)base;
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) return;
    IMAGE_NT_HEADERS *nt = (IMAGE_NT_HEADERS *)(base + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE) return;
    IMAGE_DATA_DIRECTORY dd = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
    if (!dd.VirtualAddress) return;
    for (IMAGE_IMPORT_DESCRIPTOR *imp = (IMAGE_IMPORT_DESCRIPTOR *)(base + dd.VirtualAddress); imp->Name; imp++) {
        const char *dll = (const char *)(base + imp->Name);
        // match by import name: the IAT slot may point at kernelbase, not the kernel32 thunk
        IMAGE_THUNK_DATA *oft = imp->OriginalFirstThunk ? (IMAGE_THUNK_DATA *)(base + imp->OriginalFirstThunk) : NULL;
        for (IMAGE_THUNK_DATA *th = (IMAGE_THUNK_DATA *)(base + imp->FirstThunk); th->u1.Function; th++, oft = oft ? oft + 1 : NULL) {
            void **slot = (void **)&th->u1.Function;
            void *repl = NULL;
            const char *nm = NULL;
            if (oft) {
                uintptr_t off = (uintptr_t)oft->u1.AddressOfData;
                if (off >= 2 && off + 2 < nt->OptionalHeader.SizeOfImage) nm = (const char *)(base + off) + 2;
            }
            if (nm) {
                if (!strncmp(nm, "CreateFileW", 12)) repl = (void *)hook_CreateFileW;
                else if (!strncmp(nm, "CreateFileA", 12)) repl = (void *)hook_CreateFileA;
            } else {
                if (*slot == (void *)real_cfw) repl = (void *)hook_CreateFileW;
                else if (*slot == (void *)real_cfa) repl = (void *)hook_CreateFileA;
            }
            if (!repl) continue;
            if (getenv("XENOFS_LOG")) {
                char mn[64] = "?", ln[256] = "?";
                GetModuleFileNameA(m, mn, sizeof(mn));
                if (oft && oft->u1.AddressOfData) strncpy(ln, (char *)(base + oft->u1.AddressOfData) + 2, sizeof(ln) - 1);
                char line[400]; snprintf(line, sizeof(line), "PATCH %s :: %s :: %s\r\n", mn, dll, ln);
                logtxt(line);
            }
            DWORD old;
            if (VirtualProtect(slot, sizeof(void *), PAGE_READWRITE, &old)) {
                *slot = repl;
                VirtualProtect(slot, sizeof(void *), old, &old);
            }
        }
    }
}

typedef BOOL (WINAPI *pSPVCT)(HANDLE, PVOID, SIZE_T, ULONG, PCFG_CALL_TARGET_INFO);
static void allow_cfg(void *fn)
{
    // a hooked IAT slot is an indirect call: CFG-enabled apps (certutil, powershell, ...)
    // must be told our function is a valid target, or the call is killed.
    static pSPVCT spvct;
    if (!spvct) spvct = (pSPVCT)GetProcAddress(GetModuleHandleA("kernel32.dll"), "SetProcessValidCallTargets");
    if (!spvct) return;
    uintptr_t p = (uintptr_t)fn, base = p & ~(uintptr_t)0xFFF;
    CFG_CALL_TARGET_INFO info = { p - base, CFG_CALL_TARGET_VALID };
    spvct(GetCurrentProcess(), (PVOID)base, 0x1000, 1, &info);
}

static void install_hooks(void)
{
    if (getenv("XENOFS_OFF")) return; // debug: inject the DLL without hooking anything
    HMODULE k32 = GetModuleHandleA("kernel32.dll");
    real_cfw = (pCreateFileW)GetProcAddress(k32, "CreateFileW");
    real_cfa = (pCreateFileA)GetProcAddress(k32, "CreateFileA");
    if (!real_cfw || !real_cfa) return;
    allow_cfg((void *)hook_CreateFileW);
    allow_cfg((void *)hook_CreateFileA);
    HMODULE mods[512]; DWORD need = 0;
    if (!EnumProcessModules(GetCurrentProcess(), mods, sizeof(mods), &need)) return;
    DWORD n = need / sizeof(HMODULE); if (n > 512) n = 512;
    for (DWORD i = 0; i < n; i++) patch_iat(mods[i]);
}

BOOL WINAPI DllMain(HINSTANCE self, DWORD reason, LPVOID reserved)
{
    (void)self; (void)reserved;
    if (reason == DLL_PROCESS_ATTACH) { DisableThreadLibraryCalls(self); install_hooks(); }
    return TRUE;
}
