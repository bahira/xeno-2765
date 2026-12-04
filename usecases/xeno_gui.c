// xeno_gui.c - tiny Win32 GUI: draws a XENO panel, saves it to BMP, shows a window.
// Build: gcc -O2 -o xeno_gui.exe xeno_gui.c -lgdi32 -luser32 -mwindows
// Runs ~1.5 s then exits. The BMP is produced even without a visible desktop.
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>

#define W 480
#define H 320
static const char *BMP_PATH = "xeno_gui.bmp";

static void draw(HDC dc, int w, int h)
{
    HBRUSH bg = CreateSolidBrush(RGB(10, 14, 30));
    RECT r = {0, 0, w, h};
    FillRect(dc, &r, bg);
    DeleteObject(bg);

    HBRUSH g = CreateSolidBrush(RGB(30, 200, 140));
    HGDIOBJ ob = SelectObject(dc, g);
    Ellipse(dc, w - 170, 40, w - 30, 180);
    SelectObject(dc, ob);
    DeleteObject(g);

    SetBkMode(dc, TRANSPARENT);
    SetTextColor(dc, RGB(0, 220, 255));
    HFONT f = CreateFontA(80, 0, 0, 0, FW_BOLD, 0, 0, 0, ANSI_CHARSET, 0, 0, 0, 0, "Consolas");
    HGDIOBJ of = SelectObject(dc, f);
    TextOutA(dc, 40, 90, "XENO", 4);
    SelectObject(dc, of);
    DeleteObject(f);

    SetTextColor(dc, RGB(190, 190, 210));
    HFONT f2 = CreateFontA(22, 0, 0, 0, FW_NORMAL, 0, 0, 0, ANSI_CHARSET, 0, 0, 0, 0, "Consolas");
    of = SelectObject(dc, f2);
    TextOutA(dc, 42, 185, "Win32 GDI demo", 15);
    TextOutA(dc, 42, 215, "XENO-2765", 9);
    SelectObject(dc, of);
    DeleteObject(f2);
}

static void save_bmp(void)
{
    HDC screen = GetDC(NULL);
    HDC mem = CreateCompatibleDC(screen);
    HBITMAP bmp = CreateCompatibleBitmap(screen, W, H);
    HGDIOBJ old = SelectObject(mem, bmp);
    draw(mem, W, H);

    BITMAPINFO bi = {0};
    bi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bi.bmiHeader.biWidth = W;
    bi.bmiHeader.biHeight = H;
    bi.bmiHeader.biPlanes = 1;
    bi.bmiHeader.biBitCount = 24;
    bi.bmiHeader.biCompression = BI_RGB;
    int stride = (W * 3 + 3) & ~3;
    int imgsz = stride * H;
    unsigned char *px = malloc(imgsz);
    GetDIBits(mem, bmp, 0, H, px, &bi, DIB_RGB_COLORS);

    BITMAPFILEHEADER fh = {0};
    fh.bfType = 0x4D42;
    fh.bfOffBits = sizeof(fh) + sizeof(BITMAPINFOHEADER);
    fh.bfSize = fh.bfOffBits + imgsz;
    FILE *fp = fopen(BMP_PATH, "wb");
    if (fp) {
        fwrite(&fh, sizeof(fh), 1, fp);
        fwrite(&bi.bmiHeader, sizeof(BITMAPINFOHEADER), 1, fp);
        fwrite(px, imgsz, 1, fp);
        fclose(fp);
    }
    free(px);
    SelectObject(mem, old);
    DeleteObject(bmp);
    DeleteDC(mem);
    ReleaseDC(NULL, screen);
}

static LRESULT CALLBACK wndproc(HWND h, UINT m, WPARAM w, LPARAM l)
{
    switch (m) {
    case WM_PAINT: {
        PAINTSTRUCT ps;
        HDC dc = BeginPaint(h, &ps);
        draw(dc, W, H);
        EndPaint(h, &ps);
        return 0;
    }
    case WM_CREATE:
        SetTimer(h, 1, 4000, NULL);
        return 0;
    case WM_TIMER:
        KillTimer(h, 1);
        PostQuitMessage(0);
        return 0;
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProc(h, m, w, l);
}

int WINAPI WinMain(HINSTANCE inst, HINSTANCE prev, LPSTR cmd, int show)
{
    save_bmp();  // verifiable artifact, independent of the desktop

    WNDCLASSA wc = {0};
    wc.lpfnWndProc = wndproc;
    wc.hInstance = inst;
    wc.lpszClassName = "XenoGui";
    wc.hCursor = LoadCursor(NULL, IDC_ARROW);
    RegisterClassA(&wc);

    HWND h = CreateWindowA("XenoGui", "XENO", WS_OVERLAPPEDWINDOW,
                           200, 120, W + 16, H + 39, NULL, NULL, inst, NULL);
    if (!h)
        return 1;   // no desktop: the BMP above is still written
    ShowWindow(h, show);
    UpdateWindow(h);

    MSG msg;
    while (GetMessage(&msg, NULL, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessage(&msg);
    }
    return 0;
}
