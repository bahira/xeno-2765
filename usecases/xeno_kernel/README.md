# xeno_kernel - a real mini kernel that runs XENO

A bare-metal x86-64 kernel: it takes over from UEFI (`ExitBootServices`), owns
its GDT/IDT, page tables (loaded CR3), the PIC/PIT and keyboard, and then decodes
a real XENO container with the actual codec (`core/xeno_core.h`), with no OS and
no libc.

## What is verified (QEMU + OVMF)

```
XENO kernel: UEFI entry
XENO kernel: boot services exited
XENO kernel: paging OK (new CR3, identity map at 0x8000000000)
XENO kernel: interrupts on, hlt loop
XENO: container 0000000000000078 bytes, decoding...
XENO: decoded 00000000000006f4 bytes, expected 00000000000006f4
XENO: MATCH bit-exact with the original
XENO: done
..............................        (30 timer interrupts)
qemu exit=3                          (isa-debug-exit)
```

The XN27 container is 120 bytes for 1780 original bytes, mode 4 (BWT + LZP +
tANS). The kernel decodes it and compares against the embedded original.

## Components

- `kernel.asm` - the kernel: UEFI entry, memory map + ExitBootServices, GDT/IDT,
  PIC/PIT, keyboard, VGA text, own page tables, FPU/AVX enable, then `xeno_run()`.
- `xeno_k.c` - freestanding runtime (memcpy/memset/memmove, bump allocator) and
  the call to `xeno_decompress_auto()` from `core/xeno_core.h`.
- `blob.asm` - embeds `payload.xn27` (compressed) and `payload.txt` (original).
- `build_xeno_kernel.ps1` - full build (nasm + gcc + MinGW ld).
- `min.asm` / `efi_header.inc` - the earlier minimal UEFI stub (flat bin).

## Build

```powershell
./build_xeno_kernel.ps1
```

The kernel is a linked PE EFI application (`nasm -f win64` + freestanding
`gcc -c` + `ld --subsystem 10`). The flat-bin variant (`nasm -f bin kernel.asm`)
still builds the kernel without the XENO module.

## Boot

Needs QEMU + OVMF, `-cpu max` for AVX2/BMI2:

```bash
qemu-system-x86_64 -machine q35 -m 256 -cpu max \
  -drive if=pflash,format=raw,readonly=on,file=edk2-x86_64-code.fd \
  -drive if=pflash,format=raw,file=vars.fd \
  -drive format=raw,file=fat:rw:esp -nographic -monitor none \
  -device isa-debug-exit,iobase=0x501,iosize=0x04 -no-reboot -net none
```

with `esp/EFI/BOOT/BOOTX64.EFI` = `kernel_xeno.efi`. On this machine QEMU also
needs the official `SDL3.dll` on PATH (the package ships `SDL2.dll`); it is
committed in `tools/` (SDL 3.4.22, license in `tools/SDL3-LICENSE.txt`) and
`run_kernel.ps1` puts it on PATH automatically.

## Benchmarks (this machine, QEMU)

Same XENO decode (`payload.xn27`, 120 -> 1780 bytes):

| where | per decode | note |
|---|---|---|
| native Windows (`bench_host.exe`) | 27.5 us (62 MiB/s) | direct CPU |
| QEMU guest, TCG (`-cpu max`) | 140-190 us | ~5-7x slower: pure emulation |
| QEMU guest, WHPX | n/a | QEMU crashes (`0xC0000005`) even with no firmware/disk; WHPX unusable here |

Chunked lazy vs eager in the kernel (64 x 16 KiB chunks, 1 MiB source,
container 89 KB, `bad=0` everywhere):

- eager: 1 048 576 bytes decoded, 7 ticks (70 ms)
- lazy: 16/64 chunks x 6 passes, 11 ticks -> ~1.8 tick per 256 KiB pass

Time tracks the bytes actually decoded. A lazy VFS only pays for the blocks it
touches; on real storage the same fraction of I/O is skipped. The kernel has no
disk driver here, so only the decode work is measured (embedded container).

## Limits

- One XN27 container, one decode at boot; the allocator is a bump allocator.
- Math stubs (`log2`, `exp`, `sqrt`) are placeholders for the XN27 router paths
  that are linked but never executed for a mode-4 container.
- Verified under QEMU/OVMF, not on physical hardware.
