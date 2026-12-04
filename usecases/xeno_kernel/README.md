# xeno_kernel - minimal XENO UEFI kernel

A tiny, position-independent UEFI application in NASM. On entry it grabs
`SystemTable->ConOut` (offset `0x48`), prints a banner with `OutputString`, and
returns `EFI_SUCCESS`. It reuses the PE32+ header approach of `llm.asm` (MIT,
credited in `efi_header.inc`).

## Build

```powershell
nasm -f bin min.asm -o min.efi
```

`-Werror` is omitted on purpose: the relocation table entry and the data pointer
are intentional absolute relocations, which nasm 3.x flags as warnings. The PE
header is still valid.

## Verify (no boot needed)

The `.efi` is a well-formed EFI application: PE32+, machine `0x8664`,
subsystem 10 (`EFI_APPLICATION`), entry RVA inside `.text`. A one-liner check:

```python
import struct
b = open("min.efi", "rb").read()
pe = struct.unpack_from("<I", b, 0x3c)[0]
mach, nsec, _, _, _, optsz, _ = struct.unpack_from("<HHIIIHH", b, pe + 4)
opt = pe + 24
magic = struct.unpack_from("<H", b, opt)[0]
sub = struct.unpack_from("<H", b, opt + 68)[0]
ep = struct.unpack_from("<I", b, opt + 16)[0]
assert b[:2] == b"MZ" and b[pe:pe+4] == b"PE\0\0"
assert mach == 0x8664 and magic == 0x20b and sub == 10
sec = opt + optsz
vsize, vaddr = struct.unpack_from("<II", b, sec + 8)
assert vaddr <= ep < vaddr + vsize
print("EFI header valid")
```

## Boot (needs QEMU + OVMF)

For a headless boot test (serial output + automatic QEMU exit on port `0x501`):

```powershell
nasm -f bin -DQEMU_TEST min.asm -o min_qemu.efi
```

then run QEMU with the ESP folder holding `EFI/BOOT/BOOTX64.EFI = min_qemu.efi`:

```bash
qemu-system-x86_64 -machine q35 -m 256 \
  -drive if=pflash,format=raw,readonly=on,file=edk2-x86_64-code.fd \
  -drive if=pflash,format=raw,file=vars.fd \
  -drive format=raw,file=fat:rw:esp \
  -nographic -monitor none \
  -device isa-debug-exit,iobase=0x501,iosize=0x04 -no-reboot -net none
```

Note: this machine's QEMU needs `SDL3.dll`, which the package does not ship (it
ships `SDL2.dll`). Drop the official `SDL3.dll` (libsdl-org release) in a folder
prepended to `PATH` and QEMU starts. Verified boot:
`XENO kernel ok` printed (ConOut + COM1) then `qemu exit=3` (isa-debug-exit).

## Files

- `efi_header.inc` - PE32+ / EFI header (adapted from llm.asm, MIT).
- `min.asm` - the kernel (banner + return).
- `min.efi` - assembled image (not committed; rebuild with nasm).
