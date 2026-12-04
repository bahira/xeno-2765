# build_xeno_kernel.ps1 - build the XENO-in-kernel PE EFI image.
# Requires: nasm, MinGW gcc + ld, bin/xeno.exe (the XENO CLI).
$ErrorActionPreference = "Continue"
$nasm = "C:\Program Files\NASM\nasm.exe"
$ld = "C:\ProgramData\mingw64\mingw64\bin\ld.exe"
Set-Location $PSScriptRoot

# 1. real XN27 container from payload.txt
if (-not (Test-Path payload.xn27)) { & ..\..\bin\xeno.exe c payload.txt payload.xn27 }

# 2. blob: compressed container + original for verification
& $nasm -f win64 blob.asm -o blob.obj

# 3. PE kernel source derived from kernel.asm (strip the flat-bin header/tail)
$src = Get-Content kernel.asm -Raw
$src = $src -replace '%include "efi_header.inc"\r?\n', ''
$src = $src -replace '(?s)align 4096, db 0\r?\nreloc_page:.*?dq PREFERRED_BASE\+entry\r?\n', ''
$src = $src -replace '(?s)\r?\nalign 512, db 0\r?\ndata_end:\r?\nalign 4096, db 0\r?\nvirtual_end:\s*$', ''
Set-Content kernel_pe.asm ("bits 64`ndefault rel`nglobal entry`nsection .text`n" + $src)
& $nasm -f win64 -DXENO_C kernel_pe.asm -o kernel_pe.obj

# 4. the codec module (real xeno_core.h, freestanding runtime)
& gcc -O2 -mavx2 -mbmi2 -mfma -ffreestanding -fno-stack-protector -mno-red-zone `
      -fno-asynchronous-unwind-tables -I ..\..\core -c xeno_k.c -o xeno_k.obj

# 5. link a PE EFI application
$lg = (& gcc -print-libgcc-file-name).Trim()
& $ld -N -e entry --subsystem 10 -o kernel_xeno.efi kernel_pe.obj xeno_k.obj blob.obj $lg
Write-Host "built kernel_xeno.efi"
