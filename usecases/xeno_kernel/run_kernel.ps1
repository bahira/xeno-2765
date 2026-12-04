# run_kernel.ps1 - boot kernel_xeno.efi in QEMU, with SDL3 on PATH (QEMU needs it).
param(
    [string]$Accel = "",
    [string]$Cpu = "max",
    [int]$Seconds = 150
)
$qemu = "C:\Program Files\qemu\qemu-system-x86_64.exe"
$code = "C:\Program Files\qemu\share\edk2-x86_64-code.fd"
$vars = Join-Path $env:TEMP "opencode\edk2-vars.fd"
$esp = Join-Path $env:TEMP "opencode\esp"
# SDL3 ships in tools/ so QEMU starts without re-downloading it.
$sdl = Join-Path $PSScriptRoot "tools"

if (Test-Path (Join-Path $sdl "SDL3.dll")) { $env:PATH = "$sdl;$env:PATH" }
else { Write-Warning "SDL3.dll not found in $sdl; QEMU may fail to start." }
if (-not (Test-Path $vars) -or (Get-Item $vars).Length -ne 4194304) {
    New-Item -ItemType Directory -Force -Path (Split-Path $vars) | Out-Null
    [IO.File]::WriteAllBytes($vars, (New-Object byte[] 4194304))
}
New-Item -ItemType Directory -Force -Path (Join-Path $esp "EFI\BOOT") | Out-Null
Copy-Item (Join-Path $PSScriptRoot "kernel_xeno.efi") (Join-Path $esp "EFI\BOOT\BOOTX64.EFI") -Force

$args = @("-machine", "q35", "-m", "256", "-cpu", $Cpu)
if ($Accel) { $args += @("-accel", $Accel) }
$args += @(
    "-drive", "if=pflash,format=raw,readonly=on,file=$code",
    "-drive", "if=pflash,format=raw,file=$vars",
    "-drive", "format=raw,file=fat:rw:$esp",
    "-nographic", "-monitor", "none",
    "-device", "isa-debug-exit,iobase=0x501,iosize=0x04",
    "-no-reboot", "-net", "none"
)
& $qemu @args
