# build.ps1 - builds the shor-cpu engine and its checks (MinGW gcc on Windows)
$ErrorActionPreference = "Stop"
$gcc = "gcc"
$flags = @("-O2", "-Wall", "-Wextra", "-march=native")

& $gcc @flags selftest.c bn.c -o selftest.exe
& $gcc @flags verify.c shor.c bn.c -o verify.exe -lm
& $gcc @flags t_sample.c shor.c bn.c -o t_sample.exe -lm
& $gcc @flags engine3000.c shor.c bn.c -o engine3000.exe -lm

Write-Host "built: selftest.exe verify.exe t_sample.exe engine3000.exe"
Write-Host "run:  ./selftest.exe > cases.txt; python check_bn.py cases.txt"
Write-Host "      ./verify.exe"
Write-Host "      ./t_sample.exe"
Write-Host "      ./engine3000.exe        (3000 logical qubits, n=999)"
