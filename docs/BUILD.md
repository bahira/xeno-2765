# Building and checking the package (verified 2026-12-12, Windows)

The PyPI package is `xenocodec` (`bindings/python/xenocodec`), built by
scikit-build-core from `CMakeLists.txt`. It is not the source-tree `xeno_py`
package: `xenocodec` exposes `pack_bf16_storage` / `unpack_bf16_storage` /
`XenoV3Linear`, `xeno_py` exposes `compress_bf16` / `XenoInfLinear`.

## sdist

```
python -m build --sdist
python -m twine check dist/xenocodec-0.9.1.tar.gz   # PASSED
```

## wheel

CMake defaults to the Visual Studio generator, which fails with
"No CMAKE_C_COMPILER could be found" when MSVC is not installed. With MinGW64:

```
set PATH=C:\ProgramData\mingw64\mingw64\bin;%PATH%
set CMAKE_GENERATOR=MinGW Makefiles
set CMAKE_C_COMPILER=gcc
python -m build --wheel
python -m twine check dist/xenocodec-0.9.1-cp310-cp310-win_amd64.whl   # PASSED
```

Nothing was published. The wheel contains `xenocodec` (`__init__.py`,
`cli.py`, `torch_v3.py`) plus the three DLLs.
