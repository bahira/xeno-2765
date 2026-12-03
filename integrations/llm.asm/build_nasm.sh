#!/usr/bin/env bash
# build_nasm.sh [prefix] — compile NASM 2.16.03 depuis les sources SANS autoconf/automake
# (environnements sans paquet nasm ni autotools). Sinon : apt-get install nasm.
# Makefile.in est instancié par substitution et un config/config.h Linux/glibc est fourni.
# Piège évité : sans _GNU_SOURCE, canonicalize_file_name() est implicite (retour int tronqué)
# et `nasm -f elf64` segfaulte dans elf_init -> -Werror=implicit-function-declaration.
set -euo pipefail
prefix="${1:-$PWD/.nasm}"
src="$(mktemp -d)"; trap 'rm -rf "$src"' EXIT
git clone -q --depth 1 --branch nasm-2.16.03 https://github.com/netwide-assembler/nasm.git "$src"
cd "$src"
sed -e 's|@srcdir@|.|g; s|@top_srcdir@|.|g; s|@builddir@|.|g' \
    -e "s|@prefix@|$prefix|g; s|@exec_prefix@|\${prefix}|g; s|@bindir@|\${exec_prefix}/bin|g" \
    -e 's|@datarootdir@|${prefix}/share|g; s|@mandir@|${datarootdir}/man|g' \
    -e 's|@CC@|gcc|; s|@CFLAGS@|-O2 -std=gnu11 -D_GNU_SOURCE -DHAVE_CONFIG_H -Werror=implicit-function-declaration -Werror=int-conversion -w|' \
    -e 's|@CPPFLAGS@||; s|@LDFLAGS@||; s|@LIBS@||; s|@DEFS@||; s|@OBJEXT@|o|; s|@EXEEXT@||; s|@LIBEXT@|.a|' \
    -e 's|@AR@|ar|; s|@RANLIB@|ranlib|; s|@STRIP@|strip|; s|@SET_MAKE@||; s|@LN_S@|ln -s|; s|@MKDIR_P@|mkdir -p|' \
    -e 's|@INSTALL@|install|; s|@INSTALL_PROGRAM@|install|; s|@INSTALL_DATA@|install -m 644|; s|@XZ@|xz|' \
    -e 's|@XMLTO@|false|; s|@WINDRES@|false|; s|@NSIS@||; s|@NROFF@|false|; s|@MANPAGES@||; s|@MANIFEST@||' \
    -e 's|@MAKENSIS@|false|; s|@ASCIIDOC@|false|' -e 's|^include Makefile.dep$||' Makefile.in > Makefile
cat > config/config.h <<'H'
/* Linux x86_64 / glibc / gcc — écrit à la main (pas d'autoconf) */
#define STDC_HEADERS 1
#define HAVE_INTTYPES_H 1
#define HAVE_STDBOOL_H 1
#define HAVE_STDNORETURN_H 1
#define HAVE_UNISTD_H 1
#define HAVE_FCNTL_H 1
#define HAVE_STRINGS_H 1
#define HAVE_ENDIAN_H 1
#define HAVE_SYS_MMAN_H 1
#define HAVE_SYS_PARAM_H 1
#define HAVE_SYS_RESOURCE_H 1
#define HAVE_SYS_STAT_H 1
#define HAVE_SYS_TYPES_H 1
#define HAVE_ACCESS 1
#define HAVE_CANONICALIZE_FILE_NAME 1
#define HAVE_FACCESSAT 1
#define HAVE_FILENO 1
#define HAVE_FSEEKO 1
#define HAVE_FSTAT 1
#define HAVE_FTRUNCATE 1
#define HAVE_GETPAGESIZE 1
#define HAVE_GETRLIMIT 1
#define HAVE_HTOLE16 1
#define HAVE_HTOLE32 1
#define HAVE_HTOLE64 1
#define HAVE_ISASCII 1
#define HAVE_ISCNTRL 1
#define HAVE_MEMPCPY 1
#define HAVE_MMAP 1
#define HAVE_PATHCONF 1
#define HAVE_REALPATH 1
#define HAVE_SNPRINTF 1
#define HAVE_VSNPRINTF 1
#define HAVE_STAT 1
#define HAVE_STRUCT_STAT 1
#define HAVE_S_ISREG 1
#define HAVE_STRCASECMP 1
#define HAVE_STRNCASECMP 1
#define HAVE_STRCHRNUL 1
#define HAVE_STRNLEN 1
#define HAVE_STRSEP 1
#define HAVE_SYSCONF 1
#define HAVE_DECL_STRCASECMP 1
#define HAVE_DECL_STRNCASECMP 1
#define HAVE_DECL_STRCHRNUL 1
#define HAVE_DECL_STRNLEN 1
#define HAVE_DECL_STRSEP 1
#define HAVE_DECL_STRICMP 0
#define HAVE_DECL_STRNICMP 0
#define HAVE_DECL_STRLCPY 0
#define HAVE_TYPEOF 1
#define HAVE_VARIADIC_MACROS 1
#define HAVE_STDC_INLINE 1
#define HAVE__BOOL 1
#define HAVE___BUILTIN_BSWAP16 1
#define HAVE___BUILTIN_BSWAP32 1
#define HAVE___BUILTIN_BSWAP64 1
#define HAVE___BUILTIN_CHOOSE_EXPR 1
#define HAVE___BUILTIN_CLZ 1
#define HAVE__BUILTIN_CLZLL 1
#define HAVE___BUILTIN_CONSTANT_P 1
#define HAVE___BUILTIN_EXPECT 1
#define HAVE_FUNC_ATTRIBUTE_ERROR 1
#define WORDS_LITTLEENDIAN 1
#include "config/unconfig.h"
H
make perlreq >/dev/null
make -j"$(nproc)" nasm >/dev/null
mkdir -p "$prefix/bin" && cp nasm "$prefix/bin/"
"$prefix/bin/nasm" -v
