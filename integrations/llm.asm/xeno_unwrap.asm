; xeno_unwrap.asm — conteneur XENO "XNF2" (v7 BF16) -> octets d'origine en mémoire.
; NASM pur, zéro libc, syscalls bruts : style llm.asm/00-engine (bits 64, SysV ABI).
;
;   rax, rdx = xeno_unwrap(rdi = base, rsi = taille, rdx = limite)
;
;   limite = 0          : tout le fichier est décodé (chargeur de poids)
;   limite = L > 0      : seuls les blocs couvrant [0, L) sont décodés et validés (ex. CLI inspect /
;                         vram-plan : entête GGUF + répertoire des tenseurs, poids laissés compressés)
;
;   * pas un XNF2      : rax = rdi, rdx = rsi             (transparent : GGUF / .asmbin inchangés)
;   * XNF2 valide      : rax = mapping anonyme contenant les octets décodés, rdx = taille d'origine ;
;                        le mapping du conteneur (rdi, rsi) est libéré (munmap)
;   * XNF2 invalide    : rax = -1 (corrompu) ou -errno (mmap) ; le conteneur n'est pas touché
;   xeno_unwrap_bytes (u64 global) = nombre d'octets valides à partir de rax
;                       (= rdx sauf en mode limite ; = rsi en passe-plat)
;
; Le décodeur bloc (xeno_v7_dec_blk_asm, osfs/asm/xeno_v7_dec_nasm.asm) ne vérifie AUCUNE borne :
; tout est validé ici avant chaque appel (entête, table d'offsets, entête de bloc, exceptions).
;
; Format XNF2 (osfs/xenofs_pack.c) :
;   [0]  "XNF2"   [4] ver=2 u8   [5] shift u8 (0|1)   [6] flags u16   [8] orig u64   [16] nblk u64
;   [24] offs u64[nblk] (absolus)   [24+8*nblk] octet de tête (si shift=1)   puis blocs v7
;   bloc b -> octets [shift + b*32768, min(orig, shift + (b+1)*32768))   ; (orig - shift) pair
;   bloc v7 : lut16[16] | n_exc u32 | exc_off u32 | total u32 | nibbles[8192] | sm[16384] | exc[n_exc]*3
;
; Préserve rbx, rbp, r12-r15. Écrase ymm0-ymm15 (vzeroupper en sortie). Mono-thread, non réentrant
; (tampon de queue statique) : appelé une fois au chargement du modèle.

bits 64
default rel

%define XNF2_MAGIC   0x32464E58          ; "XNF2"
%define V7_BLK_BYTES 32768               ; 16384 mots BF16
%define V7_HDR       28
%define V7_EXC_OFF   24604               ; 28 + 8192 + 16384
%define V7_MAX_EXC   16384
%define XU_SYS_MMAP   9
%define XU_SYS_MUNMAP 11

extern xeno_v7_dec_blk_asm
global xeno_unwrap:function
global xeno_unwrap_bytes:data 8

section .bss
alignb 32
xu_tail: resb V7_BLK_BYTES               ; dernier bloc partiel : décodé ici puis copié
alignb 8
xeno_unwrap_bytes: resq 1

section .text

; pile locale (après 6 push + sub 56 : rsp aligné 16)
%define L_SHIFT  rsp+0
%define L_DATA   rsp+8                   ; début des blocs = 24 + 8*nblk + 1
%define L_MAPLEN rsp+16
%define L_AT     rsp+24
%define L_LIM    rsp+32                  ; limite demandée (0 = tout)
%define L_NDEC   rsp+40                  ; nombre de blocs à décoder
%define L_DEND   rsp+48                  ; octets valides en sortie

xeno_unwrap:
    mov     rax, rdi
    mov     [xeno_unwrap_bytes], rsi
    cmp     rsi, 4
    jb      .pass
    cmp     dword [rdi], XNF2_MAGIC
    je      .xnf2
.pass:                                   ; pas un conteneur : passe-plat
    mov     rdx, rsi
    ret
.xnf2:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56
    mov     [L_LIM], rdx
    mov     r12, rdi                     ; r12 = conteneur
    mov     r13, rsi                     ; r13 = taille conteneur
    cmp     r13, 25
    jb      .bad
    cmp     byte [r12+4], 2              ; version
    jne     .bad
    movzx   eax, byte [r12+5]            ; shift
    cmp     eax, 1
    ja      .bad
    mov     [L_SHIFT], rax
    mov     r14, [r12+8]                 ; r14 = orig
    mov     r15, [r12+16]                ; r15 = nblk
    mov     rax, r14
    shr     rax, 48                      ; orig < 256 TiB (pas de débordement plus bas)
    jnz     .bad
    test    r15, r15
    jz      .bad
    mov     rax, r13
    sub     rax, 25
    shr     rax, 3
    cmp     r15, rax                     ; table + octet de tête dans le fichier
    ja      .bad
    lea     rax, [r15*8+25]
    mov     [L_DATA], rax
    mov     rax, r14
    sub     rax, [L_SHIFT]
    jbe     .bad                         ; orig > shift
    test    al, 1
    jnz     .bad                         ; (orig - shift) pair : pas d'octet de queue isolé
    add     rax, V7_BLK_BYTES-1
    shr     rax, 15
    cmp     rax, r15                     ; nblk == ceil((orig - shift) / 32768)
    jne     .bad

    ; blocs à décoder : ceux qui couvrent [0, min(limite, orig))
    mov     rax, [L_LIM]
    test    rax, rax
    jz      .lim_all
    cmp     rax, r14
    jb      .lim_set
.lim_all:
    mov     rax, r14
.lim_set:
    xor     ecx, ecx
    sub     rax, [L_SHIFT]
    jbe     .ndec                        ; limite <= octet de tête : 0 bloc
    lea     rcx, [rax+V7_BLK_BYTES-1]
    shr     rcx, 15
.ndec:
    mov     [L_NDEC], rcx
    shl     rcx, 15
    add     rcx, [L_SHIFT]
    cmp     rcx, r14
    cmova   rcx, r14
    mov     [L_DEND], rcx                ; octets valides = min(orig, shift + ndec*32768)

    ; destination : mapping anonyme (zéro), taille arrondie à la page
    lea     rsi, [rcx+4095]
    and     rsi, -4096
    mov     [L_MAPLEN], rsi
    xor     edi, edi
    mov     edx, 3                       ; PROT_READ | PROT_WRITE
    mov     r10d, 0x22                   ; MAP_PRIVATE | MAP_ANONYMOUS
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, XU_SYS_MMAP
    syscall
    cmp     rax, -4095
    jae     .ret_err                     ; -errno
    mov     rbx, rax                     ; rbx = destination

    cmp     qword [L_SHIFT], 0
    je      .blocks
    mov     rax, [L_DATA]
    mov     al, [r12+rax-1]              ; octet de tête
    mov     [rbx], al
.blocks:
    xor     ebp, ebp                     ; rbp = b
.blk:
    cmp     rbp, [L_NDEC]
    jae     .done
    ; --- validation du bloc b ---
    mov     rax, [r12+24+rbp*8]          ; offset absolu
    cmp     rax, [L_DATA]
    jb      .bad_free
    mov     rcx, r13
    sub     rcx, rax                     ; rcx = octets disponibles
    jb      .bad_free
    cmp     rcx, V7_EXC_OFF
    jb      .bad_free
    lea     rdi, [r12+rax]               ; rdi = bloc
    cmp     dword [rdi+20], V7_EXC_OFF
    jne     .bad_free
    mov     edx, [rdi+16]                ; n_exc
    cmp     edx, V7_MAX_EXC
    ja      .bad_free
    lea     eax, [rdx+rdx*2+V7_EXC_OFF]
    cmp     [rdi+24], eax                ; total == exc_off + 3*n_exc
    jne     .bad_free
    cmp     rax, rcx                     ; bloc entièrement dans le fichier
    ja      .bad_free
    test    edx, edx
    jz      .valid
    lea     r8, [rdi+V7_EXC_OFF]
.exc:
    cmp     word [r8], V7_MAX_EXC        ; idx < 16384 (sinon écriture hors bloc)
    jae     .bad_free
    add     r8, 3
    dec     edx
    jnz     .exc
.valid:
    ; --- décodage : at = shift + b*32768 ---
    mov     rsi, rbp
    shl     rsi, 15
    add     rsi, [L_SHIFT]
    lea     rax, [rsi+V7_BLK_BYTES]
    cmp     rax, r14
    ja      .partial
    add     rsi, rbx                     ; bloc complet : décodage direct en place
    call    xeno_v7_dec_blk_asm
    inc     rbp
    jmp     .blk
.partial:                                ; seul le dernier bloc peut être partiel
    mov     [L_AT], rsi
    lea     rsi, [xu_tail]
    call    xeno_v7_dec_blk_asm
    mov     rdi, [L_AT]
    mov     rcx, r14
    sub     rcx, rdi
    add     rdi, rbx
    lea     rsi, [xu_tail]
    rep     movsb
    inc     rbp
    jmp     .blk

.done:
    mov     rdi, r12                     ; conteneur devenu inutile
    mov     rsi, r13
    mov     eax, XU_SYS_MUNMAP
    syscall
    mov     rax, [L_DEND]
    mov     [xeno_unwrap_bytes], rax
    mov     rax, rbx
    mov     rdx, r14
    jmp     .out
.bad_free:
    mov     rdi, rbx
    mov     rsi, [L_MAPLEN]
    mov     eax, XU_SYS_MUNMAP
    syscall
.bad:
    mov     rax, -1
.ret_err:
    xor     edx, edx
.out:
    vzeroupper
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
