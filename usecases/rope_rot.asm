; rope_rot.asm - libm-free unitary RoPE rotation in Q31, NASM (Windows x64 ABI).
;
; void rope_rot_asm(const long long *e, int ne, const long long *o, int no,
;                   long long thQ, long long PI2Q, double *cs, double *sn);
;
; E = Horner(e, u); O = Horner(o, u); V = mul(thQ, O); u = thQ^2/pi^2 in Q31
; cos + i sin = ((E^2 - V^2) + 2i E V) / (E^2 + V^2)
; mul(a,b) = (a*b) >> 31 done exactly with imul + shrd (128-bit product).
; Build: nasm -f win64 rope_rot.asm -o rope_rot.obj

bits 64
default rel

section .text
global rope_rot_asm

; Windows x64: rcx, rdx, r8, r9 then [rsp+40], [rsp+48], [rsp+56], [rsp+64]
rope_rot_asm:
    push rbx
    push rbp
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    ; rsp shifted by 64: 5th arg now at [rsp+104]
    mov rsi, rcx                 ; e
    mov r14d, edx                ; ne
    mov rdi, r8                  ; o
    mov r15d, r9d                ; no
    mov rbx, [rsp+104]           ; thQ
    mov rbp, [rsp+112]           ; PI2Q
    mov r12, [rsp+120]           ; cs
    mov r13, [rsp+128]           ; sn

    ; t2 = mul(thQ, thQ)
    mov rax, rbx
    imul rbx
    shrd rax, rdx, 31
    ; u = (t2 << 31) / PI2Q  (128-bit numerator)
    mov r8, rax                  ; t2
    cqo
    shld rdx, rax, 31
    shl rax, 31
    idiv rbp
    mov r9, rax                  ; u

    ; E = Horner(e, u)
    mov rcx, r14
    dec rcx
    mov r10, [rsi + rcx*8]
    dec rcx
    js .doneE
.loopE:
    mov rax, r10
    imul r9
    shrd rax, rdx, 31
    add rax, [rsi + rcx*8]
    mov r10, rax
    dec rcx
    jns .loopE
.doneE:

    ; O = Horner(o, u)
    mov rcx, r15
    dec rcx
    mov r11, [rdi + rcx*8]
    dec rcx
    js .doneO
.loopO:
    mov rax, r11
    imul r9
    shrd rax, rdx, 31
    add rax, [rdi + rcx*8]
    mov r11, rax
    dec rcx
    jns .loopO
.doneO:

    ; V = mul(thQ, O)
    mov rax, rbx
    imul r11
    shrd rax, rdx, 31
    mov r8, rax                 ; V

    ; EE = mul(E,E)
    mov rax, r10
    imul r10
    shrd rax, rdx, 31
    mov rcx, rax                ; EE
    ; VV = mul(V,V)
    mov rax, r8
    imul r8
    shrd rax, rdx, 31
    mov r9, rax                 ; VV
    ; EV = mul(E,V)
    mov rax, r10
    imul r8
    shrd rax, rdx, 31           ; EV

    mov rbx, rcx
    sub rbx, r9                 ; re = EE - VV
    add rcx, r9                 ; den = EE + VV
    lea rbp, [rax+rax]           ; im = 2*EV

    cvtsi2sd xmm0, rbx
    cvtsi2sd xmm1, rcx
    divsd xmm0, xmm1
    movsd [r12], xmm0
    cvtsi2sd xmm0, rbp
    cvtsi2sd xmm1, rcx
    divsd xmm0, xmm1
    movsd [r13], xmm0

    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbp
    pop rbx
    ret
