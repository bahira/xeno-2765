; kernel.asm - a real mini kernel: take over from UEFI, own GDT/IDT, PIT, keyboard.
; Build: nasm -f bin kernel.asm -o kernel.efi
; Boot (QEMU + OVMF, serial captured):
;   qemu-system-x86_64 -machine q35 -m 256 \
;     -drive if=pflash,format=raw,readonly=on,file=edk2-x86_64-code.fd \
;     -drive if=pflash,format=raw,file=vars.fd \
;     -drive format=raw,file=fat:rw:esp -nographic -monitor none \
;     -device isa-debug-exit,iobase=0x501,iosize=0x04 -no-reboot -net none
%include "efi_header.inc"

%define MMAP_BUFSZ 131072

entry:
    mov r15, rdx                 ; SystemTable
    mov r13, rcx                 ; ImageHandle
    call serial_init
    lea r9, [rel msg_boot]
    call serial_puts
    mov r14, [r15+0x60]          ; BootServices

    ; GetMemoryMap then ExitBootServices, retry if the map changed
    mov qword [rel mmap_size], MMAP_BUFSZ
.map_retry:
    sub rsp, 40
    lea rax, [rel mmap_ver]
    mov [rsp+32], rax
    lea rcx, [rel mmap_size]
    lea rdx, [rel mmap_buf]
    lea r8,  [rel mmap_key]
    lea r9,  [rel mmap_desc]
    mov rax, [r14+0x38]          ; GetMemoryMap
    call rax
    add rsp, 40

    sub rsp, 40
    mov rcx, r13
    mov rdx, [rel mmap_key]
    mov rax, [r14+0xE8]          ; ExitBootServices
    call rax
    add rsp, 40
    test rax, rax
    jnz .map_retry

    ; ---- UEFI is gone: we own the machine ----
    cli
    lea r9, [rel msg_ebs]
    call serial_puts
    call setup_gdt
    call setup_idt
    call setup_pic
    call setup_pit
    call setup_paging
    call setup_fpu
    call vga_init
    lea r9, [rel msg_alive]
    call serial_puts
    sti
%ifdef XENO_C
    extern xeno_run
    sub rsp, 40
    call xeno_run
    add rsp, 40
    mov dx, 0x501
    mov al, 1
    out dx, al
%endif
.loop:
    hlt
    jmp .loop

; ------------------------------------------------------------------ helpers
serial_init:
    mov dx, 0x3f9
    xor al, al
    out dx, al
    mov dx, 0x3fb
    mov al, 0x80
    out dx, al
    mov dx, 0x3f8
    mov al, 1
    out dx, al
    mov dx, 0x3f9
    xor al, al
    out dx, al
    mov dx, 0x3fb
    mov al, 0x03
    out dx, al
    mov dx, 0x3fa
    mov al, 0xC7
    out dx, al
    ret

serial_putc:                     ; al = char; clobbers rax, rdx, r10
    mov r10b, al
.wait:
    mov dx, 0x3fd
    in al, dx
    test al, 0x20
    jz .wait
    mov al, r10b
    mov dx, 0x3f8
    out dx, al
    ret

serial_puts:                     ; r9 = 0-terminated string
    push r9
.next:
    mov al, [r9]
    test al, al
    jz .done
    call serial_putc
    inc r9
    jmp .next
.done:
    pop r9
    ret

hex_byte:                        ; al = byte; clobbers rax, r11, r10
    mov r11b, al
    shr al, 4
    call hex_nib
    mov al, r11b
    and al, 0x0f
    call hex_nib
    ret
hex_nib:
    cmp al, 10
    jb .num
    add al, 'a'-10
    jmp .out
.num:
    add al, '0'
.out:
    call serial_putc
    ret

; ------------------------------------------------------------------ GDT
setup_gdt:
    mov word [rel gdtr], gdt_end-gdt-1
    lea rax, [rel gdt]
    mov [rel gdtr+2], rax
    lgdt [rel gdtr]
    push 0x08
    lea rax, [rel .reload]
    push rax
    retfq
.reload:
    mov ax, 0x10
    mov ds, ax
    mov es, ax
    mov fs, ax
    mov gs, ax
    mov ss, ax
    ret

; ------------------------------------------------------------------ IDT
set_gate:                        ; rdi = vector, rsi = handler
    mov rax, rdi
    shl rax, 4
    lea rbx, [rel idt]
    add rbx, rax
    mov [rbx], si
    mov word [rbx+2], 0x08
    mov byte [rbx+4], 0
    mov byte [rbx+5], 0x8E
    mov rax, rsi
    shr rax, 16
    mov [rbx+6], ax
    shr rax, 16
    mov [rbx+8], eax
    mov dword [rbx+12], 0
    ret

setup_idt:
    xor rdi, rdi
.fill:
    lea rsi, [rel isr_default]
    call set_gate
    inc rdi
    cmp rdi, 256
    jb .fill
    lea rsi, [rel isr_timer]
    mov rdi, 32
    call set_gate
    lea rsi, [rel isr_kb]
    mov rdi, 33
    call set_gate
    mov word [rel idtr], 4095
    lea rax, [rel idt]
    mov [rel idtr+2], rax
    lidt [rel idtr]
    ret

isr_default:
    lea r9, [rel msg_exc]
    call serial_puts
    cli
.h:
    hlt
    jmp .h

isr_timer:
    push rax
    push rdx
    push r10
    push r11
    push rdi
    inc qword [rel ticks]
    cmp qword [rel bench], 0
    jne .no_ui
    mov al, '.'
    call serial_putc
    mov rax, [rel ticks]
    mov rdi, 0xB8000 + (2*80)*2
    and al, 0x0f
    cmp al, 10
    jb .digit
    add al, 'a'-10-'0'
.digit:
    add al, '0'
    mov ah, 0x0E
    mov [rdi], ax
    cmp qword [rel ticks], 30
    jb .no_ui
    mov dx, 0x501
    mov al, 1
    out dx, al
.no_ui:
    mov al, 0x20
    out 0x20, al
    pop rdi
    pop r11
    pop r10
    pop rdx
    pop rax
    iretq

isr_kb:
    push rax
    push rdx
    push r10
    push r11
    in al, 0x60
    call hex_byte
    mov al, 0x20
    out 0x20, al
    pop r11
    pop r10
    pop rdx
    pop rax
    iretq

; ------------------------------------------------------------------ PIC + PIT
setup_pic:
    mov al, 0x11
    out 0x20, al
    out 0xA0, al
    mov al, 0x20
    out 0x21, al
    mov al, 0x28
    out 0xA1, al
    mov al, 0x04
    out 0x21, al
    mov al, 0x02
    out 0xA1, al
    mov al, 0x01
    out 0x21, al
    out 0xA1, al
    mov al, 0xFC                 ; enable IRQ0 (timer) + IRQ1 (keyboard)
    out 0x21, al
    mov al, 0xFF
    out 0xA1, al
    ret

setup_pit:
    mov al, 0x36
    out 0x43, al
    mov ax, 11932               ; ~100 Hz
    out 0x40, al
    mov al, ah
    out 0x40, al
    ret

; ------------------------------------------------------------------ paging
; translate a virtual address to physical by walking the current page tables
; rdi = virtual -> rax = physical (-1 on fault)
translate:
    mov rax, cr3
    and rax, ~0xFFF
    mov rbx, rdi
    shr rbx, 39
    and rbx, 0x1FF
    mov rax, [rax + rbx*8]
    test al, 1
    jz .fail
    and rax, ~0xFFF
    mov rbx, rdi
    shr rbx, 30
    and rbx, 0x1FF
    mov rax, [rax + rbx*8]
    test al, 1
    jz .fail
    test rax, 0x80
    jnz .is1g
    and rax, ~0xFFF
    mov rbx, rdi
    shr rbx, 21
    and rbx, 0x1FF
    mov rax, [rax + rbx*8]
    test al, 1
    jz .fail
    test rax, 0x80
    jnz .is2m
    and rax, ~0xFFF
    mov rbx, rdi
    shr rbx, 12
    and rbx, 0x1FF
    mov rax, [rax + rbx*8]
    test al, 1
    jz .fail
    and rax, ~0xFFF
    mov rbx, rdi
    and rbx, 0xFFF
    add rax, rbx
    ret
.is2m:
    and rax, ~0x1FFFFF
    mov rbx, rdi
    and rbx, 0x1FFFFF
    add rax, rbx
    ret
.is1g:
    and rax, ~0x3FFFFFFF
    mov rbx, rdi
    and rbx, 0x3FFFFFFF
    add rax, rbx
    ret
.fail:
    mov rax, -1
    ret

setup_paging:
    ; new PML4 = copy of the live one
    mov rax, cr3
    and rax, ~0xFFF
    mov rsi, rax
    lea rdi, [rel pml4_new]
    mov rcx, 512
    rep movsq
    ; PDPT[0] -> PD
    lea rax, [rel pd_new]
    or rax, 3
    lea rdi, [rel pdpt_new]
    mov [rdi], rax
    ; PD: 512 x 2 MiB identity pages (512 MiB)
    lea rdi, [rel pd_new]
    mov rax, 0x83
    mov rcx, 512
.fill:
    mov [rdi], rax
    add rdi, 8
    add rax, 0x200000
    loop .fill
    ; PML4[1] -> PDPT  (virtual 0x8000000000 = 512 GiB)
    lea rax, [rel pdpt_new]
    or rax, 3
    lea rdi, [rel pml4_new]
    mov [rdi + 1*8], rax
    ; load CR3 with the physical address of pml4_new
    lea rdi, [rel pml4_new]
    call translate
    mov cr3, rax
    ; verify identity: read the first code byte through alias+physical and
    ; compare with the virtual read of the same byte
    lea rdi, [rel entry]
    call translate
    cmp rax, -1
    je .bad
    mov rbx, rax
    mov rdi, 0x8000000000
    add rdi, rbx
    mov al, [rdi]
    lea rsi, [rel entry]
    mov cl, [rsi]
    cmp al, cl
    jne .bad
    mov rdi, 0xB8000 + (3*80)*2
    mov word [rdi], 0x2F50          ; 'P' in the corner, visual proof
    lea r9, [rel msg_paging_ok]
    call serial_puts
    ret
.bad:
    lea r9, [rel msg_paging_bad]
    call serial_puts
    ret

; ------------------------------------------------------------------ FPU/AVX
setup_fpu:
    mov rax, cr0
    and rax, ~((1<<2)|(1<<3))     ; clear EM and TS
    or rax, (1<<1)               ; MP
    mov cr0, rax
    mov rax, cr4
    or rax, (1<<9)|(1<<10)|(1<<18) ; OSFXSR | OSXMMEXCPT | OSXSAVE
    mov cr4, rax
    xor ecx, ecx
    mov eax, 0x7                 ; x87 | SSE | AVX
    xor edx, edx
    xsetbv
    ret

; ------------------------------------------------------------------ VGA text
vga_init:
    mov rdi, 0xB8000
    mov rcx, 80*25
    mov ax, 0x0720
    rep stosw
    lea rsi, [rel vga_banner]
    mov rdi, 0xB8000
.v:
    lodsb
    test al, al
    jz .done
    mov ah, 0x0F
    mov [rdi], ax
    add rdi, 2
    jmp .v
.done:
    ret

; ------------------------------------------------------------------ data
align 4096, db 0
reloc_page:
    dd data_page,12
    dw 0xa000,0
align 4096, db 0
data_page:
    dq PREFERRED_BASE+entry

msg_boot:  db 'XENO kernel: UEFI entry',13,10,0
msg_ebs:   db 'XENO kernel: boot services exited',13,10,0
msg_alive: db 'XENO kernel: interrupts on, hlt loop',13,10,0
msg_exc:   db 13,10,'XENO kernel: EXCEPTION, halted',13,10,0
msg_paging_ok:  db 'XENO kernel: paging OK (new CR3, identity map at 0x8000000000)',13,10,0
msg_paging_bad: db 'XENO kernel: paging FAILED',13,10,0
vga_banner: db 'XENO OS - bare metal kernel',0

gdt: dq 0
     dq 0x00AF9A000000FFFF
     dq 0x00CF92000000FFFF
gdt_end:
gdtr: dw 0
      dq 0

align 16
idt: times 256*16 db 0
idtr: dw 0
      dq 0

%ifdef XENO_C
global ticks
global bench
%endif
ticks: dq 0
bench: dq 0

mmap_size: dq 0
mmap_key:  dq 0
mmap_desc: dq 0
mmap_ver:  dd 0
mmap_buf:  resb MMAP_BUFSZ

align 4096, db 0
pml4_new: times 4096 db 0
pdpt_new: times 4096 db 0
pd_new:   times 4096 db 0

align 512, db 0
data_end:
align 4096, db 0
virtual_end:
