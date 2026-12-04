; min.asm - smallest XENO UEFI kernel: print a banner via ConOut and return.
; Build: nasm -f bin min.asm -o min.efi
; Boot (needs QEMU + OVMF):
;   qemu-system-x86_64 -bios OVMF.fd -drive format=raw,file=fat:rw:esp -nographic
; UEFI x64 ABI (MS): rcx = ImageHandle, rdx = SystemTable on entry.
%include "efi_header.inc"

entry:
    sub rsp, 40                ; shadow space + 16-byte alignment
    mov r8, rdx                ; SystemTable (caller-saved)
    mov rax, [r8+0x40]         ; SystemTable->ConOut
    mov rcx, rax              ; this = ConOut
    lea rdx, [rel banner]     ; CHAR16*
    call [rax+8]              ; ConOut->OutputString
    add rsp, 40
%ifdef QEMU_TEST
    ; also write to COM1 (visible under -serial stdio) then exit QEMU.
    ; Only volatile registers (rax, rdx, r9, r10) are touched.
    lea r9, [rel banner_ascii]
.ser:
    mov al, [r9]
    inc r9
    test al, al
    jz .serdone
    mov r10b, al
.wait:
    mov dx, 0x3fd
    in al, dx
    test al, 0x20
    jz .wait
    mov al, r10b
    mov dx, 0x3f8
    out dx, al
    jmp .ser
.serdone:
    mov dx, 0x501              ; isa-debug-exit
    mov al, 1
    out dx, al
%endif
    xor eax, eax              ; EFI_SUCCESS
    ret

align 4096, db 0
reloc_page:
    dd data_page,12
    dw 0xa000,0
align 4096, db 0
data_page:
    dq PREFERRED_BASE+entry
banner:
    dw 'X','E','N','O',' ','k','e','r','n','e','l',' ','o','k',13,10,0
banner_ascii:
    db 'XENO kernel ok',13,10,0
align 512, db 0
data_end:
align 4096, db 0
virtual_end:
