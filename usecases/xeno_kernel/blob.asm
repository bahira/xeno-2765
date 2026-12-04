bits 64
section .rdata
global blob_start
global blob_end
global orig_start
global orig_end
blob_start:
incbin "payload.xn27"
blob_end:
orig_start:
incbin "payload.txt"
orig_end:
