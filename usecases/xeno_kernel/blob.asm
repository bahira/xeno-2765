bits 64
section .rdata
global blob_start
global blob_end
global orig_start
global orig_end
global chunk_start
global chunk_end
global bsrc_start
global bsrc_end
blob_start:
incbin "payload.xn27"
blob_end:
orig_start:
incbin "payload.txt"
orig_end:
chunk_start:
incbin "big.xnch"
chunk_end:
bsrc_start:
incbin "big.src"
bsrc_end:
