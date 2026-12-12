"""GPU (torch) decoder for the XENO v3 row codec -- 256-column blocks.

Bit-exact with ``xeno_v3_unpack_bf16`` for matrices whose ``cols`` is a multiple
of 256 (the sub-block/tail path is not ported; ``XenoInfLinear`` falls back to
the C decoder there).

Split of work:

* **Host** -- the block structure is parsed with a cheap numpy scan: every row
  advances independently, one vectorised step per block index, giving the
  absolute offset and mode of each 256-element block.
* **Device** -- every per-element operation (bit unpacking, palette gathers,
  escape lanes, bf16 assembly) runs as batched torch ops on ``device``: CUDA on
  a GPU, or CPU for bit-exact verification against the C codec.

Nothing dense is ever materialised: only one chunk of packed bytes plus its
decoded block window lives on the device at a time.
"""
import numpy as np
import torch

BLK = 256
# Widest block payload (mode 0x02 with 256 escapes: 403 + 256); every field
# read below stays inside this window.
_W = 660


def _read_u16(a, idx):
    idx = np.minimum(idx, a.size - 2)
    return a[idx].astype(np.int64) | (a[idx + 1].astype(np.int64) << 8)


def parse_block_offsets(stream, row_off, r0, nrows, cols):
    """Absolute byte offset of every 256-block for rows ``[r0, r0+nrows)``.

    Returns a flat int64 array ordered row-major: row r0 block 0, block 1, ...,
    then row r0+1, ...
    """
    nblk = cols // BLK
    ptr = np.asarray(row_off[r0:r0 + nrows], dtype=np.int64).copy()
    offs = np.empty((nblk, nrows), dtype=np.int64)
    for b in range(nblk):
        offs[b] = ptr
        mode = stream[ptr].astype(np.int64)
        size = np.select(
            [mode == 0x03, mode == 0x05, mode == 0x07, mode == 0x06,
             mode == 0x00, mode == 0x01, mode == 0x04, mode == 0x08],
            [np.full(nrows, 513), 35 + 2 * _read_u16(stream, ptr + 33),
             362 + _read_u16(stream, ptr + 8), 388 + _read_u16(stream, ptr + 2),
             np.full(nrows, 258), np.full(nrows, 325),
             326 + _read_u16(stream, ptr + 4), np.full(nrows, 73)],
            default=403 + _read_u16(stream, ptr + 17))
        ptr += size
    return offs.T.reshape(-1)


def _codes(ws, col, nbytes, nbits):
    """Unpack ``nbits``-wide codes, LSB-first, into ``[k, 256]`` (same order as C)."""
    buf = ws[:, col:col + nbytes]
    if nbits == 2:
        return torch.stack([(buf >> (2 * j)) & 3 for j in range(4)], 2).reshape(-1, BLK)
    if nbits == 4:
        return torch.stack([buf & 15, (buf >> 4) & 15], 2).reshape(-1, BLK)
    b = buf.contiguous().view(-1, 32, 3)
    v = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16)
    return torch.stack([(v >> (3 * k)) & 7 for k in range(8)], 2).reshape(-1, BLK)


def _palette(ws, col, k):
    p = torch.zeros((ws.shape[0], 16), dtype=torch.int32, device=ws.device)
    p[:, :k] = ws[:, col:col + k]
    return p


def _escape(ws, exp, mask, esc_col):
    """Overwrite escape lanes with the next escape byte, in ascending lane order."""
    order = (torch.cumsum(mask.int(), 1) - 1).clamp(min=0)
    return torch.where(mask, ws.gather(1, esc_col + order), exp)


def _word(sm, exp):
    return ((sm & 0x80) << 8) | ((exp & 0xFF) << 7) | (sm & 0x7F)


def _decode_window(w, m):
    """Decode the blocks of one mode from their payload windows ``w`` [k, _W]."""
    k = w.shape[0]
    lane = torch.arange(BLK, device=w.device)
    if m == 0x03:  # raw bf16
        return w[:, 1 + 2 * lane] | (w[:, 2 + 2 * lane] << 8)
    if m == 0x05:  # sparse mask + nonzero bf16 values
        maskb = w[:, 1:33]
        bits = torch.stack([(maskb >> b) & 1 for b in range(8)], 2).reshape(-1, BLK)
        pos = (torch.cumsum(bits, 1) - 1).clamp(min=0)
        col = 35 + 2 * pos
        vals = w.gather(1, col) | (w.gather(1, col + 1) << 8)
        return torch.where(bits.bool(), vals, torch.zeros_like(vals))

    if m == 0x08:  # 2-bit index into a 4-value bf16 palette
        pal = w[:, 1:9:2] | (w[:, 2:9:2] << 8)
        return torch.gather(pal, 1, _codes(w, 9, 64, 2))

    if m == 0x00:
        exp = w[:, 1:2].expand(k, BLK)
        sm = w[:, 2:258]
    elif m == 0x01:
        exp = torch.gather(_palette(w, 1, 4), 1, _codes(w, 5, 64, 2))
        sm = w[:, 69:325]
    elif m == 0x02:
        nesc = w[:, 17] | (w[:, 17 + 1] << 8)
        code = _codes(w, 19, 128, 4)
        exp = torch.gather(_palette(w, 1, 16), 1, code)
        exp = _escape(w, exp, (code == 15) & (nesc > 0)[:, None], 403)
        sm = w[:, 147:403]
    elif m == 0x04:
        nesc = w[:, 4] | (w[:, 4 + 1] << 8)
        code = _codes(w, 6, 64, 2)
        exp = torch.gather(_palette(w, 1, 3), 1, code)
        exp = _escape(w, exp, (code == 3) & (nesc > 0)[:, None], 326)
        sm = w[:, 70:326]
    elif m == 0x06:
        nesc = w[:, 2] | (w[:, 2 + 1] << 8)
        code = _codes(w, 4, 128, 4)
        exp = (w[:, 1:2] + code) & 0xFF
        exp = _escape(w, exp, (code == 15) & (nesc > 0)[:, None], 388)
        sm = w[:, 132:388]
    elif m == 0x07:
        nesc = w[:, 8] | (w[:, 8 + 1] << 8)
        code = _codes(w, 10, 96, 3)
        exp = torch.gather(_palette(w, 1, 7), 1, code)
        exp = _escape(w, exp, (code == 7) & (nesc > 0)[:, None], 362)
        sm = w[:, 106:362]
    else:
        raise ValueError(f"unknown block mode 0x{m:02x}")
    return _word(sm, exp)


def decode_rows(stream, row_off, r0, nrows, cols, device=None):
    """Decode rows ``[r0, r0+nrows)`` of a v3-packed matrix to bf16 on ``device``.

    ``stream`` is the packed uint8 buffer, ``row_off`` the (rows+1) int64 offset
    table. Bit-exact with ``xeno_v3_unpack_bf16`` when ``cols % 256 == 0``.
    """
    if cols % BLK:
        raise NotImplementedError("GPU v3 decode needs cols % 256 == 0 (tail path is C-only)")
    if device is None:
        device = stream.device
    s_np = stream.detach().cpu().numpy()
    ro_np = row_off.detach().cpu().numpy()
    offs = parse_block_offsets(s_np, ro_np, r0, nrows, cols)

    base, end = int(ro_np[r0]), int(ro_np[r0 + nrows])
    chunk = torch.from_numpy(s_np[base:end]).to(device)
    chunk = torch.cat([chunk, chunk.new_zeros(_W)])
    off_rel = torch.from_numpy(offs - base).to(device)
    win = chunk[off_rel[:, None] + torch.arange(_W, device=device)].to(torch.int32)
    mode = win[:, 0]

    out = torch.empty((win.shape[0], BLK), dtype=torch.int32, device=device)
    for m in torch.unique(mode).tolist():
        sel = (mode == m).nonzero(as_tuple=True)[0]
        out[sel] = _decode_window(win[sel], m)
    return (out & 0xFFFF).to(torch.int16).view(torch.bfloat16).view(nrows, cols)


