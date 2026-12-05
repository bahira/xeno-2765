#!/usr/bin/env node
'use strict';
// Minimal stdio MCP server exposing the XENO BF16 codec to agents.
// No dependencies: JSON-RPC 2.0 over newline-delimited stdin/stdout.
const fs = require('fs');
const readline = require('readline');

let codec;
try { codec = require('../../bindings/npm'); } catch (e) { codec = require('xenocodec'); }

const MAGIC = Buffer.from('XN16');
const VERSION = 1;

function compressFile(input, output) {
    const buf = fs.readFileSync(input);
    if (buf.length % 2) throw new Error('input must be an even number of bytes (little-endian uint16 BF16 values)');
    const n = buf.length / 2;
    const { payload, offsets } = codec.compress(buf);
    const hdr = Buffer.alloc(20);
    MAGIC.copy(hdr, 0);
    hdr.writeUInt32LE(VERSION, 4);
    hdr.writeBigUInt64LE(BigInt(n), 8);
    hdr.writeUInt32LE(offsets.length, 16);
    const out = output || input + '.xn16';
    fs.writeFileSync(out, Buffer.concat([hdr, offsets, payload]));
    return { out, n, raw: buf.length, comp: hdr.length + offsets.length + payload.length };
}

function parseContainer(file) {
    const b = fs.readFileSync(file);
    if (b.length < 20 || !b.subarray(0, 4).equals(MAGIC)) throw new Error('not an XN16 file');
    const ver = b.readUInt32LE(4);
    if (ver !== VERSION) throw new Error('unsupported XN16 version ' + ver);
    const n = Number(b.readBigUInt64LE(8));
    const offlen = b.readUInt32LE(16);
    return { n, offlen, offsets: b.subarray(20, 20 + offlen), payload: b.subarray(20 + offlen) };
}

function decompress(input, output) {
    const c = parseContainer(input);
    const raw = codec.decompress(c.payload, c.offsets, c.n);
    const out = output || input.replace(/\.xn16$/, '') + '.raw';
    fs.writeFileSync(out, raw);
    return { out, n: c.n, comp: fs.statSync(input).size, raw: raw.length };
}

function info(input) {
    const c = parseContainer(input);
    const size = fs.statSync(input).size;
    return { n: c.n, payload: c.payload.length, offsets: c.offlen, total: size, raw: c.n * 2, ratio: size / (c.n * 2) };
}

function fmt(o) {
    return Object.entries(o).map(([k, v]) => `${k}: ${typeof v === 'number' ? (k === 'ratio' ? (v * 100).toFixed(2) + '%' : v) : v}`).join('\n');
}

const TOOLS = [
    {
        name: 'xeno_compress',
        description: 'Compress a file of little-endian uint16 BF16 values with the XENO codec (lossless, bit-exact). Writes an XN16 container and returns the ratio.',
        inputSchema: {
            type: 'object',
            properties: {
                input: { type: 'string', description: 'path to the raw BF16 file' },
                output: { type: 'string', description: 'optional output path (default: <input>.xn16)' }
            },
            required: ['input']
        }
    },
    {
        name: 'xeno_decompress',
        description: 'Decompress an XN16 container written by xeno_compress back to raw BF16 bytes.',
        inputSchema: {
            type: 'object',
            properties: {
                input: { type: 'string', description: 'path to the .xn16 file' },
                output: { type: 'string', description: 'optional output path (default: <input without .xn16>.raw)' }
            },
            required: ['input']
        }
    },
    {
        name: 'xeno_info',
        description: 'Inspect an XN16 container: element count, compressed sizes and ratio.',
        inputSchema: {
            type: 'object',
            properties: { input: { type: 'string', description: 'path to the .xn16 file' } },
            required: ['input']
        }
    }
];

function callTool(name, a) {
    if (name === 'xeno_compress') return fmt(compressFile(a.input, a.output));
    if (name === 'xeno_decompress') return fmt(decompress(a.input, a.output));
    if (name === 'xeno_info') return fmt(info(a.input));
    throw new Error('unknown tool: ' + name);
}

function send(o) { process.stdout.write(JSON.stringify(o) + '\n'); }

function handle(msg) {
    const { id, method, params } = msg;
    if (id === undefined || id === null) return; // notifications need no answer
    if (method === 'initialize') {
        return send({ jsonrpc: '2.0', id, result: {
            protocolVersion: (params && params.protocolVersion) || '2024-11-05',
            capabilities: { tools: {} },
            serverInfo: { name: 'xeno', version: '0.1.0' }
        } });
    }
    if (method === 'ping') return send({ jsonrpc: '2.0', id, result: {} });
    if (method === 'tools/list') return send({ jsonrpc: '2.0', id, result: { tools: TOOLS } });
    if (method === 'tools/call') {
        try {
            const text = callTool(params && params.name, (params && params.arguments) || {});
            return send({ jsonrpc: '2.0', id, result: { content: [{ type: 'text', text }] } });
        } catch (e) {
            return send({ jsonrpc: '2.0', id, result: { content: [{ type: 'text', text: 'Error: ' + e.message }], isError: true } });
        }
    }
    send({ jsonrpc: '2.0', id, error: { code: -32601, message: 'method not found: ' + method } });
}

const rl = readline.createInterface({ input: process.stdin });
rl.on('line', (line) => {
    if (!line.trim()) return;
    let msg;
    try { msg = JSON.parse(line); } catch (e) { return; }
    try { handle(msg); } catch (e) { if (msg.id !== undefined) send({ jsonrpc: '2.0', id: msg.id, error: { code: -32603, message: String(e && e.message || e) } }); }
});
