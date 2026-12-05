// xenocodec-mcp - exposes the XENO BF16 codec as MCP tools over stdio.
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { z } from "zod";
import { createRequire } from "module";

const require = createRequire(import.meta.url);
const { compress, decompress } = require("../npm/index.js");

const server = new McpServer({ name: "xenocodec", version: "0.1.0" });

server.tool(
  "compress_bf16",
  "Compress BF16 weights with the XENO codec. Input is hex of the raw little-endian bytes (2 per value). Returns n, ratio, payload_hex and offsets_hex.",
  { hex: z.string().describe("BF16 values as hex of little-endian bytes (length multiple of 4)") },
  async ({ hex }) => {
    if (hex.length % 4 !== 0) throw new Error("hex length must be a multiple of 4 (2 bytes per BF16)");
    const { payload, offsets, n } = compress(Buffer.from(hex, "hex"));
    const ratio = (payload.length + offsets.length) / (n * 2);
    return {
      content: [{
        type: "text",
        text: JSON.stringify({ n, ratio, payload_hex: payload.toString("hex"), offsets_hex: offsets.toString("hex") }),
      }],
    };
  }
);

server.tool(
  "decompress_bf16",
  "Decompress a XENO payload+offsets back to BF16 (hex of little-endian bytes).",
  { payload_hex: z.string(), offsets_hex: z.string(), n: z.number().int().positive() },
  async ({ payload_hex, offsets_hex, n }) => {
    const out = decompress(Buffer.from(payload_hex, "hex"), Buffer.from(offsets_hex, "hex"), n);
    return { content: [{ type: "text", text: out.toString("hex") }] };
  }
);

await server.connect(new StdioServerTransport());
