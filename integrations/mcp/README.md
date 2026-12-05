# XENO MCP server

A dependency-free stdio MCP server so agents can compress and inspect BF16
weights with the XENO codec.

## Tools

| Tool | Arguments | Does |
|---|---|---|
| `xeno_compress` | `input`, optional `output` | Reads a file of little-endian uint16 BF16 values, writes an XN16 container, returns the ratio. |
| `xeno_decompress` | `input`, optional `output` | Restores raw BF16 bytes from an XN16 container. |
| `xeno_info` | `input` | Element count, compressed sizes and ratio of an XN16 container. |

The roundtrip is bit-exact (`memcmp == 0` on the uint16 payload). Compression is
the same codec as `xenocodec`: per 16384-weight block it picks the smallest of
v7, entropy-coded v7e, or raw.

## Requirements

- Node.js >= 18.
- The native addon: built in `bindings/npm` (`node-gyp` or the shipped
  win32-x64 binary), or the `xenocodec` package installed from npm.

## Run

```bash
node integrations/mcp/server.js
```

## Configure an MCP client

Claude Desktop / Cursor / opencode style config:

```json
{
  "mcpServers": {
    "xeno": {
      "command": "node",
      "args": ["C:/path/to/XENO-2765/integrations/mcp/server.js"]
    }
  }
}
```

On Windows use forward slashes or escaped backslashes in the JSON path.

## Smoke test

```bash
printf '%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' | node integrations/mcp/server.js
```
