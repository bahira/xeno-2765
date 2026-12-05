// Minimal MCP handshake test: spawn the server, list tools, call compress+decompress.
import { spawn } from "child_process";

const srv = spawn(process.execPath, ["server.mjs"], { stdio: ["pipe", "pipe", "inherit"] });
let buf = "";
const pending = new Map();
srv.stdout.on("data", (d) => {
  buf += d.toString();
  let i;
  while ((i = buf.indexOf("\n")) >= 0) {
    const line = buf.slice(0, i).trim();
    buf = buf.slice(i + 1);
    if (!line) continue;
    const msg = JSON.parse(line);
    if (msg.id && pending.has(msg.id)) { pending.get(msg.id)(msg); pending.delete(msg.id); }
  }
});
let id = 0;
function rpc(method, params) {
  const myId = ++id;
  return new Promise((res) => {
    pending.set(myId, res);
    srv.stdin.write(JSON.stringify({ jsonrpc: "2.0", id: myId, method, params }) + "\n");
  });
}
function note(method) { srv.stdin.write(JSON.stringify({ jsonrpc: "2.0", method }) + "\n"); }

const init = await rpc("initialize", { protocolVersion: "2024-11-05", capabilities: {}, clientInfo: { name: "t", version: "0" } });
console.log("server:", init.result.serverInfo.name, init.result.serverInfo.version);
note("notifications/initialized");
const tools = await rpc("tools/list", {});
console.log("tools:", tools.result.tools.map(t => t.name).join(", "));

const hex = Buffer.from([0x00,0x3c, 0x00,0x3c, 0x10,0x3c, 0x20,0x3c]).toString("hex");
const c = await rpc("tools/call", { name: "compress_bf16", arguments: { hex } });
const cres = JSON.parse(c.result.content[0].text);
console.log("compress:", "n=" + cres.n, "ratio=" + cres.ratio.toFixed(4));
const d = await rpc("tools/call", { name: "decompress_bf16", arguments: { payload_hex: cres.payload_hex, offsets_hex: cres.offsets_hex, n: cres.n } });
const back = d.result.content[0].text;
console.log("roundtrip:", back === hex ? "EXACT" : "FAIL (" + back + " vs " + hex + ")");

srv.kill();
process.exit(back === hex ? 0 : 1);
