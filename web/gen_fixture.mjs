// gen_fixture.mjs — build web/fixture.xv7 (2 blocks, with exceptions) via the C CLI.
import fs from 'fs';
import { execSync } from 'child_process';
const N = 16384 * 2;
const buf = Buffer.alloc(N * 2);
// mixed exponents: forces both lut codes AND code-15 exceptions
const exps = [118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135];
for (let i = 0; i < N; i++) {
  const e = exps[i % exps.length] + ((i >> 9) % 3); // drifts out of top-15 sometimes
  const v = (e << 7) | (i & 127);
  buf[2 * i] = v & 255; buf[2 * i + 1] = v >> 8;
}
fs.writeFileSync('web/_tmp.bf16', buf);
execSync('.\\bin\\xeno.exe p web/_tmp.bf16 web/fixture.xv7');
fs.unlinkSync('web/_tmp.bf16');
console.log('fixture written,', fs.statSync('web/fixture.xv7').size, 'bytes');
