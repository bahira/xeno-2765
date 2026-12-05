'use strict';
// Use the prebuilt win32-x64 addon when present; otherwise build from source.
const fs = require('fs');
const path = require('path');
const cp = require('child_process');

const bin = path.join(__dirname, 'build', 'Release', 'xenocodec.node');
if (process.platform === 'win32' && process.arch === 'x64' && fs.existsSync(bin)) {
    console.log('xenocodec: using the prebuilt win32-x64 addon');
    process.exit(0);
}
cp.execSync('node-gyp rebuild', { stdio: 'inherit', shell: true, cwd: __dirname });
