// XenoLoader.js — Three.js loader for XENO v7 BF16 (XV7 container from `xeno p` / xeno_py).
// Progressive: one file, tier 'T0' preview / 'T1' draft / 'T2' exact (default, bit-exact C parity).
//   const geo = await new XenoLoader().setTier('T1').loadAsync('weights.xv7');
// Interprets weights as vec3 rows (positions); use userData.xeno for LOD scheduling.
import { BufferGeometry, Float32BufferAttribute, Loader, FileLoader } from 'three';
import { decodeXV7 } from './xeno_decode.js';

export class XenoLoader extends Loader {
  constructor(manager) { super(manager); this.tier = 'T2'; }
  setTier(t) { this.tier = t; return this; }
  load(url, onLoad, onProgress, onError) {
    new FileLoader(this.manager).setResponseType('arraybuffer').load(url,
      (data) => { try { onLoad(this.parse(data)); } catch (e) { if (onError) onError(e); } },
      onProgress, onError);
  }
  parse(buffer) {
    const out = decodeXV7(buffer, this.tier);
    const geo = new BufferGeometry();
    geo.setAttribute('position', new Float32BufferAttribute(out.subarray(0, out.length - (out.length % 3)), 3));
    geo.userData.xeno = { weights: out.length, tier: this.tier };
    return geo;
  }
}
export { decodeXV7 };
