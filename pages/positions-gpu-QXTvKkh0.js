import { l as e } from "./kleinhirn.js";
import { positionColumns as t, positionsPlan as n } from "./positions-BKb0KP83.js";
//#region src/positions-gpu.ts
async function r(r, i, a, o, s, c, l, u) {
	let d = a.hidden, f = 2 * (a.attention.rel?.buckets ?? 0), p = r.device;
	for (let m = 0; m < a.layers; m += 1) {
		let h = n(a, m, s, o);
		u(h, r.device.limits, (e) => i.tensors.get(e)?.size);
		let g = new l(p, h, i.tensors, c), _;
		try {
			_ = await e(r, () => (g.run(f), g.readOutputRaw()), (e) => e);
		} finally {
			g.destroy();
		}
		let v = s ? new Uint16Array(_) : new Float32Array(_), y = [[`layers.${m}.pos_query`, t(v, f, 3 * d, 0, d)], [`layers.${m}.pos_key`, t(v, f, 3 * d, d, d)]];
		for (let [e, t] of y) {
			let n = Math.ceil(t.byteLength / 4) * 4, r = p.createBuffer({
				size: n,
				usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
			});
			p.queue.writeBuffer(r, 0, t), i.tensors.set(e, r), i.gpuBytes += n;
		}
	}
}
//#endregion
export { r as addPositionsGpu };
