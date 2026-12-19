import { a as e } from "./kleinhirn.js";
//#region src/plan/positions.ts
function t(t, n, r, i) {
	let a = t.attention.rel;
	if (t.attention.kind !== "deberta-relative" || !a) throw Error("positions: needs DeBERTa relative attention");
	let o = t.hidden, s = 2 * a.buckets, c = {
		hidden: o,
		heads: t.heads,
		headDim: t.headDim,
		intermediate: t.intermediate,
		rows: s,
		length: s,
		eps: t.block.norm.eps,
		q8: i
	}, l = e(`pos${n}`, c, 3 * o, o, 0, [
		"w:rel.ln",
		`w:layers.${n}.qkv.weight`,
		`w:layers.${n}.qkv.bias`,
		"posOut"
	]), u = Math.ceil(s * 3 * o * (r ? 2 : 4) / 4) * 4;
	return {
		f16: r,
		length: s,
		batch: 1,
		markers: 0,
		embeddingSize: 1,
		buffers: [
			{
				id: "emb",
				bytes: 4,
				usage: "rw"
			},
			{
				id: "mask",
				bytes: 4,
				usage: "rw"
			},
			{
				id: "posOut",
				bytes: u,
				usage: "rwSrc"
			}
		],
		segments: [{
			name: "positions",
			prefix: `P${n}.`,
			ops: [l]
		}],
		inputs: {
			embeddings: "emb",
			mask: "mask"
		},
		output: {
			buffer: "posOut",
			bytes: u,
			dtype: "storage",
			rows: s,
			cols: 3 * o
		},
		captureSlots: 0,
		captureSlotBytes: 0
	};
}
function n(e, n, r) {
	return Array.from({ length: e.layers }, (i, a) => t(e, a, n, r));
}
function r(e, t, n, r, i) {
	let a = new e.constructor(t * i);
	for (let o = 0; o < t; o += 1) a.set(e.subarray(o * n + r, o * n + r + i), o * i);
	return a;
}
//#endregion
export { r as positionColumns, n as positionPlans, t as positionsPlan };
