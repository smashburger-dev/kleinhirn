//#region src/words.ts
var e = class {
	view;
	dtype;
	width;
	stride;
	source;
	rows;
	constructor(e, t, n, r, i) {
		this.view = e, this.dtype = t, this.width = n, this.stride = r, this.source = i, this.rows = Math.floor(e.length / r);
	}
	ensure() {
		return null;
	}
	copyRow(e, t, n) {
		if (!Number.isInteger(e) || e < 0 || e >= this.rows) throw Error(`token id ${e} is outside the vocabulary of ${this.rows} rows (ids are integers from 0)`);
		let r = e * this.stride;
		t.set(this.view.subarray(r, r + this.width), n);
	}
	alloc(e) {
		return this.dtype === "f16" ? new Uint16Array(e) : new Float32Array(e);
	}
	info() {
		return {
			mode: "full",
			source: this.source,
			rows: this.rows,
			width: this.width,
			dtype: this.dtype
		};
	}
};
function t(t, n) {
	if (t.byteLength !== n.rows * n.rowBytes) throw Error(`words.bin is ${t.byteLength} bytes, ${n.rows} rows of ${n.rowBytes} need ${n.rows * n.rowBytes}`);
	let r = n.dtype === "f16" ? new Uint16Array(t) : new Float32Array(t);
	return new e(r, n.dtype, n.width, n.rowBytes / r.BYTES_PER_ELEMENT, "words.bin");
}
function n(t, n, r) {
	return new e(n === "f16" ? new Uint16Array(t) : new Float32Array(t), n, r, r, "legacy");
}
function r(e, t) {
	let n = e.info();
	return n.source === "legacy" && t !== "full" ? {
		...n,
		requested: t,
		note: "legacy manifest has no words.bin"
	} : {
		...n,
		requested: t
	};
}
async function i(e, n) {
	if (n.rowBytes !== n.width * (n.dtype === "f16" ? 2 : 4) + 4) throw Error(`words: rowBytes ${n.rowBytes} is not ${n.width} ${n.dtype} values and a checksum`);
	let r = performance.now(), i = await fetch(e);
	if (!i.ok) throw Error(`fetch ${e}: ${i.status}`);
	let a = await i.arrayBuffer(), o = performance.now() - r;
	if (a.byteLength !== n.bytes) throw Error(`words.bin is ${a.byteLength} bytes, manifest says ${n.bytes}`);
	let s = performance.now(), c = [...new Uint8Array(await globalThis.crypto.subtle.digest("SHA-256", a))].map((e) => e.toString(16).padStart(2, "0")).join(""), l = performance.now() - s;
	if (c !== n.sha256) throw Error("sha256 mismatch on words.bin");
	return {
		table: t(a, n),
		bytes: a.byteLength,
		fetchMs: o,
		sha256Ms: l
	};
}
function a(e, t) {
	let n;
	for (let r = 0; r < t.length; r += 1) {
		let { inputIds: i, seqLen: a } = t[r], o = e.ensure(i, a ?? i.length);
		o && (n ??= []).push(o);
	}
	return n ? Promise.all(n).then(() => void 0) : null;
}
//#endregion
//#region src/weights.ts
async function o(e, t, r, a) {
	if (t.words) {
		let n = await (a ?? i(e + t.words.file, t.words));
		return {
			table: n.table,
			bytes: Number(n.table.info().bytes ?? n.bytes),
			timing: {
				embedJoinMs: 0,
				wordsFetchMs: n.fetchMs,
				wordsSha256Ms: n.sha256Ms
			}
		};
	}
	let o = performance.now(), s = t.tensors.filter((e) => e.keepOnCpu).sort((e, t) => (e.rowStart ?? 0) - (t.rowStart ?? 0));
	if (!s.length) throw Error("manifest has neither words.bin nor a keepOnCpu word table");
	if (s.some((e) => e.name !== "embeddings.word.weight")) throw Error("only the word table stays on the CPU");
	let c = new Uint8Array(s.reduce((e, t) => e + t.byteLength, 0)), l = 0;
	for (let e of s) c.set(new Uint8Array(r[e.shard], e.offset, e.byteLength), l), l += e.byteLength;
	return {
		table: n(c.buffer, s[0].dtype === "f16" ? "f16" : "f32", s[0].shape[1]),
		bytes: 0,
		timing: {
			embedJoinMs: performance.now() - o,
			wordsFetchMs: 0,
			wordsSha256Ms: 0
		}
	};
}
function s(e) {
	return [...new Uint8Array(e)].map((e) => e.toString(16).padStart(2, "0")).join("");
}
async function c(e) {
	let t = await fetch(e);
	if (!t.ok) throw Error(`fetch ${e}: ${t.status}`);
	let n = performance.now();
	return {
		buf: await t.arrayBuffer(),
		bodyMs: performance.now() - n
	};
}
async function l(e) {
	let t = await fetch(e);
	if (!t.ok) throw Error(`fetch ${e}: ${t.status}`);
	return t.json();
}
async function u(e, t, n, r = l) {
	if (t === "q4" || t === "q8") {
		let i = e.replace(/\/(f16|f32)\/manifest\.json(\?.*)?$/, `/${t}/manifest.json$2`);
		return {
			url: i,
			manifest: i === e ? n : await r(i)
		};
	}
	return (t ?? "auto") === "auto" ? n.recommendedPrecision === "q8" ? d(e, n, "q8", r) : n.recommendedPrecision === "f32" ? d(e, n, "f32", r) : {
		url: e,
		manifest: n
	} : {
		url: e,
		manifest: n
	};
}
async function d(e, t, n, r) {
	let i = n === "q8" || n === "q4" ? /\/(f16|f32)\/manifest\.json(?=\?|$)/ : /\/f16\/manifest\.json(?=\?|$)/, a = e.replace(i, `/${n}/manifest.json`);
	if (a === e) return {
		url: e,
		manifest: t,
		note: `manifest recommends ${n}, but its URL is not ${n === "q8" || n === "q4" ? ".../f16/ or .../f32/manifest.json" : ".../f16/manifest.json"}`
	};
	try {
		return {
			url: a,
			manifest: await r(a)
		};
	} catch (r) {
		return {
			url: e,
			manifest: t,
			note: `manifest recommends ${n}, ${n} manifest not available: ${String(r instanceof Error ? r.message : r)}`
		};
	}
}
async function f(e, t) {
	let n = e.slice(0, e.lastIndexOf("/") + 1), r = t ?? await l(e), i = new TextEncoder().encode(JSON.stringify(r)).byteLength, a = 0, o = 0, u = performance.now(), d = await Promise.all(r.shards.map(async (e) => {
		let { buf: t, bodyMs: r } = await c(n + e.file);
		o += r;
		let l = performance.now(), u = s(await crypto.subtle.digest("SHA-256", t));
		if (a += performance.now() - l, u !== e.sha256) throw Error(`sha256 mismatch on ${e.file}`);
		return i += t.byteLength, t;
	})), f = performance.now() - u;
	return {
		manifest: r,
		shardBytes: d,
		downloadBytes: i,
		fetchMs: f,
		bodyMs: o,
		sha256Ms: a
	};
}
//#endregion
//#region src/backend.ts
var p = (e) => e.replace(/\/f16\//, "/f32/");
function m(e, n, r) {
	if (r === "full") return i(e, n);
	let a = performance.now();
	return import("./words-rows-DsElhaea.js").then((i) => i.RemoteRows.open(e, n, {
		progressive: r === "progressive",
		view: t
	})).then((e) => ({
		table: e,
		bytes: 0,
		fetchMs: performance.now() - a,
		sha256Ms: 0
	}));
}
var h = () => import("./webgpu-backend-BPXYwtev.js").then((e) => e.t);
async function g(e, t, n, r, i, a = "full", s, c) {
	let l = e.slice(0, e.lastIndexOf("/") + 1), u = t.words ? m(l + t.words.file, t.words, a) : void 0;
	if (u?.catch(() => void 0), n) return (await h()).loadGpu(n, e, t, u, s, c);
	let [{ loadWasm: d, workerTransport: p }, g] = await Promise.all([import("./wasm-backend-CYBXe5-y.js"), f(e, t)]), _ = await o(l, t, g.shardBytes, u);
	return d(g, t, (r ?? p)(), i, _);
}
//#endregion
//#region src/cache.ts
var _ = [
	1,
	4,
	8,
	16
], v = _[_.length - 1];
function y(e) {
	for (let t of _) if (e <= t) return t;
	throw Error(`batch of ${e} exceeds the maximum of ${v}`);
}
var b = class {
	map = /* @__PURE__ */ new Map();
	maxEntries;
	constructor(e) {
		this.maxEntries = e;
	}
	get size() {
		return this.map.size;
	}
	get enabled() {
		return this.maxEntries > 0;
	}
	get(e) {
		let t = this.map.get(e);
		if (t !== void 0) return this.map.delete(e), this.map.set(e, t), t;
	}
	set(e, t) {
		if (!(this.maxEntries <= 0)) {
			if (this.map.has(e)) this.map.delete(e);
			else if (this.map.size >= this.maxEntries) {
				let e = this.map.keys().next().value;
				e !== void 0 && this.map.delete(e);
			}
			this.map.set(e, t);
		}
	}
	clear() {
		this.map.clear();
	}
};
function x(e) {
	return `${e.inputIds.subarray(0, e.seqLen).join(",")}|${e.markerIndices.join(",")}|${e.markerMask.join(",")}|${e.markerGroups.join(",")}`;
}
function S(e) {
	return `${e.qtype}|${e.inputIds.subarray(0, e.seqLen).join(",")}|${e.markers.join(",")}`;
}
function C(e) {
	return Math.ceil(e / 64) * 64;
}
function w(e, t, n) {
	let r = e.map((e, t) => t).sort((t, r) => n(e[t]) - n(e[r])), i = Array(e.length);
	return r.forEach((e, t) => {
		i[e] = t;
	}), {
		unique: r.map((t) => e[t]),
		slot: t.map((e) => i[e])
	};
}
function T(e, t) {
	let n = /* @__PURE__ */ new Map(), r = [], i = [];
	for (let a of e) {
		let e = t(a), o = n.get(e);
		o === void 0 && (o = r.length, n.set(e, o), r.push(a)), i.push(o);
	}
	return {
		unique: r,
		slot: i
	};
}
//#endregion
//#region src/device.ts
function E(e, t = !1) {
	if (!e || e.length === 0) return null;
	let n = (e) => e === 8 || e === 16, r = e.filter((e) => n(e.M) && n(e.N) && n(e.K) && 32 % e.M == 0 && 64 % e.N == 0), i = (e, t) => {
		let n = r.filter((n) => n.componentType === e && n.resultComponentType === t);
		return n.length === 0 ? null : n.reduce((e, t) => t.M * t.N * t.K > e.M * e.N * e.K ? t : e);
	};
	return i("f16", "f32") ?? i("f32", "f32") ?? (t ? i("f16", "f16") : null);
}
var D = {
	maxComputeInvocationsPerWorkgroup: 256,
	maxComputeWorkgroupSizeX: 256,
	maxComputeWorkgroupSizeY: 256,
	maxComputeWorkgroupSizeZ: 64,
	maxComputeWorkgroupsPerDimension: 65535,
	maxComputeWorkgroupStorageSize: 16384,
	maxStorageBuffersPerShaderStage: 8,
	maxStorageBufferBindingSize: 134217728,
	maxBindGroups: 4,
	maxBufferSize: 268435456
};
async function O(e, t) {
	if (!navigator.gpu) throw Error("WebGPU unavailable: navigator.gpu missing");
	let n = await navigator.gpu.requestAdapter();
	if (!n) throw Error("WebGPU unavailable: no adapter");
	let r = n.features.has("shader-f16"), i = n.info, a = n.features.has("subgroups") && i?.subgroupMinSize === 32 && i?.subgroupMaxSize === 32, o = n.features.has("subgroup-matrix") ? "subgroup-matrix" : n.features.has("chromium-experimental-subgroup-matrix") ? "chromium-experimental-subgroup-matrix" : null, s = a && o ? E(i?.subgroupMatrixConfigs) : null, c = n.features.has("timestamp-query"), l = [];
	e && r && l.push("shader-f16"), a && l.push("subgroups"), o && s && l.push(o), c && l.push("timestamp-query");
	let u = await n.requestDevice({
		requiredFeatures: l,
		...t ? { requiredLimits: D } : {}
	}), d = n.info ?? {}, f = {
		adapter: n,
		device: u,
		hasF16: l.includes("shader-f16"),
		hasSubgroups: l.includes("subgroups"),
		hasTimestamps: l.includes("timestamp-query"),
		subgroupMatrix: o && s ? s : null,
		subgroupMatrixFeature: o && s ? o : null,
		limitsMode: t ? "minimum" : "default",
		adapterInfo: {
			vendor: d.vendor ?? "",
			architecture: d.architecture ?? "",
			device: d.device ?? "",
			description: d.description ?? ""
		},
		failure: null
	};
	return u.addEventListener("uncapturederror", (e) => {
		f.failure ??= `WebGPU error: ${e.error.message}`;
	}), u.lost.then((e) => {
		f.failure ??= `WebGPU device lost (${e.reason}): ${e.message}`;
	}), f;
}
function k(e) {
	if (e.failure) throw Error(e.failure);
}
async function A(e, t, n) {
	k(e);
	let { device: r } = e;
	r.pushErrorScope("validation");
	let i, a;
	try {
		i = t();
	} finally {
		a = r.popErrorScope(), a.catch(() => {});
	}
	let [o, s] = await Promise.allSettled([n(i), a]);
	if (s.status === "rejected") throw s.reason;
	if (s.value) throw Error(`WebGPU validation error: ${s.value.message}`);
	if (k(e), o.status === "rejected") throw o.reason;
	return o.value;
}
function j(e, t) {
	return A(e, t, async (e) => e);
}
//#endregion
//#region src/plan/ir.ts
function M(e, t, n = !1) {
	return e === "add" || e === "rope" || e === "qknorm" ? [0] : [n ? 3 : t - 1];
}
//#endregion
//#region src/plan/layers.ts
function N(e) {
	let t = e.kvHeads ?? e.heads;
	if (!Number.isInteger(t) || t <= 0 || t > e.heads || e.heads % t !== 0) throw Error(`invalid kvHeads ${t} for heads ${e.heads}`);
	return t;
}
function P(e, t, n) {
	let r = e.bind[1];
	if (!r.startsWith("w:")) return e;
	let i = r.slice(2);
	return n?.has(i) ? {
		...e,
		q4: !0,
		bind: [...e.bind, `${r}.scales`]
	} : t?.has(i) ? {
		...e,
		q8: !0,
		bind: [...e.bind, `${r}.scales`]
	} : e;
}
var F = (e, t = "zero") => e === void 0 ? t : `w:${e}`, I = (e, t) => {
	if (e === void 0) throw Error(`layer tensor ${t} missing`);
	return `w:${e}`;
}, L = (e) => Math.ceil(e / 16), R = 65535, ee = (e, t) => Math.min(Math.ceil(e * t / 64), R);
function z(e, t, n, r, i, a) {
	let o = {
		M: t.rows,
		N: n,
		K: r,
		ACT: i
	};
	return P(r % 32 == 0 ? {
		name: e,
		kernel: "mmtile",
		constants: o,
		bind: a,
		dispatch: [Math.ceil(n / 64), "rows32"],
		alts: [
			{
				kernel: "mmvec",
				dispatch: [Math.ceil(n / 4), 1],
				maxRows: 4
			},
			{
				kernel: "mmtile8",
				dispatch: [Math.ceil(n / 32), "rows8"],
				maxRows: 16 * Math.floor(127 / Math.ceil(n / 32))
			},
			{
				kernel: "mmtile16",
				dispatch: [Math.ceil(n / 32), "rows16"],
				maxRows: 32 * Math.floor(95 / Math.ceil(n / 64))
			}
		]
	} : {
		name: e,
		kernel: "matmul",
		constants: o,
		bind: a,
		dispatch: [L(n), "rows16"]
	}, t.q8, t.q4);
}
var B = 134217728, V = (e) => e.headDim % 32 == 0 && e.length % 32 == 0 && e.rows * e.heads * e.length * 4 <= B;
function H(e, t, n, r) {
	let i = {
		L: e.length,
		H: e.heads,
		D: e.headDim
	}, a = {
		H: e.heads,
		D: e.headDim,
		ROWS: e.rows,
		NM: n.nm,
		MOFF: n.moff,
		L: e.length
	}, o = e.heads * Math.ceil(n.nm / 64);
	return [
		{
			name: "relC",
			kernel: "attrel",
			constants: {
				...a,
				PART: 0
			},
			bind: [
				"qkv",
				I(r.posKey, "posKey"),
				"kinfo",
				"relidx",
				"c2p"
			],
			dispatch: [o, "rows32"]
		},
		{
			name: "relP",
			kernel: "attrel",
			constants: {
				...a,
				PART: 1
			},
			bind: [
				"qkv",
				I(r.posQuery, "posQuery"),
				"kinfo",
				"relidx",
				"p2c"
			],
			dispatch: [o, "rows32"]
		},
		{
			name: "attS",
			kernel: "attscore",
			constants: {
				...i,
				SCALE: 1 / t,
				ROWS: e.rows
			},
			bind: [
				"qkv",
				"kinfo",
				"scores"
			],
			dispatch: [e.heads * Math.ceil(e.length / 64), "rows32"]
		},
		{
			name: "attP",
			kernel: "attsoftrel",
			constants: {
				L: e.length,
				H: e.heads,
				NM: n.nm,
				MOFF: n.moff,
				INVSCALE: 1 / t
			},
			bind: [
				"mask",
				"relidx",
				"c2p",
				"p2c",
				"scores"
			],
			dispatch: [e.heads, "rows"]
		},
		{
			name: "attV",
			kernel: "attpv",
			constants: {
				...i,
				ROWS: e.rows
			},
			bind: [
				"scores",
				"qkv",
				"mask",
				"kinfo",
				"ctx"
			],
			dispatch: [e.heads * (e.headDim / 32), "rows32"]
		}
	];
}
function U(e, t, n) {
	let r = N(e), i = r === e.heads ? {} : { KVH: r }, a = e.causal ? { CAUSAL: 1 } : {}, o = {
		L: e.length,
		H: e.heads,
		D: e.headDim,
		...i
	};
	if (e.headDim % 4 == 0 && e.headDim <= 128 && e.length % 32 == 0 && (n > 0 || e.causal || !V(e))) return [{
		name: "attn",
		kernel: "flash2",
		constants: {
			...o,
			SCALE: t,
			WINDOW: n,
			ROWS: e.rows,
			...a
		},
		bind: [
			"qkv",
			"mask",
			"kinfo",
			"ctx"
		],
		dispatch: [e.heads, "rows32"]
	}];
	if (V(e)) return [
		{
			name: "attS",
			kernel: "attscore",
			constants: {
				...o,
				SCALE: t,
				ROWS: e.rows
			},
			bind: [
				"qkv",
				"kinfo",
				"scores"
			],
			dispatch: [e.heads * Math.ceil(e.length / 64), "rows32"]
		},
		{
			name: "attP",
			kernel: "attsoftmax",
			constants: {
				L: e.length,
				H: e.heads,
				WINDOW: n,
				...a
			},
			bind: ["mask", "scores"],
			dispatch: [e.heads, "rows"]
		},
		{
			name: "attV",
			kernel: "attpv",
			constants: {
				...o,
				ROWS: e.rows
			},
			bind: [
				"scores",
				"qkv",
				"mask",
				"kinfo",
				"ctx"
			],
			dispatch: [e.heads * (e.headDim / 32), "rows32"]
		}
	];
	let s = {
		...o,
		SCALE: t,
		WINDOW: n,
		...a
	};
	return e.headDim % 4 == 0 && e.headDim <= 64 && e.length % 32 == 0 ? [{
		name: "attn",
		kernel: "mbflash",
		constants: {
			...s,
			ROWS: e.rows
		},
		bind: [
			"qkv",
			"mask",
			"ctx"
		],
		dispatch: [e.heads, "rows32"]
	}] : [{
		name: "attn",
		kernel: "mbattention",
		constants: s,
		bind: [
			"qkv",
			"mask",
			"ctx"
		],
		dispatch: [e.heads, "rows"]
	}];
}
function W(e, t, n, r) {
	return {
		name: e,
		kernel: "layernorm",
		constants: {
			N: t.hidden,
			MODE: n,
			EPS: t.eps
		},
		bind: r,
		dispatch: ["rows", 1]
	};
}
function G(e, t, n, r, i, a, o, s, c) {
	return t.normKind === "rmsnorm" ? {
		name: e,
		kernel: "rmsnorm",
		constants: {
			N: t.hidden,
			MODE: n,
			EPS: t.eps
		},
		bind: [
			r,
			i,
			a,
			s,
			c
		],
		dispatch: ["rows", 1]
	} : W(e, t, n, [
		r,
		i,
		a,
		o,
		s,
		c
	]);
}
function K(e, t, n) {
	return {
		name: e,
		kernel: "add",
		constants: {
			TOTAL: t.rows * t.hidden,
			N: t.hidden,
			MODE: 0,
			L: t.length
		},
		bind: n,
		dispatch: [ee(t.rows, t.hidden), 1]
	};
}
function te(e, t, n) {
	let r = e.hidden, i = e.intermediate;
	return [
		z("qkv", e, 3 * r, r, 0, [
			"x",
			I(t.qkvW, "qkvW"),
			F(t.qkvB),
			"qkv"
		]),
		...n.standard ? U(e, n.attnScale, 0) : n.rel && V(e) ? H(e, n.attnScale, n.rel, t) : [{
			name: "attn",
			kernel: "attention",
			constants: {
				L: e.length,
				H: e.heads,
				D: e.headDim,
				SCALE: n.attnScale
			},
			bind: [
				"qkv",
				I(t.posKey, "posKey"),
				I(t.posQuery, "posQuery"),
				"relidx",
				"mask",
				"ctx"
			],
			dispatch: [e.heads, "rows"]
		}],
		z("attnOut", e, r, r, 0, [
			"ctx",
			I(t.attnOutW, "attnOutW"),
			F(t.attnOutB),
			"attnOut"
		]),
		W("lnA", e, 2, [
			"x",
			"attnOut",
			I(t.attnNormW, "attnNormW"),
			F(t.attnNormB),
			"mask",
			"tmp"
		]),
		z("ffn1", e, i, r, n.act, [
			"tmp",
			I(t.ffnInW, "ffnInW"),
			F(t.ffnInB),
			"mid"
		]),
		z("ffn2", e, r, i, 0, [
			"mid",
			I(t.ffnOutW, "ffnOutW"),
			F(t.ffnOutB),
			"ffnOut"
		]),
		W("lnF", e, 2, [
			"tmp",
			"ffnOut",
			I(t.ffnNormW, "ffnNormW"),
			F(t.ffnNormB),
			"mask",
			"x"
		])
	];
}
function ne(e, t, n) {
	let r = e.hidden, i = e.intermediate, a = N(e), o = e.heads * e.headDim, s = o + 2 * a * e.headDim, c = [];
	return n.firstNorm && c.push(G("lnA", e, 0, n.stream, "dummy", I(t.attnNormW, "attnNormW"), F(t.attnNormB), "mask", "normed")), c.push(z("qkv", e, s, r, 0, [
		n.firstNorm ? "normed" : n.stream,
		I(t.qkvW, "qkvW"),
		F(t.qkvB),
		"qkv"
	])), e.qkNorm && c.push({
		name: "qknorm",
		kernel: "qknorm",
		constants: {
			H: e.heads,
			...a === e.heads ? {} : { KVH: a },
			D: e.headDim,
			EPS: e.eps
		},
		bind: [
			"qkv",
			I(t.qNormW, "qNormW"),
			I(t.kNormW, "kNormW")
		],
		dispatch: ["rows", e.heads + a]
	}), n.rope && c.push({
		name: "rope",
		kernel: "rope",
		constants: {
			L: e.length,
			H: e.heads,
			D: e.headDim,
			...a === e.heads ? {} : { KVH: a }
		},
		bind: ["qkv", n.ropeTable ?? "cossin"],
		dispatch: ["rows", e.heads + a]
	}), c.push(...U(e, n.attnScale, n.window)), c.push(z("attnOut", e, r, o, 0, [
		"ctx",
		I(t.attnOutW, "attnOutW"),
		F(t.attnOutB),
		"attnOut"
	])), c.push(K("addA", e, [n.stream, "attnOut"])), c.push(G("lnF", e, 0, n.stream, "dummy", I(t.ffnNormW, "ffnNormW"), F(t.ffnNormB), "mask", "normed")), n.ffn.kind === "geglu" || n.ffn.kind === "swiglu" ? (c.push(z("ffnIn", e, 2 * i, r, 0, [
		"normed",
		I(t.ffnInW, "ffnInW"),
		F(t.ffnInB),
		"mid"
	])), c.push({
		name: n.ffn.kind,
		kernel: "geglu",
		constants: n.ffn.kind === "swiglu" ? {
			I: i,
			ACT: 1
		} : { I: i },
		bind: ["mid", "gate"],
		dispatch: ["rows", 1]
	}), c.push(z("ffnOut", e, r, i, 0, [
		"gate",
		I(t.ffnOutW, "ffnOutW"),
		F(t.ffnOutB),
		"ffnOut"
	]))) : (c.push(z("lin1", e, n.ffn.width, r, n.ffn.act, [
		"normed",
		I(t.ffnInW, "ffnInW"),
		F(t.ffnInB),
		"mid"
	])), c.push(z("lin2", e, r, n.ffn.width, 0, [
		"mid",
		I(t.ffnOutW, "ffnOutW"),
		F(t.ffnOutB),
		"ffnOut"
	]))), c.push(K("addF", e, [n.stream, "ffnOut"])), c;
}
//#endregion
//#region src/plan/spec.ts
function re(e, t) {
	let n = 0;
	return Array.from(t, (t) => t === e ? e : e + ++n);
}
var q = {
	embedNormW: "embeddings.LayerNorm.weight",
	embedNormB: "embeddings.LayerNorm.bias",
	layer: (e) => ({
		qkvW: `layers.${e}.qkv.weight`,
		qkvB: `layers.${e}.qkv.bias`,
		posKey: `layers.${e}.pos_key`,
		posQuery: `layers.${e}.pos_query`,
		attnOutW: `layers.${e}.attn_out.weight`,
		attnOutB: `layers.${e}.attn_out.bias`,
		attnNormW: `layers.${e}.attn_ln.weight`,
		attnNormB: `layers.${e}.attn_ln.bias`,
		ffnInW: `layers.${e}.ffn_in.weight`,
		ffnInB: `layers.${e}.ffn_in.bias`,
		ffnOutW: `layers.${e}.ffn_out.weight`,
		ffnOutB: `layers.${e}.ffn_out.bias`,
		ffnNormW: `layers.${e}.ffn_ln.weight`,
		ffnNormB: `layers.${e}.ffn_ln.bias`
	})
}, ie = {
	w: "conv.weight",
	b: "conv.bias",
	normW: "conv.ln.weight",
	normB: "conv.ln.bias"
}, ae = {
	embedNormW: "embeddings.norm.weight",
	finalNormW: "final_norm.weight",
	layer: (e) => ({
		qkvW: `layers.${e}.wqkv.weight`,
		attnOutW: `layers.${e}.attn_out.weight`,
		attnNormW: `layers.${e}.attn_norm.weight`,
		ffnInW: `layers.${e}.mlp_in.weight`,
		ffnOutW: `layers.${e}.mlp_out.weight`,
		ffnNormW: `layers.${e}.mlp_norm.weight`
	})
};
function oe(e) {
	return {
		embedNormW: "embeddings.norm.weight",
		embedNormB: e.norm ? "embeddings.norm.bias" : void 0,
		finalNormW: "final_norm.weight",
		finalNormB: e.norm ? "final_norm.bias" : void 0,
		layer: (t) => ({
			qkvW: `layers.${t}.wqkv.weight`,
			qkvB: e.attention ? `layers.${t}.wqkv.bias` : void 0,
			attnOutW: `layers.${t}.attn_out.weight`,
			attnOutB: e.attention ? `layers.${t}.attn_out.bias` : void 0,
			attnNormW: `layers.${t}.attn_norm.weight`,
			attnNormB: e.norm ? `layers.${t}.attn_norm.bias` : void 0,
			ffnInW: `layers.${t}.mlp_in.weight`,
			ffnInB: e.mlp ? `layers.${t}.mlp_in.bias` : void 0,
			ffnOutW: `layers.${t}.mlp_out.weight`,
			ffnOutB: e.mlp ? `layers.${t}.mlp_out.bias` : void 0,
			ffnNormW: `layers.${t}.mlp_norm.weight`,
			ffnNormB: e.norm ? `layers.${t}.mlp_norm.bias` : void 0
		})
	};
}
var se = {
	...q,
	layer: (e) => {
		let { posKey: t, posQuery: n, ...r } = q.layer(e);
		return r;
	}
};
function ce(e, t) {
	if (e === "bert" || e === "electra" || e === "roberta" || e === "xlm-roberta" || e === "distilbert") return se;
	if (e === "deberta-v2") return t?.conv ? {
		...q,
		conv: ie
	} : q;
	if (e === "modernbert" || e === "neobert" || e === "eurobert" || e === "qwen3") {
		if (!t) return ae;
		let e = oe({
			attention: t.attention.bias,
			mlp: t.ffn.bias,
			norm: t.block.norm.bias
		});
		return t.attention.qkNorm ? {
			...e,
			layer: (t) => ({
				...e.layer(t),
				qNormW: `layers.${t}.q_norm.weight`,
				kNormW: `layers.${t}.k_norm.weight`
			})
		} : e;
	}
	throw Error(`no tensor names for family ${e}`);
}
function le(e, t, n = 16) {
	let r = e.hiddenSize / e.heads, i = {
		eps: e.layerNormEps,
		bias: !0
	};
	return {
		spec: {
			family: "deberta-v2",
			hidden: e.hiddenSize,
			layers: e.layers,
			heads: e.heads,
			headDim: r,
			intermediate: e.intermediateSize,
			vocab: e.vocabSize ?? 0,
			embeddingSize: e.hiddenSize,
			embed: {
				positions: "none",
				positionOffset: 0,
				maxPositions: 0,
				typeVocab: 0,
				norm: i,
				maskMultiply: !0,
				project: !1
			},
			attention: {
				kind: "deberta-relative",
				bias: !0,
				scale: 1 / Math.sqrt(3 * r),
				rel: {
					buckets: e.positionBuckets,
					maxPositions: e.maxRelativePositions,
					types: ["c2p", "p2c"]
				}
			},
			block: {
				order: "post",
				firstNormIdentity: !1,
				finalNorm: !1,
				norm: i
			},
			ffn: {
				kind: "mlp",
				act: "gelu",
				bias: !0
			}
		},
		head: {
			type: "gliner2",
			hidden: Number(t.hiddenSize) || 768,
			temperature: t.temperature,
			markers: n
		}
	};
}
function ue(e) {
	let t = e.hiddenSize / e.heads, n = {
		eps: e.normEps,
		bias: !1
	};
	return {
		spec: {
			family: "modernbert",
			hidden: e.hiddenSize,
			layers: e.layers,
			heads: e.heads,
			headDim: t,
			intermediate: e.intermediate,
			vocab: e.vocab ?? 0,
			embeddingSize: e.hiddenSize,
			embed: {
				positions: "none",
				positionOffset: 0,
				maxPositions: e.maxPos ?? 0,
				typeVocab: 0,
				norm: n,
				maskMultiply: !1,
				project: !1
			},
			attention: {
				kind: "standard",
				bias: !1,
				scale: t ** -.5,
				rope: {
					thetaGlobal: e.ropeTheta,
					thetaLocal: e.ropeTheta
				},
				window: {
					half: e.localAttention,
					globalEvery: e.globalEvery
				}
			},
			block: {
				order: "pre",
				firstNormIdentity: !0,
				finalNorm: !0,
				norm: n
			},
			ffn: {
				kind: "geglu",
				act: "gelu",
				bias: !1
			}
		},
		head: {
			type: "julia",
			layers: e.headLayers,
			ffn: e.headFfn,
			options: e.options
		}
	};
}
//#endregion
//#region src/plan/build.ts
function J(e, t, n, r) {
	let i = e - t, a = n >> 1, o = Math.abs(i), s = i;
	return o > a && (s = (Math.ceil(Math.log(o / a) / Math.log((r - 1) / a) * (a - 1)) + a) * Math.sign(i)), Math.min(Math.max(s + n, 0), 2 * n - 1);
}
function de(e, t, n) {
	let r = new Uint32Array(e * e);
	for (let i = 0; i < e; i += 1) for (let a = 0; a < e; a += 1) r[i * e + a] = J(i, a, t, n);
	return r;
}
function fe(e, t, n) {
	let r = n / 2, i = new Float32Array(e * 2 * n);
	for (let a = 0; a < e; a += 1) for (let e = 0; e < r; e += 1) {
		let r = a * t ** (-(2 * e) / n);
		i[a * 2 * n + e] = Math.cos(r), i[a * 2 * n + n + e] = Math.sin(r);
	}
	return i;
}
function pe(e, t) {
	for (let n of e) for (let e of [...n.captureOps ?? [], ...n.ops]) {
		let r = `${n.prefix}${e.name}`;
		for (let n of e.bind) if (!n.startsWith("w:") && !t.has(n)) throw Error(`plan op ${r}: unknown buffer ${n}`);
		for (let t of M(e.kernel, e.bind.length, !!(e.q8 || e.q4))) {
			let n = e.bind[t];
			if (e.bind.some((e, r) => r !== t && e === n)) throw Error(`plan op ${r}: writable buffer ${n} is bound twice`);
		}
	}
}
var me = {
	relu: 1,
	gelu: 2,
	tanh: 3,
	silu: 4
};
function Y(e) {
	let t = me[e];
	if (t === void 0) throw Error(`activation ${e} has no kernel yet`);
	return t;
}
var he = (e) => {
	switch (e.kernel) {
		case "matmul":
		case "mmtile":
		case "mmtile16":
		case "mmtile8":
		case "mmvec":
		case "layernorm":
		case "rmsnorm":
		case "embln":
		case "pool": return e.constants.N;
		case "geglu": return e.constants.I;
		case "attention":
		case "mbattention":
		case "mbflash":
		case "flash2":
		case "attpv": return e.constants.H * e.constants.D;
		case "gather": return e.constants.D;
		case "im2col": return e.constants.N * e.constants.KS;
		default: return 0;
	}
};
function ge(e, t, n) {
	let { length: r, batch: i, f16: a } = n, o = n.tensorNames ?? ce(e.family, e), s = e.hidden, c = e.embeddingSize, l = (e) => Math.ceil(e * (a ? 2 : 4) / 4) * 4, u = r * i, d = t.type === "classify" || t.type === "token" || t.type === "embed" || t.type === "decision", f = t.type === "julia" ? t.options : d ? 0 : n.markers, p = f * i, m = e.block.norm.eps, h = {
		hidden: s,
		heads: e.heads,
		kvHeads: e.attention.kvHeads,
		headDim: e.headDim,
		intermediate: e.intermediate,
		rows: u,
		length: r,
		eps: m,
		normKind: e.block.norm.kind,
		causal: e.attention.causal,
		qkNorm: e.attention.qkNorm,
		q8: n.q8,
		q4: n.q4
	}, g = (e, t, n, r = s, i = "rows") => ({
		name: e,
		kernel: "layernorm",
		constants: {
			N: r,
			MODE: t,
			EPS: m
		},
		bind: n,
		dispatch: [i, 1]
	}), _ = (e, t, r, i, a, o, s) => P({
		name: e,
		kernel: "matmul",
		constants: {
			M: t,
			N: r,
			K: i,
			ACT: a
		},
		bind: o,
		dispatch: [Math.ceil(r / 16), s]
	}, n.q8, n.q4), v = Math.ceil(p / 16), y = [], b = 0, x = (...e) => e.map((e) => ({
		buffer: e,
		slot: b++
	})), S = e.embed.positions === "absolute", C = !!e.embed.skipNorm && !S && e.embed.typeVocab === 0, w = C ? "emb" : "x";
	if (C) {
		if (e.block.order !== "pre") throw Error("embed.skipNorm requires pre-norm blocks");
	} else if (S || e.embed.typeVocab > 0) {
		let t = `w:${o.embedNormW}`, n = o.embedNormB ? `w:${o.embedNormB}` : "zero", i = e.embed.typeVocab > 0 ? "w:embeddings.type.weight" : "zero", a = e.embed.project ? "embE" : "x", l = [{
			name: "embed",
			kernel: "embln",
			constants: {
				N: c,
				L: r,
				OFFSET: S ? e.embed.positionOffset : 0,
				MAXPOS: S ? e.embed.maxPositions : 1,
				EPS: e.embed.norm.eps,
				MASKMUL: +!!e.embed.maskMultiply,
				POSIDS: e.embed.padId === void 0 ? 0 : 1
			},
			bind: [
				"emb",
				S ? "w:embeddings.position.weight" : "zero",
				i,
				"typeIds",
				t,
				n,
				"mask",
				a
			],
			dispatch: ["rows", 1]
		}];
		e.embed.project && l.push(_("project", u, s, c, 0, [
			"embE",
			"w:embeddings.project.weight",
			"w:embeddings.project.bias",
			"x"
		], "rows16")), y.push({
			name: "embed",
			prefix: "",
			ops: l,
			capture: x("x")
		});
	} else if (e.embed.maskMultiply) {
		let t = `w:${o.embedNormW}`, n = o.embedNormB ? `w:${o.embedNormB}` : "zero", r = (r, i, a) => e.embed.norm.kind === "rmsnorm" ? {
			name: r,
			kernel: "rmsnorm",
			constants: {
				N: c,
				MODE: i,
				EPS: e.embed.norm.eps
			},
			bind: [
				"emb",
				"dummy",
				t,
				"mask",
				a
			],
			dispatch: ["rows", 1]
		} : g(r, i, [
			"emb",
			"dummy",
			t,
			n,
			"mask",
			a
		]);
		y.push({
			name: "embed",
			prefix: "",
			ops: [r("embed", 1, "x")],
			captureOps: [r("embedPlain", 0, "tmp")],
			capture: x("tmp", "x")
		});
	} else {
		let t = `w:${o.embedNormW}`, n = o.embedNormB ? `w:${o.embedNormB}` : "zero", r = e.embed.norm.kind === "rmsnorm" ? {
			name: "embed",
			kernel: "rmsnorm",
			constants: {
				N: c,
				MODE: 0,
				EPS: e.embed.norm.eps
			},
			bind: [
				"emb",
				"dummy",
				t,
				"mask",
				"x"
			],
			dispatch: ["rows", 1]
		} : g("embed", 0, [
			"emb",
			"dummy",
			t,
			n,
			"mask",
			"x"
		]);
		y.push({
			name: "embed",
			prefix: "",
			ops: [r],
			capture: x("x")
		});
	}
	let T = e.conv;
	if (T) {
		if (!o.conv) throw Error("conv without tensor names");
		y.push({
			name: "convIn",
			prefix: "ConvIn.",
			ops: [{
				name: "im2col",
				kernel: "im2col",
				constants: {
					N: s,
					L: r,
					KS: T.kernel
				},
				bind: [
					"x",
					"mask",
					"cols"
				],
				dispatch: ["rows", 1]
			}, _("conv", u, s, T.kernel * s, Y(T.act), [
				"cols",
				`w:${o.conv.w}`,
				`w:${o.conv.b}`,
				"convOut"
			], "rows16")]
		});
	}
	let E = e.attention.kind === "deberta-relative" ? e.attention.rel : void 0, D;
	if (e.attention.kind === "deberta-relative") {
		if (!E) throw Error("deberta-relative attention needs attention.rel");
		let t = Math.sqrt((1 + E.types.length) * (s / e.heads));
		D = () => ({
			scale: t,
			window: 0
		});
	} else {
		let t = e.attention.window, n = e.headDim ** -.5;
		D = (e) => ({
			scale: n,
			window: !t || e % t.globalEvery === 0 ? 0 : t.half
		});
	}
	let O = e.attention.rope, k = !!O && O.thetaGlobal !== O.thetaLocal;
	for (let t = 0; t < e.layers; t += 1) {
		let n = o.layer(t), i = D(t), a;
		if (e.block.order === "post") a = te(h, n, {
			act: Y(e.ffn.act),
			attnScale: i.scale,
			standard: e.attention.kind === "standard",
			rel: E && {
				moff: J(0, r - 1, E.buckets, E.maxPositions),
				nm: J(r - 1, 0, E.buckets, E.maxPositions) - J(0, r - 1, E.buckets, E.maxPositions) + 1
			}
		});
		else {
			let r = e.block.firstNormIdentity && t === 0, o = e.ffn.kind === "geglu" ? { kind: "geglu" } : e.ffn.kind === "swiglu" ? { kind: "swiglu" } : {
				kind: "mlp",
				width: e.intermediate,
				act: Y(e.ffn.act)
			};
			a = ne(h, r ? {
				...n,
				attnNormW: void 0
			} : n, {
				stream: w,
				firstNorm: !r,
				attnScale: i.scale,
				window: i.window,
				rope: !!O,
				ffn: o,
				ropeTable: k ? i.window === 0 ? "cossinG" : "cossinL" : "cossin"
			});
		}
		let c = t === 0 && T;
		y.push({
			name: `layer${t}`,
			prefix: `L${t}.`,
			ops: a,
			skippable: !0,
			...c ? {} : { capture: x(w) }
		}), c && o.conv && y.push({
			name: "conv",
			prefix: "Conv.",
			ops: [{
				name: "add",
				kernel: "add",
				constants: {
					TOTAL: u * s,
					N: s,
					MODE: 0,
					L: r
				},
				bind: ["convOut", "x"],
				dispatch: [ee(u, s), 1]
			}, g("lnConv", 1, [
				"convOut",
				"dummy",
				`w:${o.conv.normW}`,
				`w:${o.conv.normB}`,
				"mask",
				"x"
			])],
			capture: x("x")
		});
	}
	let A = w;
	if (e.block.finalNorm) {
		if (!o.finalNormW) throw Error("finalNorm without a tensor name");
		let t = e.block.norm.kind === "rmsnorm" ? {
			name: "final",
			kernel: "rmsnorm",
			constants: {
				N: s,
				MODE: 0,
				EPS: m
			},
			bind: [
				w,
				"dummy",
				`w:${o.finalNormW}`,
				"mask",
				"tmp"
			],
			dispatch: ["rows", 1]
		} : g("final", 0, [
			w,
			"dummy",
			`w:${o.finalNormW}`,
			o.finalNormB ? `w:${o.finalNormB}` : "zero",
			"mask",
			"tmp"
		]);
		y.push({
			name: "final",
			prefix: "",
			ops: [t],
			capture: x("tmp")
		}), A = "tmp";
	}
	let j, N = [], F = p, I = 1, L = "logits", R = !1;
	if (t.type === "classify" || t.type === "token" || t.type === "embed") {
		let e = t.type === "token", n = e ? u : i, a = e ? "rows16" : Math.ceil(i / 16), o = A, c = s, l = [];
		if (!e) {
			let e = t.pool === "cls" ? "first" : t.pool;
			e === "first" ? (R = !0, l.push({
				name: "gather",
				kernel: "gather",
				constants: {
					K: 1,
					D: s,
					L: r
				},
				bind: [
					"first",
					A,
					"states"
				],
				dispatch: [1, 1]
			})) : l.push({
				name: "pool",
				kernel: "pool",
				constants: {
					L: r,
					N: s,
					MODE: e === "mean" ? 0 : 1
				},
				bind: [
					A,
					"mask",
					"states"
				],
				dispatch: [Math.ceil(s / 64), i]
			}), N.push({
				id: "states",
				elements: i * s,
				final: !1
			}), o = "states";
		}
		if (t.steps.forEach((r, s) => {
			if (r.op === "norm") {
				let a = s === t.steps.length - 1, u = a ? "out" : `hd${s}`;
				l.push({
					name: `step${s}`,
					kernel: "layernorm",
					constants: {
						N: c,
						MODE: 0,
						EPS: r.eps
					},
					bind: [
						o,
						"dummy",
						`w:${r.name}.weight`,
						r.bias ? `w:${r.name}.bias` : "zero",
						"mask",
						u
					],
					dispatch: [e ? "rows" : i, 1]
				}), N.push({
					id: u,
					elements: n * c,
					final: a
				}), o = u;
				return;
			}
			if (r.in !== c) throw Error(`head step ${r.name}: input ${r.in}, previous width ${c}`);
			let u = s === t.steps.length - 1, d = u ? "out" : `hd${s}`;
			l.push(_(`step${s}`, n, r.out, r.in, r.act === "none" ? 0 : Y(r.act), [
				o,
				`w:${r.name}.weight`,
				r.bias ? `w:${r.name}.bias` : "zero",
				d
			], a)), N.push({
				id: d,
				elements: n * r.out,
				final: u
			}), o = d, c = r.out;
		}), !t.steps.length) {
			if (e) throw Error("a token head needs at least one dense step");
			N.find((e) => e.id === "states").final = !0;
		}
		L = o, F = n, I = c, y.push({
			name: "head",
			prefix: "head.",
			ops: l
		});
	} else if (t.type === "decision") {
		let e = [];
		t.pool === "first" ? (R = !0, e.push({
			name: "gather",
			kernel: "gather",
			constants: {
				K: 1,
				D: s,
				L: r
			},
			bind: [
				"first",
				A,
				"states"
			],
			dispatch: [1, 1]
		})) : e.push({
			name: "pool",
			kernel: "pool",
			constants: {
				L: r,
				N: s,
				MODE: 2
			},
			bind: [
				A,
				"mask",
				"states"
			],
			dispatch: [Math.ceil(s / 64), i]
		}), N.push({
			id: "states",
			elements: i * s,
			final: !1
		}), N.push({
			id: "candW",
			elements: t.candidates * s,
			final: !1
		}), N.push({
			id: "out",
			elements: i * t.candidates,
			final: !0
		}), e.push(_("decision", i, t.candidates, s, 0, [
			"states",
			"candW",
			"zero",
			"out"
		], Math.ceil(i / 16))), L = "out", F = i, I = t.candidates, y.push({
			name: "head",
			prefix: "head.",
			ops: e
		});
	} else if (t.type === "gliner2") {
		let e = t.hidden;
		y.push({
			name: "head",
			prefix: "head.",
			ops: [
				{
					name: "gather",
					kernel: "gather",
					constants: {
						K: f,
						D: s,
						L: r
					},
					bind: [
						"packed",
						A,
						"states"
					],
					dispatch: [1, 1]
				},
				_("fc1", p, e, s, 1, [
					"states",
					"w:head.fc1.weight",
					"w:head.fc1.bias",
					"h1"
				], v),
				_("fc2", p, 1, e, 0, [
					"h1",
					"w:head.fc2.weight",
					"w:head.fc2.bias",
					"raw"
				], v),
				{
					name: "maskl",
					kernel: "masklogits",
					constants: {
						K: f,
						TEMP: t.temperature
					},
					bind: [
						"raw",
						"packed",
						"logits"
					],
					dispatch: [1, 1]
				}
			]
		});
	} else {
		if (A !== "tmp") throw Error("julia head expects a final norm");
		y.push({
			name: "typed",
			prefix: "",
			ops: [{
				name: "type",
				kernel: "add",
				constants: {
					TOTAL: u * s,
					N: s,
					MODE: 1,
					L: r
				},
				bind: ["tmp", "typeRow"],
				dispatch: [ee(u, s), 1]
			}],
			capture: x("tmp")
		}), j = {
			table: "w:type_emb.weight",
			dst: "typeRow",
			rowBytes: l(s)
		};
		for (let n = 0; n < t.layers; n += 1) {
			let r = `head.${n}`, i = {
				qkvW: `${r}.in_proj.weight`,
				qkvB: `${r}.in_proj.bias`,
				attnOutW: `${r}.out_proj.weight`,
				attnOutB: `${r}.out_proj.bias`,
				attnNormW: `${r}.norm1.weight`,
				attnNormB: `${r}.norm1.bias`,
				ffnNormW: `${r}.norm2.weight`,
				ffnNormB: `${r}.norm2.bias`,
				ffnInW: `${r}.linear1.weight`,
				ffnInB: `${r}.linear1.bias`,
				ffnOutW: `${r}.linear2.weight`,
				ffnOutB: `${r}.linear2.bias`
			};
			y.push({
				name: `head${n}`,
				prefix: `head${n}.`,
				ops: ne(h, i, {
					stream: "tmp",
					firstNorm: !0,
					attnScale: (s / e.heads) ** -.5,
					window: 0,
					rope: !1,
					ffn: {
						kind: "mlp",
						width: t.ffn,
						act: 1
					}
				}),
				capture: x("tmp")
			});
		}
		y.push({
			name: "scorer",
			prefix: "scorer.",
			ops: [
				{
					name: "gather",
					kernel: "gather",
					constants: {
						K: f,
						D: s,
						L: r
					},
					bind: [
						"packed",
						"tmp",
						"states"
					],
					dispatch: [1, 1]
				},
				g("ln", 0, [
					"states",
					"dummy",
					"w:scorer.norm.weight",
					"w:scorer.norm.bias",
					"mask",
					"kNormed"
				], s, p),
				_("fc1", p, s, s, 2, [
					"kNormed",
					"w:scorer.fc1.weight",
					"w:scorer.fc1.bias",
					"h1"
				], v),
				_("fc2", p, 1, s, 0, [
					"h1",
					"w:scorer.fc2.weight",
					"w:scorer.fc2.bias",
					"raw"
				], v),
				{
					name: "maskl",
					kernel: "masklogits",
					constants: {
						K: f,
						TEMP: 1
					},
					bind: [
						"raw",
						"packed",
						"logits"
					],
					dispatch: [1, 1]
				}
			]
		});
	}
	let z = y.flatMap((e) => [...e.captureOps ?? [], ...e.ops]), B = /* @__PURE__ */ new Map();
	for (let e of z) {
		let t = e.bind[M(e.kernel, e.bind.length, !!(e.q8 || e.q4))[0]], n = he(e);
		n > 0 && B.set(t, Math.max(B.get(t) ?? 0, n));
	}
	let V = /* @__PURE__ */ new Set([
		"states",
		"kNormed",
		"h1",
		"raw"
	]), H = [], U = (e, t, n = "rw", r) => {
		H.push(r ? {
			id: e,
			bytes: t,
			usage: n,
			init: r
		} : {
			id: e,
			bytes: t,
			usage: n
		});
	}, W = (e, t = "rw") => {
		let n = B.get(e);
		n !== void 0 && U(e, l((V.has(e) ? p : u) * n), t);
	};
	U("emb", l(u * c), C ? "rwSrc" : "rw"), e.embed.project && U("embE", l(u * c)), (e.embed.positions === "absolute" || e.embed.typeVocab > 0) && U("typeIds", u * 4);
	for (let e of ["x", "tmp"]) B.has(e) && U(e, l(u * B.get(e)), "rwSrc");
	T && (U("cols", l(u * T.kernel * s)), U("convOut", l(u * s)));
	for (let e of [
		"normed",
		"qkv",
		"ctx",
		"attnOut",
		"mid",
		"gate",
		"ffnOut",
		"states",
		"kNormed",
		"h1",
		"raw"
	]) d && V.has(e) || W(e);
	U("mask", u * 4), z.some((e) => e.bind.includes("kinfo")) && U("kinfo", 8 * i);
	let G = z.filter((e) => e.kernel === "attscore");
	for (let e of ["c2p", "p2c"]) {
		let t = z.filter((t) => t.kernel === "attrel" && t.bind[4] === e);
		t.length && U(e, Math.max(...t.map((e) => e.constants.ROWS * e.constants.H * e.constants.NM * 4)));
	}
	if (G.length && U("scores", Math.max(...G.map((e) => e.constants.ROWS * e.constants.H * e.constants.L * 4))), z.some((e) => e.bind.includes("dummy")) && U("dummy", 4, "storage"), d) {
		for (let e of N) U(e.id, l(e.elements), e.final ? "logits" : "rw");
		R && U("first", 3 * i * 4, "rw", new Uint32Array(3 * i));
	} else U("packed", 3 * p * 4), U("logits", p * 4, "logits");
	if (E) {
		let e = de(r, E.buckets, E.maxPositions);
		U("relidx", e.byteLength, "rw", e);
	}
	if (O && !k) {
		let t = fe(r, O.thetaGlobal, e.headDim);
		U("cossin", t.byteLength, "rw", t);
	} else if (O) {
		let t = fe(r, O.thetaGlobal, e.headDim), n = fe(r, O.thetaLocal, e.headDim);
		U("cossinG", t.byteLength, "rw", t), U("cossinL", n.byteLength, "rw", n);
	}
	j && U("typeRow", l(i * s));
	let K = z.filter((e) => e.bind.includes("zero"));
	if (K.length) {
		let e = Math.max(...K.map((e) => e.constants.N));
		U("zero", l(e), "rw", new Uint8Array(l(e)));
	}
	return pe(y, new Set(H.map((e) => e.id))), {
		f16: a,
		length: r,
		batch: i,
		markers: f,
		embeddingSize: c,
		buffers: H,
		segments: y,
		inputs: d ? {
			embeddings: "emb",
			mask: "mask",
			...e.embed.positions === "absolute" || e.embed.typeVocab > 0 ? { typeIds: "typeIds" } : {},
			...t.type === "decision" ? { candidates: "candW" } : {}
		} : {
			embeddings: "emb",
			mask: "mask",
			markers: "packed"
		},
		rowSelect: j,
		output: d ? {
			buffer: L,
			bytes: l(F * I),
			dtype: "storage",
			rows: F,
			cols: I
		} : {
			buffer: "logits",
			bytes: p * 4,
			dtype: "f32",
			rows: p,
			cols: 1
		},
		captureSlots: b,
		captureSlotBytes: r * s * 4
	};
}
//#endregion
//#region src/errors.ts
var X = class extends Error {
	constructor(e) {
		super(e), this.name = "BucketOverflowError";
	}
};
//#endregion
//#region src/tasks.ts
function Z(e, t) {
	let n = 0;
	for (let t = 0; t < e.length; t += 1) Number.isFinite(e[t]) || (n += 1);
	if (n) throw Error(`${t}: ${n} of ${e.length} values are not finite`);
}
function Q(e) {
	let t = new Float32Array(e.length), n = -Infinity;
	for (let t = 0; t < e.length; t += 1) n = Math.max(n, e[t]);
	let r = 0;
	for (let i = 0; i < e.length; i += 1) t[i] = Math.exp(e[i] - n), r += t[i];
	for (let e = 0; e < t.length; e += 1) t[e] /= r;
	return t;
}
function _e(e) {
	let t = 0;
	for (let n = 0; n < e.length; n += 1) t += e[n] * e[n];
	let n = Math.max(Math.sqrt(t), 1e-12), r = new Float32Array(e.length);
	for (let t = 0; t < e.length; t += 1) r[t] = e[t] / n;
	return r;
}
function ve(e, t) {
	let n = Array.from({ length: t }, (e, t) => `LABEL_${t}`);
	for (let [r, i] of Object.entries(e ?? {})) {
		let e = Number(r);
		if (!Number.isInteger(e) || String(e) !== r || e < 0 || e >= t) throw Error(`label id '${r}' is not an integer from 0 to ${t - 1}`);
		n[e] = i;
	}
	return n;
}
function $(e, t) {
	if (!Number.isInteger(t) || t <= 0) throw Error(`argmaxRows needs a positive integer column count, got ${t}`);
	let n = Math.floor(e.length / t), r = [];
	for (let i = 0; i < n; i += 1) {
		let n = 0;
		for (let r = 1; r < t; r += 1) e[i * t + r] > e[i * t + n] && (n = r);
		r.push(n);
	}
	return r;
}
function ye(e) {
	return e.startsWith("B-") ? {
		begin: !0,
		tag: e.slice(2)
	} : e.startsWith("I-") ? {
		begin: !1,
		tag: e.slice(2)
	} : {
		begin: !1,
		tag: e
	};
}
function be(e, t, n, r, i = ["O"]) {
	let a = t.length, o = [], s = $(e, a);
	for (let i = 0; i < s.length; i += 1) r[i] || o.push({
		label: t[s[i]],
		score: e[i * a + s[i]],
		start: n[i][0],
		end: n[i][1]
	});
	let c = [], l = [], u = () => {
		if (!l.length) return;
		let e = l[0].label, t = e.indexOf("-"), n = 0;
		for (let e of l) n += e.score;
		c.push({
			group: t < 0 ? e : e.slice(t + 1),
			score: n / l.length,
			start: l[0].start,
			end: l[l.length - 1].end
		});
	};
	for (let e of o) {
		if (l.length) {
			let t = ye(e.label), n = ye(l[l.length - 1].label);
			(t.tag !== n.tag || t.begin) && (u(), l = []);
		}
		l.push(e);
	}
	return u(), c.filter((e) => !i.includes(e.group));
}
function xe(e, t, n) {
	let r = new Float32Array(e.length), i = /* @__PURE__ */ new Map();
	for (let r = 0; r < e.length; r += 1) {
		if (n[r] <= .5) continue;
		let e = t[r];
		i.has(e) || i.set(e, []), i.get(e).push(r);
	}
	for (let t of i.values()) {
		let n = -Infinity;
		for (let r of t) n = Math.max(n, e[r]);
		let i = 0;
		for (let r of t) i += Math.exp(e[r] - n);
		for (let a of t) r[a] = Math.exp(e[a] - n) / i;
	}
	return r;
}
//#endregion
//#region src/encoder.ts
var Se = 16, Ce = [128, 512], we = 8, Te = () => import("./tokenizer.js");
async function Ee(e) {
	let t, n;
	try {
		let [r, i] = await Promise.all([Te(), fetch(e)]);
		if (n = r.JsonTokenizer, !i.ok) throw Error(`fetch ${e}: ${i.status}`);
		t = await i.arrayBuffer();
	} catch (e) {
		return {
			bytes: 0,
			error: String(e instanceof Error ? e.message : e)
		};
	}
	try {
		return {
			bytes: t.byteLength,
			tokenizer: await n.fromBytes(new Uint8Array(t))
		};
	} catch (e) {
		return {
			bytes: t.byteLength,
			error: String(e instanceof Error ? e.message : e)
		};
	}
}
var De = class e {
	backend;
	words;
	spec;
	head;
	task;
	precision;
	activations;
	plans = /* @__PURE__ */ new Map();
	batchPlans = /* @__PURE__ */ new Map();
	batchFit = /* @__PURE__ */ new Map();
	queue = Promise.resolve();
	downloadBytes = 0;
	loadTiming = {};
	tokenizer = null;
	tokenizerError = null;
	precisionNote;
	wordsMode = "full";
	recommendedPrecision;
	quantScheme;
	q8Names;
	q4Names;
	decisionPlans = /* @__PURE__ */ new Map();
	labels = [];
	textMaxLength = 0;
	constructor(e, t, n, r, i, a, o) {
		this.backend = e, this.words = t, this.spec = n, this.head = r, this.task = i, this.precision = a, this.activations = o;
	}
	static async load(t, n = {}) {
		let r = t.backend === "wasm";
		if (r && t.precision === "f16") throw Error("the WASM path runs the f32 manifest");
		r || h().catch(() => void 0);
		let i = t.precision !== "f32", a = performance.now(), o = r ? p(t.manifestUrl) : t.manifestUrl, s = l(o), c = r ? void 0 : await O(i, t.limits !== "default"), d = await s, f = await u(o, r ? t.precision ?? "auto" : t.precision, d), m = f.manifest, _ = f.url, v = performance.now() - a;
		if (m.format !== "kleinhirn-weights-2" || !m.spec) throw Error(`EncoderModel needs kleinhirn-weights-2, manifest is ${m.format}`);
		let y = m.quant?.scheme === "q4-g32" ? "q4" : m.quant ? "q8" : m.words?.dtype ?? m.tensors[0]?.dtype ?? "f32", b = y === "q4" || y === "q8";
		if (c && y === "f16" && !c.hasF16) throw Error("f16 manifest but adapter lacks shader-f16; use the f32 manifest");
		if (r && y !== "f32" && !b) throw Error(`the WASM path needs an f32, q8 or q4 manifest, ${_} holds ${y}`);
		if (t.precision && t.precision !== "auto" && t.precision !== y) throw Error(`precision ${t.precision} requested but manifest is ${y}`);
		let x = b ? t.f16Activations !== !1 && c?.hasF16 ? "f16" : "f32" : y, S = _.slice(0, _.lastIndexOf("/") + 1), C = m.tokenizer ? Ee(S + m.tokenizer) : void 0, w = await g(_, m, c, n.wasmTransport, {
			build: t.wasmBuild,
			threads: t.threads,
			split: t.wasmSplit,
			batchPlans: t.wasmBatchPlans,
			q8: t.wasmQ8
		}, t.words, b && x === "f32", y !== "q4" && t.webgpuQ8 !== "int8"), { backend: T, words: E } = w, D = m.spec, k = new e(T, E, D, m.head, m.task ?? "", y, x);
		y === "q8" ? (k.q8Names = new Set(m.tensors.filter((e) => e.dtype === "q8").map((e) => e.name)), k.quantScheme = m.quant?.scheme) : y === "q4" && (k.q4Names = new Set(m.tensors.filter((e) => e.dtype === "q4").map((e) => e.name)), k.quantScheme = m.quant?.scheme), k.precisionNote = f.note, k.wordsMode = t.words ?? "full", k.recommendedPrecision = d.recommendedPrecision;
		let A = await C;
		A?.error === void 0 ? A && (k.tokenizer = A.tokenizer) : k.tokenizerError = A.error;
		let j = k.head;
		k.labels = j.type === "classify" || j.type === "token" ? ve(m.labels, j.classes) : Object.entries(m.labels ?? {}).sort((e, t) => Number(e[0]) - Number(t[0])).map(([, e]) => e);
		let M = m.sentenceTransformers, N = Math.max(...t.buckets ?? Ce);
		k.textMaxLength = t.maxLength ?? Math.min(m.maxLength ?? Math.min(D.embed.maxPositions - D.embed.positionOffset, M?.maxSeqLength ?? Infinity), N), k.downloadBytes = w.downloadBytes + (A?.bytes ?? 0), k.loadTiming = {
			...w.timing,
			manifestMs: v,
			planMs: 0
		};
		let P = performance.now();
		return await T.prepare(() => {
			for (let e of t.buckets ?? Ce) {
				let t = k.planFor(e, 1);
				T.check(t), k.plans.set(e, T.runner(t));
			}
		}), k.loadTiming.planMs = performance.now() - P, k;
	}
	planFor(e, t, n) {
		return ge(this.spec, n ?? this.head, {
			length: e,
			batch: t,
			markers: 0,
			f16: this.activations === "f16",
			q8: this.q8Names,
			q4: this.q4Names
		});
	}
	makePlan(e, t) {
		return this.backend.runner(this.planFor(e, t));
	}
	pickBucket(e) {
		let t = [...this.plans.values()].filter((t) => e <= t.length).sort((e, t) => e.length - t.length);
		if (!t.length) throw new X(`seqLen ${e} exceeds the loaded buckets`);
		return t[0];
	}
	enqueue(e) {
		let t = this.queue.then(e);
		return this.queue = t.catch(() => {}), t;
	}
	wordRows(e, t) {
		let n = this.spec.embeddingSize, r = this.words.alloc(t * e.length * n);
		for (let [i, a] of e.entries()) for (let e = 0; e < a.inputIds.length; e += 1) this.words.copyRow(a.inputIds[e], r, (i * t + e) * n);
		return r;
	}
	maskAndTypes(e, t) {
		let n = new Float32Array(t * e.length), r = new Uint32Array(t * e.length);
		for (let [i, a] of e.entries()) {
			if (n.fill(1, i * t, i * t + a.inputIds.length), a.typeIds && this.spec.embed.typeVocab > 0) for (let e = 0; e < a.inputIds.length; e += 1) {
				let n = a.typeIds[e] ?? 0;
				if (!Number.isInteger(n) || n < 0 || n >= this.spec.embed.typeVocab) throw Error(`token type ${n} is not an integer inside the ${this.spec.embed.typeVocab} type rows`);
				r[i * t + e] = n;
			}
			let { padId: e, maxPositions: o } = this.spec.embed;
			if (e !== void 0) {
				let n = re(e, a.inputIds);
				for (let a = 0; a < t; a += 1) {
					let s = a < n.length ? n[a] : e;
					if (s >= o || s > 65535) throw Error(`position row ${s} of id ${a} is outside the ${o} position rows`);
					r[i * t + a] |= s << 16;
				}
			}
		}
		return {
			mask: n,
			typeIds: r
		};
	}
	get cols() {
		let e = this.head;
		if (e.type === "classify" || e.type === "token") return e.classes;
		if (e.type === "decision") return e.candidates;
		if (e.type === "embed") {
			let t = this.spec.hidden;
			for (let n of e.steps) n.op === "dense" && (t = n.out);
			return t;
		}
		throw Error(`head ${e.type} is not an encoder head`);
	}
	shape(e, t, n, r) {
		let i = this.cols;
		if (this.head.type === "token") {
			let a = t * r.length * i;
			return {
				data: e.slice(a, a + n * i),
				rows: n,
				cols: i,
				seqLen: n
			};
		}
		return {
			data: e.slice(t * i, (t + 1) * i),
			rows: 1,
			cols: i,
			seqLen: n
		};
	}
	checkPositions(e) {
		let { maxPositions: t, positionOffset: n } = this.spec.embed;
		if (e > t - n) throw Error(`input of ${e} tokens exceeds the ${t} position rows minus offset ${n} (${t - n} tokens)`);
	}
	async runIds(e, t = {}) {
		let n = e.inputIds.length;
		if (n === 0) throw Error("empty input");
		this.checkPositions(n);
		let r = t.bucket === void 0 ? this.pickBucket(n) : this.plans.get(t.bucket);
		if (!r) throw Error(`bucket ${t.bucket} not loaded`);
		if (n > r.length) throw new X(`seqLen ${n} exceeds bucket ${r.length}`);
		t.capture && r.assertCapturable();
		let i = a(this.words, [e]);
		return i && await i, this.enqueue(() => this.backend.call(() => {
			let { mask: i, typeIds: a } = this.maskAndTypes([e], r.length);
			r.upload({
				embeddings: this.wordRows([e], r.length),
				mask: i,
				typeIds: a
			}), r.run(n, !!t.capture);
		}, async () => {
			let e = await r.readOutput(), i = this.shape(e, 0, n, r);
			return Z(i.data, "engine output"), t.capture && (i.capture = await r.readCapture(), i.captureSlotElements = r.length * this.spec.hidden), i;
		}));
	}
	async decideIds(e, t, n = {}) {
		if (this.head.type !== "decision") throw Error(`decideIds requires a decision head, this model has ${this.head.type}`);
		let r = e.length;
		if (r === 0) throw Error("empty input");
		if (t.length === 0) throw Error("empty candidate list");
		this.checkPositions(r);
		let i = performance.now(), o = n.bucket === void 0 ? this.pickBucket(r) : this.plans.get(n.bucket);
		if (!o) throw Error(`bucket ${n.bucket} not loaded`);
		let s = t.length, c = s <= this.head.candidates ? this.head.candidates : s, l = o;
		if (c !== this.head.candidates) {
			let e = `${o.length}:${c}`, t = this.decisionPlans.get(e);
			if (!t) {
				let n = this.planFor(o.length, 1, {
					...this.head,
					candidates: c
				});
				this.backend.check(n), t = this.backend.runner(n), this.decisionPlans.set(e, t);
			}
			l = t;
		}
		let u = a(this.words, [{ inputIds: e }, { inputIds: t }]);
		u && await u;
		let d = performance.now(), f = { inputIds: e }, p = await this.enqueue(() => this.backend.call(() => {
			let { mask: e, typeIds: n } = this.maskAndTypes([f], l.length), i = this.spec.embeddingSize, a = this.activations === "f16" ? new Uint16Array(c * i) : new Float32Array(c * i);
			for (let e = 0; e < s; e += 1) this.words.copyRow(t[e], a, e * i);
			l.upload({
				embeddings: this.wordRows([f], l.length),
				mask: e,
				typeIds: n,
				candidates: a
			}), l.run(r, !1);
		}, async () => {
			let e = (await l.readOutput()).slice(0, s);
			return Z(e, "decision logits"), e;
		})), m = performance.now() - d, h = new Float32Array(Q(p)), g = 0;
		for (let e = 1; e < h.length; e += 1) h[e] > h[g] && (g = e);
		return {
			logits: p,
			probs: h,
			best: g,
			timing: {
				runMs: m,
				totalMs: performance.now() - i
			}
		};
	}
	async decide(e, t, n = {}) {
		let r = this.requireTokenizer().encode(e, null, { maxLength: this.textMaxLength });
		return this.decideIds(r.ids, t, n);
	}
	batchPlan(e, t) {
		let n = `${e}:${t}`, r = this.batchFit.get(n);
		if (r === 1) return;
		let i = this.batchPlans.get(`${e}:${r ?? t}`);
		if (i) return i;
		let a = r === void 0 ? this.backend.fitBatch((t) => this.planFor(e, t), t) : this.planFor(e, r);
		if (this.batchFit.set(n, a ? a.batch : 1), !a) return;
		if (this.batchPlans.size >= we) {
			let e = this.batchPlans.keys().next().value;
			this.batchPlans.get(e)?.destroy(), this.batchPlans.delete(e);
		}
		let o = this.backend.runner(a);
		return this.batchPlans.set(`${e}:${a.batch}`, o), o;
	}
	async runChunk(e, t) {
		let n = Math.max(...e.map((e) => e.inputIds.length));
		if (n === 0) throw Error("empty input");
		this.checkPositions(n);
		let r = t === void 0 ? this.pickBucket(n) : this.plans.get(t);
		if (!r) throw Error(`bucket ${t} not loaded`);
		if (n > r.length) throw new X(`batch exceeds bucket ${r.length}`);
		let i = y(e.length), o = Math.min(r.length, C(n)), s = a(this.words, e);
		return s && await s, this.enqueue(async () => {
			let t = [], n;
			for (; t.length < e.length;) {
				let a = await this.backend.call(() => {
					n ??= (i === 1 ? void 0 : this.batchPlan(o, i)) ?? r;
					let a = e.slice(t.length, t.length + n.batch);
					return this.submitPiece(a, n), {
						rows: a,
						plan: n
					};
				}, (e) => this.readPiece(e.rows, e.plan));
				t.push(...a);
			}
			return t;
		});
	}
	submitPiece(e, t) {
		let n = [...e, ...Array.from({ length: t.batch - e.length }, () => ({ inputIds: [] }))], r = t.batch === 1 ? Math.max(...e.map((e) => e.inputIds.length)) : t.length * t.batch, { mask: i, typeIds: a } = this.maskAndTypes(n, t.length);
		t.upload({
			embeddings: this.wordRows(n, t.length),
			mask: i,
			typeIds: a
		}), t.run(r);
	}
	async readPiece(e, t) {
		let n = await t.readOutput();
		return e.map((e, r) => {
			let i = this.shape(n, r, e.inputIds.length, t);
			return Z(i.data, "engine output"), i;
		});
	}
	async runIdsBatch(e, t = {}) {
		for (let [t, n] of e.entries()) if (n.inputIds.length === 0) throw Error(`empty input (input ${t})`);
		let n = e.map((e, t) => t).sort((t, n) => e[t].inputIds.length - e[n].inputIds.length || t - n), r = Array(e.length);
		for (let i = 0; i < n.length; i += v) {
			let a = n.slice(i, i + v), o = await this.runChunk(a.map((t) => e[t]), t.bucket);
			a.forEach((e, t) => {
				r[e] = o[t];
			});
		}
		return r;
	}
	requireTokenizer() {
		if (this.tokenizerError) throw Error(`text input unavailable: ${this.tokenizerError}`);
		if (!this.tokenizer) throw Error("this model has no tokenizer.json in its manifest");
		return this.tokenizer;
	}
	textInput(e, t, n = "longest_first") {
		let r = this.requireTokenizer().encode(e, t, {
			maxLength: this.textMaxLength,
			truncation: n
		});
		return {
			inputIds: r.ids,
			typeIds: r.typeIds
		};
	}
	requireHead(...e) {
		if (!e.includes(this.head.type)) throw Error(`needs a ${e.join(" or ")} head, this model has ${this.head.type}`);
	}
	async classify(e, t) {
		this.requireHead("classify");
		let n = (await this.runIds(this.textInput(e, t ?? null))).data, r = this.head, i = r.problem ?? (r.classes === 1 ? "regression" : "single");
		if (i === "regression") {
			let e = $(n, n.length)[0];
			return {
				label: this.labels[e] ?? String(e),
				index: e,
				score: n[e],
				scores: n,
				logits: n
			};
		}
		let a;
		a = i === "multi" ? Float32Array.from(n, (e) => 1 / (1 + Math.exp(-e))) : Q(n);
		let o = $(i === "multi" ? n : a, a.length)[0];
		return {
			label: this.labels[o] ?? String(o),
			index: o,
			score: a[o],
			scores: a,
			logits: n
		};
	}
	async zeroShot(e, t, n = {}) {
		this.requireHead("classify");
		let r = this.labels.findIndex((e) => e.toLowerCase().startsWith("entail"));
		if (r < 0) throw Error(`no entailment label in [${this.labels.join(", ")}]`);
		if (!t.length) throw Error("zeroShot needs at least one label");
		let i = n.template ?? "This example is {}.", a = await this.runIdsBatch(t.map((t) => this.textInput(e, i.replace("{}", () => t), "only_first"))), o = Float32Array.from(a, (e) => e.data[r]), s = Q(o), c = $(s, s.length)[0];
		return {
			label: t[c],
			index: c,
			score: s[c],
			scores: s,
			logits: o
		};
	}
	async rerank(e, t) {
		if (this.requireHead("classify"), this.cols !== 1) throw Error(`rerank needs a one-logit head, this model has ${this.cols}`);
		let n = [];
		for (let r = 0; r < t.length; r += Se) {
			let i = await this.runIdsBatch(t.slice(r, r + Se).map((t) => this.textInput(e, t)));
			for (let e of i) n.push(e.data[0]);
		}
		return {
			scores: n,
			order: n.map((e, t) => t).sort((e, t) => n[t] - n[e] || e - t)
		};
	}
	async embed(e, t = {}) {
		this.requireHead("embed");
		let n = t.prompt ?? "", r = await this.runIdsBatch(e.map((e) => this.textInput(n + e, null))), i = this.head.normalize === !0;
		return r.map((e) => i ? _e(e.data) : e.data);
	}
	async tokenClassify(e) {
		this.requireHead("token");
		let t = this.requireTokenizer().encode(e, null, { maxLength: this.textMaxLength }), n = await this.runIds({
			inputIds: t.ids,
			typeIds: t.typeIds
		}), r = n.cols, i = new Float32Array(n.rows * r);
		for (let e = 0; e < n.rows; e += 1) i.set(Q(n.data.subarray(e * r, (e + 1) * r)), e * r);
		return be(i, this.labels, t.offsets, t.specialTokensMask).map((t) => ({
			...t,
			text: e.slice(t.start, t.end)
		}));
	}
	liveGpuBytes() {
		let e = this.backend.weightBytes;
		for (let t of this.plans.values()) e += t.bytes;
		for (let t of this.batchPlans.values()) e += t.bytes;
		return e;
	}
	info() {
		return {
			precision: this.precision,
			activations: this.activations,
			...this.quantScheme ? { quant: this.quantScheme } : {},
			...this.recommendedPrecision ? { recommendedPrecision: this.recommendedPrecision } : {},
			...this.precisionNote ? { precisionNote: this.precisionNote } : {},
			buildId: "mxuq2aki",
			...this.backend.info(),
			family: this.spec.family,
			task: this.task,
			buckets: [...this.plans.keys()].sort((e, t) => e - t),
			textMaxLength: this.textMaxLength,
			hasTokenizer: this.tokenizer !== null,
			words: r(this.words, this.wordsMode),
			batchSizes: [..._],
			gpuBytes: this.backend.kind === "webgpu" ? this.liveGpuBytes() : null,
			downloadBytes: this.downloadBytes,
			loadTiming: this.loadTiming
		};
	}
	dispose() {
		this.backend.dispose();
	}
}, Oe = () => import("./gliner-hDrr6HVB.js"), ke = () => import("./julia-CCiUxAdE.js"), Ae = { load: async (e, t) => (e.backend !== "wasm" && h().catch(() => void 0), (await Oe()).Kleinhirn.load(e, t)) };
async function je(e) {
	let t = e.backend ?? "auto", n = await l(e.manifestUrl), r = async (e) => Ne(n) ? (await ke()).JuliaEngine.load(e, n) : Pe(n) ? De.load(Me(e)) : Ae.load(e), i = {
		...e,
		backend: "wasm",
		precision: "f32"
	};
	if (t === "wasm") return r(i);
	if (t === "webgpu") return r(e);
	if (typeof navigator < "u" && navigator.gpu) try {
		return await r({
			...e,
			backend: "webgpu"
		});
	} catch {}
	return r(i);
}
function Me(e) {
	return {
		manifestUrl: e.manifestUrl,
		limits: e.limits,
		precision: e.precision,
		backend: e.backend === "wasm" ? "wasm" : "webgpu",
		buckets: e.buckets?.map((e) => typeof e == "number" ? e : e.length)
	};
}
function Ne(e) {
	return e.encoder?.arch === "modernbert-julia";
}
function Pe(e) {
	return e.format === "kleinhirn-weights-2";
}
//#endregion
export { X as BucketOverflowError, l as C, r as D, a as E, De as EncoderModel, Ae as Kleinhirn, h as S, o as T, y as _, z as a, p as b, O as c, _ as d, b as f, S as g, xe as groupSoftmax, T as h, ue as i, A as l, je as loadEngine, C as m, ge as n, M as o, v as p, le as r, D as s, Z as t, j as u, x as v, f as w, g as x, w as y };
