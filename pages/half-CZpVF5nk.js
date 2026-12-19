//#region src/half.ts
function e(e) {
	let t = e & 32768 ? -1 : 1, n = e >> 10 & 31, r = e & 1023;
	return n === 0 ? t * r * 2 ** -24 : n === 31 ? r === 0 ? t * Infinity : NaN : t * (1 + r / 1024) * 2 ** (n - 15);
}
function t(t, n = !0) {
	let r = new Float32Array(t.length), i = globalThis.Float16Array;
	if (n && i) {
		let e = new i(t.buffer, t.byteOffset, t.length);
		for (let n = 0; n < t.length; n += 1) r[n] = e[n];
		return r;
	}
	for (let n = 0; n < t.length; n += 1) r[n] = e(t[n]);
	return r;
}
//#endregion
export { t };
