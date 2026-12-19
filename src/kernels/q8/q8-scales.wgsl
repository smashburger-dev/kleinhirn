@group(0) @binding(4) var<storage, read> ws: array<u32>;
// four int8 of a word, lane j = byte j (k offset j); shifts instead of unpack4xI8
fn q8x4(x: u32) -> vec4<f32> {
  return vec4<f32>(vec4<i32>(bitcast<i32>(x << 24u), bitcast<i32>(x << 16u), bitcast<i32>(x << 8u), bitcast<i32>(x)) >> vec4<u32>(24u));
}
fn q8b(x: u32, j: u32) -> f32 {
  return f32(bitcast<i32>(x << (24u - 8u * j)) >> 24u);
}
// scale i: two f16 per word, low half first
fn q8s(i: u32) -> f32 {
  return f32(unpack2x16float(ws[i >> 1u])[i & 1u]);
}
