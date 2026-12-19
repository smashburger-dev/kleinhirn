@group(0) @binding(4) var<storage, read> ws: array<u32>;
// scale (low 16 bits) and min (high 16 bits) packed as two f16 values per u32.
fn q4sm(i: u32) -> vec2<f32> {
  return unpack2x16float(ws[i]);
}
// Extract unsigned 4-bit nibble j (0..7) from a packed u32 word.
fn q4n(x: u32, j: u32) -> f32 {
  return f32((x >> (4u * j)) & 15u);
}
