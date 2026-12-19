// int8 to f32: f32(q) * f32(s), as in R5 stage 2.
fn q8dec(x: u32, s: f32) -> vec4<f32> {
  return q8x4(x) * s;
}
