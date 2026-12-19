for (var wi = lane; wi < K8; wi += 32u) {
  let word = w[n * K8 + wi];
  let sm = q4sm(n * G + (wi >> 2u));
  let w0 = vec4<f32>(q4dec(word, 0u, sm));
  let w1 = vec4<f32>(q4dec(word, 1u, sm));
  let k0 = wi * 2u;
  for (var r = 0u; r < M; r += 1u) {
    acc[r] += dot(vec4<f32>(a[r * K4 + k0]), w0) + dot(vec4<f32>(a[r * K4 + k0 + 1u]), w1);
  }
}
