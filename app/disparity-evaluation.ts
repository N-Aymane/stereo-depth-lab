export function evaluateDisparity(estimate: Float32Array, truth: Float32Array) {
  if (estimate.length !== truth.length) throw new Error("Disparity maps must have matching dimensions.")
  const error = new Float32Array(truth.length).fill(NaN)
  let reference = 0, matched = 0, sum = 0, squares = 0, bad = 0
  for (let i = 0; i < truth.length; i++) {
    if (!Number.isFinite(truth[i]) || truth[i] < 0) continue
    reference++
    if (!Number.isFinite(estimate[i]) || estimate[i] < 0) {
      bad++
      continue
    }
    const delta = Math.abs(estimate[i] - truth[i])
    error[i] = delta
    matched++
    sum += delta
    squares += delta * delta
    if (delta > 3) bad++
  }
  return {
    error, matched, reference,
    mae: matched ? sum / matched : null,
    rmse: matched ? Math.sqrt(squares / matched) : null,
    bad3: reference ? bad / reference : null,
    coverage: reference ? matched / reference : null,
  }
}

