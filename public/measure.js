/* Pure measurement functions shared by disparity and object analysis. */
export function median(values) {
  if (!values.length) return null
  const sorted = Float32Array.from(values).sort()
  const mid = Math.floor(sorted.length / 2)
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
}

export function triangulate(raw, calibration) {
  const disparity = new Float32Array(raw.length).fill(NaN)
  for (let i = 0; i < raw.length; i++) {
    if (raw[i] >= 0) disparity[i] = raw[i] / 16
  }
  return triangulateDisparity(disparity, calibration)
}

export function triangulateDisparity(disparity, calibration) {
  const depth = new Float32Array(disparity.length).fill(NaN)
  const valid = []
  let matched = 0

  for (let i = 0; i < disparity.length; i++) {
    const shift = disparity[i]
    if (!Number.isFinite(shift) || shift < 0) continue
    matched++
    const denominator = shift + (calibration?.offset ?? 0)
    if (denominator <= 0) continue
    const z = calibration ? calibration.fx * calibration.baseline / denominator : 1 / denominator
    depth[i] = z
    valid.push(z)
  }

  const reference = median(valid)
  if (!calibration && reference) {
    for (let i = 0; i < depth.length; i++) depth[i] /= reference
  }
  return { disparity, depth, coverage: matched / disparity.length, depthCoverage: valid.length / disparity.length, reference }
}

export function surfaceRange(z, x, y, calibration) {
  return calibration
    ? z * Math.hypot((x - calibration.cx) / calibration.fx, (y - calibration.cy) / calibration.fy, 1)
    : z
}


