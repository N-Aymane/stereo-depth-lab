import type { Calibration } from "./data"

export function evaluateDisparity(estimate: Float32Array, truth: Float32Array, referenceMask?: Uint8Array, calibration?: Calibration) {
  if (estimate.length !== truth.length || (referenceMask && referenceMask.length !== truth.length)) {
    throw new Error("Disparity maps must have matching dimensions.")
  }
  const error = new Float32Array(truth.length).fill(NaN)
  let reference = 0, matched = 0, sum = 0, squares = 0, bad = 0
  let depthCount = 0, depthSum = 0, depthSquares = 0
  for (let i = 0; i < truth.length; i++) {
    if ((referenceMask && !referenceMask[i]) || !Number.isFinite(truth[i]) || truth[i] < 0) continue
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
    if (calibration) {
      const common = calibration.fx * calibration.baseline
      const actualDenominator = truth[i] + calibration.offset
      const estimatedDenominator = estimate[i] + calibration.offset
      if (actualDenominator > 0 && estimatedDenominator > 0) {
        const depthError = Math.abs(common / actualDenominator - common / estimatedDenominator)
        depthCount++
        depthSum += depthError
        depthSquares += depthError * depthError
      }
    }
  }
  return {
    error, matched, reference,
    mae: matched ? sum / matched : null,
    rmse: matched ? Math.sqrt(squares / matched) : null,
    bad3: reference ? bad / reference : null,
    coverage: reference ? matched / reference : null,
    depthMae: depthCount ? depthSum / depthCount : null,
    depthRmse: depthCount ? Math.sqrt(depthSquares / depthCount) : null,
  }
}

export function stereoReferenceMasks(disparity: Float32Array) {
  const valid = new Uint8Array(disparity.length)
  const empty = new Uint8Array(disparity.length)
  for (let i = 0; i < disparity.length; i++) {
    if (Number.isFinite(disparity[i]) && disparity[i] >= 0) valid[i] = 1
    else empty[i] = 1
  }
  return { valid, empty }
}

