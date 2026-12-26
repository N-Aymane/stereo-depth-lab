/* Match the training-time feature preparation exactly. */
export function buildRefinementFeatures(left, disparity, width, height, search, multiple = 4) {
  const plane = width * height
  if (left.length !== plane * 4 || disparity.length !== plane) {
    throw new Error("Refinement inputs have inconsistent dimensions.")
  }
  const seed = new Float32Array(plane)
  const valid = new Uint8Array(plane)
  const populated = new Uint8Array(height)
  for (let y = 0; y < height; y++) {
    let previous = -width
    const distances = new Int32Array(width)
    for (let x = 0; x < width; x++) {
      const i = y * width + x
      if (Number.isFinite(disparity[i]) && disparity[i] >= 0) {
        previous = x
        valid[i] = 1
        populated[y] = 1
      }
      distances[x] = x - previous
      if (previous >= 0) seed[i] = disparity[y * width + previous]
    }
    let next = 2 * width
    for (let x = width - 1; x >= 0; x--) {
      const i = y * width + x
      if (valid[i]) next = x
      if (next < width && next - x < distances[x]) seed[i] = disparity[y * width + next]
    }
  }
  const rows = []
  for (let y = 0; y < height; y++) if (populated[y]) rows.push(y)
  if (!rows.length) throw new Error("The stereo matcher produced no valid disparities to refine.")
  let closest = 0
  for (let y = 0; y < height; y++) {
    if (populated[y]) continue
    while (closest + 1 < rows.length && Math.abs(rows[closest + 1] - y) < Math.abs(rows[closest] - y)) closest++
    const source = rows[closest] * width
    seed.set(seed.subarray(source, source + width), y * width)
  }

  const paddedWidth = Math.ceil(width / multiple) * multiple
  const paddedHeight = Math.ceil(height / multiple) * multiple
  const paddedPlane = paddedWidth * paddedHeight
  const features = new Float32Array(5 * paddedPlane)
  for (let y = 0; y < paddedHeight; y++) {
    for (let x = 0; x < paddedWidth; x++) {
      const i = Math.min(y, height - 1) * width + Math.min(x, width - 1)
      const target = y * paddedWidth + x
      features[target] = left[4 * i] / 255
      features[paddedPlane + target] = left[4 * i + 1] / 255
      features[2 * paddedPlane + target] = left[4 * i + 2] / 255
      features[3 * paddedPlane + target] = seed[i] / (search - 1)
      features[4 * paddedPlane + target] = valid[i]
    }
  }
  return { features, paddedWidth, paddedHeight }
}

export function filledDisparity(prepared, width, height, search) {
  const { features, paddedWidth, paddedHeight } = prepared
  const plane = paddedWidth * paddedHeight
  const filled = new Float32Array(width * height)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      filled[y * width + x] = features[3 * plane + y * paddedWidth + x] * (search - 1)
    }
  }
  return filled
}

export async function refineDisparity(model, Tensor, { width, height, search }, prepared) {
  const { features, paddedWidth, paddedHeight } = prepared
  const outputs = await model.run({ features: new Tensor("float32", features, [1, 5, paddedHeight, paddedWidth]) })
  const output = outputs.refined
  if (!output || output.dims[2] !== paddedHeight || output.dims[3] !== paddedWidth) {
    throw new Error("The refinement model returned unexpected dimensions.")
  }
  const estimate = new Float32Array(width * height)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const value = output.data[y * paddedWidth + x]
      estimate[y * width + x] = Number.isFinite(value) ? Math.max(0, Math.min(1, value)) * (search - 1) : NaN
    }
  }
  return estimate
}
