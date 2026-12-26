import { test } from "node:test"
import assert from "node:assert/strict"
import { buildRefinementFeatures } from "../public/refinement.js"
import { triangulateDisparity } from "../public/measure.js"

test("fills invalid positions from the nearest row match and pads features", () => {
  const disparity = Float32Array.of(NaN, 3, NaN, 7, NaN, NaN, NaN, NaN)
  const rgba = new Uint8ClampedArray(4 * disparity.length).fill(255)
  const { features, paddedWidth, paddedHeight } = buildRefinementFeatures(rgba, disparity, 4, 2, 11)
  assert.equal(paddedWidth, 4)
  assert.equal(paddedHeight, 4)
  const seed = Array.from(features.slice(48, 64), value => Math.round(value * 10))
  assert.deepEqual(seed, [3, 3, 3, 7, 3, 3, 3, 7, 3, 3, 3, 7, 3, 3, 3, 7])
  assert.deepEqual(Array.from(features.slice(64, 72)), [0,1,0,1,0,0,0,0])
})

test("rejects refinement when classical disparity has no valid seed", () => {
  assert.throws(() => buildRefinementFeatures(new Uint8ClampedArray(16), new Float32Array(4).fill(NaN), 2, 2, 16), /no valid disparities/)
})

test("retains floating-point refined disparity when triangulating", () => {
  const result = triangulateDisparity(Float32Array.of(5.125, 6.21, NaN), {fx:100,baseline:0.2,offset:1})
  assert.ok(Math.abs(result.depth[1]-20/7.21) < 1e-6)
  assert.equal(result.coverage, 2/3)
  assert.ok(Number.isNaN(result.depth[2]))
})
