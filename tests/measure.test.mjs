import assert from "node:assert/strict"
import { test } from "node:test"
import { surfaceRange, triangulate } from "../public/measure.js"

test("decodes fixed-point disparity and computes calibrated depth", () => {
  const result = triangulate(Int16Array.of(-16, 640, 0), {
    fx: 500, baseline: 0.2, offset: 10,
  })
  assert.deepEqual([...result.disparity], [NaN, 40, 0])
  assert.deepEqual([...result.depth], [NaN, 2, 10])
  assert.equal(result.coverage, 2 / 3)
  assert.equal(result.depthCoverage, 2 / 3)
})

test("normalizes inverse disparity without calibration and leaves zero disparity invalid", () => {
  const result = triangulate(Int16Array.of(64, 128, 0, -16))
  assert.ok(Math.abs(result.depth[0] - 4 / 3) < 1e-6)
  assert.ok(Math.abs(result.depth[1] - 2 / 3) < 1e-6)
  assert.equal(result.depthCoverage, 0.5)
  assert.ok(Number.isNaN(result.depth[2]))
  assert.ok(Number.isNaN(result.depth[3]))
})

test("computes straight-line distance using camera intrinsics", () => {
  assert.equal(surfaceRange(2, 500, 0, { fx: 1000, fy: 1000, cx: 0, cy: 0 }), Math.sqrt(5))
  assert.equal(surfaceRange(2, 500, 0), 2)
})

