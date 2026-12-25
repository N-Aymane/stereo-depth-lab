import { test } from "node:test"
import assert from "node:assert/strict"
import { evaluateDisparity } from "../app/disparity-evaluation.ts"

test("evaluates valid reference pixels and counts missing estimates as bad", () => {
  const metrics = evaluateDisparity(
    Float32Array.of(11, 25, NaN, 10, 0),
    Float32Array.of(10, 20, 15, NaN, 0)
  )
  assert.equal(metrics.reference, 4)
  assert.equal(metrics.matched, 3)
  assert.equal(metrics.mae, 2)
  assert.equal(metrics.rmse, Math.sqrt(26 / 3))
  assert.equal(metrics.bad3, 0.5)
  assert.equal(metrics.coverage, 0.75)
  assert.deepEqual([...metrics.error], [1, 5, NaN, NaN, 0])
})

test("handles missing and invalid reference pixels without invented errors", () => {
  const metrics = evaluateDisparity(Float32Array.of(1, 2), Float32Array.of(NaN, -1))
  assert.equal(metrics.reference, 0)
  assert.equal(metrics.mae, null)
  assert.equal(metrics.rmse, null)
  assert.equal(metrics.bad3, null)
  assert.throws(() => evaluateDisparity(Float32Array.of(1), Float32Array.of(1, 2)), /matching dimensions/)
})
