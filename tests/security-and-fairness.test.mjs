import { test } from "node:test"
import assert from "node:assert/strict"
import { readFile } from "node:fs/promises"
import { createHash } from "node:crypto"
import { modelHashes, loadVerifiedModel } from "../public/model-integrity.js"
import { evaluateDisparity, stereoReferenceMasks } from "../app/disparity-evaluation.ts"
import { validateImageUpload, validateDecodedDimensions } from "../app/upload-validation.ts"

test("committed model files match their expected SHA-256 hashes", async () => {
  for (const [file, digest] of Object.entries(modelHashes)) {
    const bytes = await readFile(new URL("../public/models/" + file, import.meta.url))
    assert.equal(createHash("sha256").update(bytes).digest("hex"), digest)
  }
})

test("model verification rejects changed bytes", async () => {
  const previous = globalThis.fetch
  try {
    globalThis.fetch = async () => new Response("altered bytes")
    await assert.rejects(loadVerifiedModel("https://example.test/model.onnx", "f".repeat(64)), /integrity verification failed/)
  } finally { globalThis.fetch = previous }
})

test("common and missing reference masks are evaluated independently", () => {
  const baseline = Float32Array.of(4, NaN, 8)
  const masks = stereoReferenceMasks(baseline)
  const truth = Float32Array.of(5, 6, 8)
  const result = evaluateDisparity(Float32Array.of(4, 6, 8), truth, masks.valid, {fx:100, fy:100, cx:0, cy:0, baseline:0.1, offset:0})
  assert.equal(result.reference,2)
  assert.equal(result.mae,0.5)
  assert.equal(result.depthMae,0.25)
  assert.equal(evaluateDisparity(Float32Array.of(4,6,8),truth,masks.empty).mae,0)
})

test("rejects fake uploaded image and excessive decoded dimensions", async () => {
  await assert.rejects(validateImageUpload(new File(["invalid"],"bad.png",{type:"image/png"})), /Choose a PNG/)
  assert.throws(()=>validateDecodedDimensions(10000,10000), /30 megapixels/)
})
