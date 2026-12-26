import { triangulate, triangulateDisparity } from "./measure.js"

import { segment } from "./segmentation.js"

import { buildRefinementFeatures, filledDisparity, refineDisparity } from "./refinement.js"
import { loadVerifiedModel, modelHashes } from "./model-integrity.js"

const origin = self.location.origin

const pythonPath = origin + "/runtime/python/"

const onnxPath = origin + "/runtime/onnx/"

let python

let session

let refinementSession

async function getPython() {

  if (!python) {

    python = (async () => {

      const { loadPyodide } = await import(pythonPath + "pyodide.mjs")

      const instance = await loadPyodide({ indexURL: pythonPath })

      await instance.loadPackage("opencv-python")

      instance.runPython(`

import cv2

import numpy as np

def gray(data, width, height):
    rgba = np.frombuffer(data.to_py(), dtype=np.uint8).reshape(height, width, 4)
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2GRAY)
def check_alignment(left, right, width, height, count):
    detector = cv2.ORB_create(nfeatures=1400)
    k0, d0 = detector.detectAndCompute(gray(left,width,height), None)
    k1, d1 = detector.detectAndCompute(gray(right,width,height), None)
    if d0 is None or d1 is None or len(d1) < 2:
        return (0, None, None, None)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    offsets = []
    for neighbors in matcher.knnMatch(d0,d1,k=2):
        if len(neighbors) != 2:
            continue
        a,b = neighbors
        if a.distance >= 0.75*b.distance:
            continue
        x0,y0 = k0[a.queryIdx].pt
        x1,y1 = k1[a.trainIdx].pt
        if -2 <= x0-x1 <= count+2:
            offsets.append(y0-y1)
    if len(offsets) < 20:
        return (len(offsets), None, None, None)
    values=np.asarray(offsets)
    return (len(offsets), float(np.median(np.abs(values))),
            float(np.median(values)), float(np.percentile(np.abs(values),90)))

def match(left, right, width, height, count, algorithm):

    block = 5

    if algorithm == 'bm':

        matcher = cv2.StereoBM_create(numDisparities=count, blockSize=9)

        matcher.setMinDisparity(0)

        matcher.setUniquenessRatio(10)

        matcher.setSpeckleWindowSize(100)

        matcher.setSpeckleRange(2)

        matcher.setDisp12MaxDiff(1)

        return matcher.compute(gray(left,width,height), gray(right,width,height))

    matcher = cv2.StereoSGBM_create(

        minDisparity=0, numDisparities=count, blockSize=block,

        P1=8*block**2, P2=32*block**2, disp12MaxDiff=1,

        uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,

        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

    return matcher.compute(gray(left,width,height), gray(right,width,height))

`)

      return instance

    })().catch(error => { python = undefined; throw error })

  }

  return python

}

function disparitySearch(width, calibration) {
  return Math.min(

    Math.max(16, Math.ceil((calibration?.ndisp ?? 128) / 16) * 16),

    Math.floor((width - 10) / 16) * 16,

  )

}
async function alignmentCheck({left,right,width,height,calibration}) {
  const cv = await getPython()
  const check = cv.globals.get("check_alignment")
  try {
    const result = check(new Uint8Array(left.buffer), new Uint8Array(right.buffer),
      width,height,disparitySearch(width,calibration))
    try {
      const [matches, median, signed, p90] = result.toJs()
      return { matches, median, signed, p90,
        status: median == null ? "uncertain" : median > 1.25 || Math.abs(signed) > 1.25 || p90 > 3.5 ? "misaligned" : "likely-aligned" }
    } finally { result.destroy() }
  } finally { check.destroy() }
}
async function matchPair({ left, right, width, height, calibration, algorithm = "sgbm" }) {
  const cv = await getPython()
  const search = disparitySearch(width, calibration)

  const match = cv.globals.get("match")

  try {

    const start = performance.now()

    const result = match(new Uint8Array(left.buffer), new Uint8Array(right.buffer), width, height, search, algorithm)

    const elapsedMs = performance.now() - start

    try {

      const buffer = result.getBuffer("i16")

      try {

        return { ...triangulate(buffer.data, calibration), search, elapsedMs }

      } finally {

        buffer.release()

      }

    } finally {

      result.destroy()

    }

  } finally {

    match.destroy()

  }

}

async function createSession(filename) {
  const ort = await import(onnxPath + "ort.wasm.min.mjs")
  ort.env.wasm.numThreads = 1
  ort.env.wasm.wasmPaths = onnxPath
  const bytes = await loadVerifiedModel(origin + "/models/" + filename, modelHashes[filename])
  const model = await ort.InferenceSession.create(bytes, {
    executionProviders: ["wasm"],
  })
  return { model, Tensor: ort.Tensor }
}

async function getSession() {

  if (!session) session = createSession("yolov8n-seg.onnx").catch(error => { session = undefined; throw error })

  return session

}
async function getRefinementSession() {
  if (!refinementSession) refinementSession = createSession("disparity-refiner.onnx").catch(error => {
    refinementSession = undefined
    throw error
  })
  return refinementSession

}



self.onmessage = async ({ data }) => {

  try {

    if (data.kind === "alignment") {
      self.postMessage({ result: await alignmentCheck(data) })
    } else if (data.kind === "stereo") {

      const result = await matchPair(data)

      self.postMessage({ result }, [result.disparity.buffer, result.depth.buffer])

    } else if (data.kind === "refine") {
      const { model, Tensor } = await getRefinementSession()
      const start = performance.now()
      const prepared = buildRefinementFeatures(data.left, data.disparity, data.width, data.height, data.search, 8)
      const filled = { ...triangulateDisparity(filledDisparity(prepared, data.width, data.height, data.search), data.calibration),
        search: data.search, elapsedMs: performance.now() - start }
      const inferenceStart = performance.now()
      const estimate = await refineDisparity(model, Tensor, data, prepared)
      const inferenceMs = performance.now() - inferenceStart
      const refined = { ...triangulateDisparity(estimate, data.calibration), search: data.search,
        elapsedMs: performance.now() - start, inferenceMs }
      self.postMessage({ result: { filled, refined } },
        [filled.disparity.buffer, filled.depth.buffer, refined.disparity.buffer, refined.depth.buffer])

    } else if (data.kind === "objects") {

      const { model, Tensor } = await getSession()

      self.postMessage({ result: await segment(model, Tensor, data) })

    } else {

      throw new Error("Unknown processing stage.")

    }

  } catch (error) {

    self.postMessage({ error: error instanceof Error ? error.message : String(error) })

  }

}
