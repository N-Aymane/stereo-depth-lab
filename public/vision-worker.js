import { triangulate } from "./measure.js"
import { segment } from "./segmentation.js"

const origin = self.location.origin
const pythonPath = origin + "/runtime/python/"
const onnxPath = origin + "/runtime/onnx/"
let python
let session

async function getPython() {
  if (!python) {
    python = (async () => {
      const { loadPyodide } = await import(pythonPath + "pyodide.mjs")
      const instance = await loadPyodide({ indexURL: pythonPath })
      await instance.loadPackage("opencv-python")
      instance.runPython(`
import cv2
import numpy as np

def match(left, right, width, height, count, algorithm):
    def gray(data):
        rgba = np.frombuffer(data.to_py(), dtype=np.uint8).reshape(height, width, 4)
        return cv2.cvtColor(rgba, cv2.COLOR_RGBA2GRAY)
    block = 5
    if algorithm == 'bm':
        matcher = cv2.StereoBM_create(numDisparities=count, blockSize=9)
        matcher.setMinDisparity(0)
        matcher.setUniquenessRatio(10)
        matcher.setSpeckleWindowSize(100)
        matcher.setSpeckleRange(2)
        matcher.setDisp12MaxDiff(1)
        return matcher.compute(gray(left), gray(right))
    matcher = cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=count, blockSize=block,
        P1=8*block**2, P2=32*block**2, disp12MaxDiff=1,
        uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    return matcher.compute(gray(left), gray(right))
`)
      return instance
    })().catch(error => { python = undefined; throw error })
  }
  return python
}

async function matchPair({ left, right, width, height, calibration, algorithm = "sgbm" }) {
  const cv = await getPython()
  const search = Math.min(
    Math.max(16, Math.ceil((calibration?.ndisp ?? 128) / 16) * 16),
    Math.floor((width - 10) / 16) * 16,
  )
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

async function getSession() {
  if (!session) {
    session = (async () => {
      const ort = await import(onnxPath + "ort.wasm.min.mjs")
      ort.env.wasm.numThreads = 1
      ort.env.wasm.wasmPaths = onnxPath
      const model = await ort.InferenceSession.create(origin + "/models/yolov8n-seg.onnx", {
        executionProviders: ["wasm"],
      })
      return { model, Tensor: ort.Tensor }
    })().catch(error => { session = undefined; throw error })
  }
  return session
}

self.onmessage = async ({ data }) => {
  try {
    if (data.kind === "stereo") {
      const result = await matchPair(data)
      self.postMessage({ result }, [result.disparity.buffer, result.depth.buffer])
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



