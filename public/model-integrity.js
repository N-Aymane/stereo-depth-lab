export const modelHashes = {
  "disparity-refiner.onnx": "630f59f8df82cf2f7d20dfc23c2a534c793a1dcb2183590ad7ceeff74cf76b01",
  "yolov8n-seg.onnx": "f7bf6aafaa44ed018a4009f459a5d8f310318e9c08df7ce981dff24b4d096cdd",
}

export async function loadVerifiedModel(url, expectedHash) {
  if (!expectedHash || !crypto.subtle) throw new Error("Model integrity verification requires a known digest and a secure browser.")
  const response = await fetch(url)
  if (!response.ok) throw new Error("The model could not be downloaded.")
  const bytes = await response.arrayBuffer()
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes))
  const hex = Array.from(digest, byte => byte.toString(16).padStart(2, "0")).join("")
  if (hex !== expectedHash) throw new Error("Model integrity verification failed. Reload the application.")
  return bytes
}
