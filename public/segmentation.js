import { median, surfaceRange } from "./measure.js"

const labels = ("person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic light,fire hydrant,stop sign,parking meter,bench,bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,skis,snowboard,sports ball,kite,baseball bat,baseball glove,skateboard,surfboard,tennis racket,bottle,wine glass,cup,fork,knife,spoon,bowl,banana,apple,sandwich,orange,broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,potted plant,bed,dining table,toilet,tv,laptop,mouse,remote,keyboard,cell phone,microwave,oven,toaster,sink,refrigerator,book,clock,vase,scissors,teddy bear,hair drier,toothbrush").split(",")

function intersectionOverUnion(a, b) {
  const overlapW = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1))
  const overlapH = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1))
  const overlap = overlapW * overlapH
  return overlap / (a.area + b.area - overlap)
}

function readDetections(predictions) {
  const [, , count] = predictions.dims
  const { data } = predictions
  const candidates = []
  for (let i = 0; i < count; i++) {
    let confidence = 0.30
    let classId = -1
    for (let c = 0; c < labels.length; c++) {
      const score = data[(4 + c) * count + i]
      if (score > confidence) {
        confidence = score
        classId = c
      }
    }
    if (classId === -1) continue
    const x = data[i], y = data[count + i], w = data[2 * count + i], h = data[3 * count + i]
    if (w <= 0 || h <= 0) continue
    candidates.push({ i, classId, confidence, x1: x - w/2, x2: x + w/2,
      y1: y - h/2, y2: y + h/2, area: w * h })
  }

  const kept = []
  for (const candidate of candidates.sort((a, b) => b.confidence - a.confidence)) {
    if (kept.some(item => item.classId === candidate.classId && intersectionOverUnion(item, candidate) > 0.45)) continue
    kept.push(candidate)
    if (kept.length === 20) break
  }
  return kept
}

function measureObject(detection, prediction, proto, image, placement) {
  const { width, height, depth, calibration } = image
  const { scale, padX, padY, inputSize } = placement
  const [, channels, maskH, maskW] = proto.dims
  const plane = maskW * maskH
  const [, , count] = prediction.dims
  const coefficients = Array.from({ length: channels }, (_, i) =>
    prediction.data[(4 + labels.length + i) * count + detection.i])
  const x1 = Math.max(0, Math.floor((detection.x1 - padX) / scale))
  const x2 = Math.min(width, Math.ceil((detection.x2 - padX) / scale))
  const y1 = Math.max(0, Math.floor((detection.y1 - padY) / scale))
  const y2 = Math.min(height, Math.ceil((detection.y2 - padY) / scale))
  if (x1 >= x2 || y1 >= y2) return null

  const mask = new Float32Array(plane)
  for (let c = 0; c < channels; c++) {
    for (let i = 0; i < plane; i++) mask[i] += proto.data[c * plane + i] * coefficients[c]
  }
  const ranges = []
  let maskArea = 0
  for (let y = y1; y < y2; y++) {
    const py = Math.min(maskH - 1, Math.floor(((y + 0.5) * scale + padY) * maskH / inputSize))
    for (let x = x1; x < x2; x++) {
      const px = Math.min(maskW - 1, Math.floor(((x + 0.5) * scale + padX) * maskW / inputSize))
      if (mask[py * maskW + px] <= 0) continue
      maskArea++
      const z = depth[y * width + x]
      if (Number.isFinite(z)) ranges.push(surfaceRange(z, x, y, calibration))
    }
  }
  if (!maskArea) return null
  const coverage = ranges.length / maskArea
  return { label: labels[detection.classId], confidence: detection.confidence, coverage,
    distance: ranges.length >= 20 && coverage >= 0.1 ? median(ranges) : null,
    box: [x1, y1, x2, y2] }
}

export async function segment(session, Tensor, image) {
  const { width, height, left } = image
  const inputSize = 640
  const scale = inputSize / Math.max(width, height)
  const scaledW = Math.round(width * scale), scaledH = Math.round(height * scale)
  const padX = Math.floor((inputSize - scaledW) / 2), padY = Math.floor((inputSize - scaledH) / 2)
  const pixels = new OffscreenCanvas(width, height)
  pixels.getContext("2d").putImageData(new ImageData(left, width, height), 0, 0)
  const input = new OffscreenCanvas(inputSize, inputSize).getContext("2d", { willReadFrequently: true })
  input.fillStyle = "#727272"
  input.fillRect(0, 0, inputSize, inputSize)
  input.drawImage(pixels, padX, padY, scaledW, scaledH)
  const rgba = input.getImageData(0, 0, inputSize, inputSize).data
  const plane = inputSize * inputSize
  const nchw = new Float32Array(3 * plane)
  for (let i = 0; i < plane; i++) {
    for (let c = 0; c < 3; c++) nchw[c * plane + i] = rgba[i * 4 + c] / 255
  }

  const outputs = await session.run({ [session.inputNames[0]]: new Tensor("float32", nchw, [1, 3, inputSize, inputSize]) })
  const prediction = Object.values(outputs).find(output => output.dims.length === 3)
  const proto = Object.values(outputs).find(output => output.dims.length === 4)
  if (!prediction || !proto || prediction.dims[1] !== 4 + labels.length + proto.dims[1]) {
    throw new Error("Unexpected segmentation model output.")
  }
  return readDetections(prediction).map(box =>
    measureObject(box, prediction, proto, image, { scale, padX, padY, inputSize })).filter(Boolean)
}


