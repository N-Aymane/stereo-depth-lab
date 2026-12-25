export const scenes = [
  { id: "motorcycle", name: "Motorcycle", detail: "Rectified outdoor pair" },
  { id: "piano", name: "Piano", detail: "Rectified indoor pair" },
] as const

export type Stage = "alignment" | "disparity" | "depth" | "objects"
export type Calibration = { fx: number; fy: number; cx: number; cy: number; baseline: number; offset: number; ndisp?: number }
export type ObjectReading = {
  label: string; confidence: number; coverage: number; distance: number | null
  box: [number, number, number, number]
}

export function parseCalibration(text: string, width: number, height: number): Calibration {
  const fields = new Map(text.split(/\r?\n/).filter(line => line.includes("=")).map(line => {
    const equals = line.indexOf("=")
    return [line.slice(0, equals).trim(), line.slice(equals + 1).trim()]
  }))
  const number = (key: string) => Number(fields.get(key) || NaN)
  const camera = fields.get("cam0")?.match(/^\[(.*)\]$/)?.[1]
    .split(";").map(row => row.trim().split(/\s+/).map(Number))
  if (camera?.length !== 3 || camera.some(row => row.length !== 3 || row.some(value => !Number.isFinite(value)))) {
    throw new Error("Calibration needs a valid Middlebury cam0 matrix.")
  }
  if (number("width") !== width || number("height") !== height) {
    throw new Error("Calibration width and height must match the original images.")
  }
  const baseline = number("baseline") / 1000
  const offset = number("doffs")
  const [[fx, , cx], [, fy, cy]] = camera
  const ndisp = number("ndisp")
  if (fx <= 0 || fy <= 0 || !Number.isFinite(baseline) || baseline <= 0 || !Number.isFinite(offset)) {
    throw new Error("Calibration needs positive focal lengths and baseline, plus a numeric doffs.")
  }
  if (fields.has("ndisp") && !(Number.isFinite(ndisp) && ndisp > 0)) {
    throw new Error("Calibration ndisp must be positive when specified.")
  }
  return { fx, fy, cx, cy, baseline, offset, ndisp: Number.isFinite(ndisp) ? ndisp : undefined }
}

