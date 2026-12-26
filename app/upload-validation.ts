const MAX_UPLOAD_BYTES = 20 * 1024 * 1024
const MAX_PIXELS = 30_000_000
export const imageAccept = "image/png,image/jpeg,image/webp,image/bmp,image/gif,image/avif"
export async function validateImageUpload(file: File) {
  if (!file.size || file.size > MAX_UPLOAD_BYTES) throw new Error("Each image must be between 1 byte and 20 MB.")
  const data = new Uint8Array(await file.slice(0, 16).arrayBuffer())
  const signature = (...bytes: number[]) => bytes.every((byte, i) => data[i] === byte)
  const text = (start: number, end: number) => String.fromCharCode(...data.slice(start, end))
  const allowed = signature(137,80,78,71,13,10,26,10) || signature(255,216,255)
    || (text(0,4) === "RIFF" && text(8,12) === "WEBP")
    || text(0,2) === "BM" || text(0,6) === "GIF87a" || text(0,6) === "GIF89a"
    || (text(4,8) === "ftyp" && ["avif","avis"].includes(text(8,12)))
  if (!allowed) throw new Error("Choose a PNG, JPEG, WebP, BMP, GIF or AVIF image.")
}
export function validateDecodedDimensions(width: number, height: number) {
  if (width * height > MAX_PIXELS || width > 12000 || height > 12000) {
    throw new Error("Use images smaller than 30 megapixels and 12,000 pixels per side.")
  }
}
export async function readCalibrationUpload(file: FormDataEntryValue | null) {
  if (!(file instanceof File) || !file.size) return undefined
  if (file.size > 64 * 1024) throw new Error("Calibration files must be at most 64 KB.")
  return file.text()
}
