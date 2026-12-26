/* Reproduce the browser's ImageBitmap + high-quality Canvas resize. */
import { createServer } from "node:http"
import { readFile, writeFile } from "node:fs/promises"
import { createRequire } from "node:module"
import { resolve, sep } from "node:path"

const root = resolve(process.argv[2])
const manifest = JSON.parse(await readFile(resolve(root, "manifest.json"), "utf8"))
const require = createRequire(import.meta.url)
let playwright
try { playwright = require("playwright") }
catch { playwright = createRequire(resolve(".scratch/package.json"))("playwright") }

const server = createServer(async (request, response) => {
  try {
    const path = resolve(root, "." + decodeURIComponent(new URL(request.url, "http://localhost").pathname))
    if (!path.startsWith(root + sep)) throw new Error("Path outside dataset")
    if (request.url === "/index.html") {
      response.setHeader("Content-Type", "text/html")
      response.end("<html><title>Dataset preparation</title></html>")
      return
    }
    response.setHeader("Content-Type", "image/" + (path.endsWith(".webp") ? "webp" : "png"))
    response.end(await readFile(path))
  } catch { response.writeHead(404); response.end() }
})
await new Promise(resolveListen => server.listen(0, "127.0.0.1", resolveListen))
let browser
try {
  browser = await playwright.chromium.launch({
    ...(process.env.STEREO_BROWSER_PATH ? { executablePath: process.env.STEREO_BROWSER_PATH } : {}),
    headless: true,
  })
  const page = await browser.newPage()
  await page.goto("http://127.0.0.1:" + server.address().port + "/index.html")
  for (const scene of manifest.scenes) {
    const result = await page.evaluate(async ({ left, right }) => {
      const read = async path => createImageBitmap(await (await fetch("/" + path)).blob())
      const [a, b] = await Promise.all([read(left), read(right)])
      if (a.width !== b.width || a.height !== b.height) throw new Error("Mismatched stereo pair")
      const originalWidth = a.width, originalHeight = a.height
      const scale = Math.min(1, 960 / Math.max(originalWidth, originalHeight))
      const width = Math.round(originalWidth * scale), height = Math.round(originalHeight * scale)
      const canvas = document.createElement("canvas")
      canvas.width = width
      canvas.height = height
      const ctx = canvas.getContext("2d", {willReadFrequently: true})
      ctx.imageSmoothingQuality = "high"
      const encode = image => {
        ctx.clearRect(0, 0, width, height)
        ctx.drawImage(image, 0, 0, width, height)
        const pixels = ctx.getImageData(0, 0, width, height).data
        let chars = ""
        for (let i = 0; i < pixels.length; i += 32768) chars += String.fromCharCode(...pixels.subarray(i, i + 32768))
        return btoa(chars)
      }
      const result = { originalWidth, originalHeight, width, height, left: encode(a), right: encode(b) }
      a.close()
      b.close()
      return result
    }, scene)
    const data = { original_width: result.originalWidth, original_height: result.originalHeight,
      width: result.width, height: result.height }
    await writeFile(resolve(root, scene.scene, "left.rgba"), Buffer.from(result.left, "base64"))
    await writeFile(resolve(root, scene.scene, "right.rgba"), Buffer.from(result.right, "base64"))
    await writeFile(resolve(root, scene.scene, "working-size.json"), JSON.stringify(data))
    console.log(scene.scene, data)
  }
} finally {
  await browser?.close()
  server.close()
}
