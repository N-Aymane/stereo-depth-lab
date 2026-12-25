import { copyFile, mkdir, readdir } from "node:fs/promises"

const groups = [
  ["node_modules/pyodide", "public/runtime/python",
    ["pyodide.mjs", "pyodide.asm.mjs", "pyodide.asm.wasm", "pyodide-lock.json", "python_stdlib.zip"]],
  ["public/wheels", "public/runtime/python", await readdir("public/wheels")],
  ["node_modules/onnxruntime-web/dist", "public/runtime/onnx",
    ["ort.wasm.min.mjs", "ort-wasm-simd-threaded.wasm", "ort-wasm-simd-threaded.mjs"]],
]

for (const [from, to, files] of groups) {
  await mkdir(to, { recursive: true })
  await Promise.all(files.map(file => copyFile(from + "/" + file, to + "/" + file)))
}


