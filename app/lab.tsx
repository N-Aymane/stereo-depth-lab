"use client"



import { useEffect, useMemo, useRef, useState } from "react"

import type { FormEvent, KeyboardEvent, MouseEvent } from "react"

import { parseCalibration, scenes } from "./data"

import type { Calibration, ObjectReading, Stage } from "./data"

import { evaluateDisparity, stereoReferenceMasks } from "./disparity-evaluation"

import PointCloud from "./point-cloud"

import TrainingEvidence from "./training-evidence"
import { imageAccept, validateImageUpload, validateDecodedDimensions, readCalibrationUpload } from "./upload-validation"

type Pair = {

  name: string; source: string; width: number; height: number

  left: ImageData; right: ImageData; calibration?: Calibration; truth?: Float32Array

}

type Stereo = {

  disparity: Float32Array; depth: Float32Array; coverage: number

  depthCoverage: number; reference: number | null; search: number; elapsedMs: number; inferenceMs?: number

}

type Point = { x: number; y: number }

type Alignment = { status: "likely-aligned" | "misaligned" | "uncertain"; matches: number; median: number | null; signed: number | null; p90: number | null }

const stages: { id: Stage; name: string }[] = [

  { id: "alignment", name: "Alignment" }, { id: "disparity", name: "Disparity" },

  { id: "depth", name: "Depth" }, { id: "objects", name: "Objects" },

]

const stageCopy: Record<Stage, string> = {

  alignment: "Follow a feature across the images. In a rectified pair, it stays on the same horizontal line.",

  disparity: "StereoSGBM estimates the horizontal shift between the left and right views.",

  depth: "Triangulation converts the shift into depth along the left camera’s optical axis.",

  objects: "Object masks select the visible surfaces used to estimate distance from the left camera.",

}

const palette = [[35, 37, 73], [39, 75, 151], [21, 140, 172], [74, 188, 162], [228, 210, 111], [254, 239, 178]]



function workingSize(width: number, height: number) {

  if (width < 48 || height < 24) throw new Error("Use images at least 48 × 24 pixels.")

  const scale = Math.min(1, 960 / Math.max(width, height))

  const size = { width: Math.round(width * scale), height: Math.round(height * scale) }

  if (size.width < 48 || size.height < 24) throw new Error("The image aspect ratio is too narrow for stereo matching.")

  return size

}



async function getAsset(path: string) {

  const response = await fetch(path)

  if (!response.ok) throw new Error("The selected sample could not be loaded. Try it again.")

  return response

}



async function makePair(name: string, source: string, left: Blob, right: Blob, text?: string): Promise<Pair> {

  const first = await createImageBitmap(left)

  try {

    const second = await createImageBitmap(right)

    try {

      if (first.width !== second.width || first.height !== second.height) {

        throw new Error("Select left and right images with matching dimensions.")

      }

      validateDecodedDimensions(first.width, first.height)

      const { width, height } = workingSize(first.width, first.height)

      const sx = width / first.width, sy = height / first.height

      const calibration = text === undefined ? undefined : parseCalibration(text, first.width, first.height)

      if (calibration) {

        calibration.fx *= sx

        calibration.fy *= sy

        calibration.cx = (calibration.cx + 0.5) * sx - 0.5

        calibration.cy = (calibration.cy + 0.5) * sy - 0.5

        calibration.offset *= sx

        if (calibration.ndisp !== undefined) calibration.ndisp *= sx

      }

      const canvas = document.createElement("canvas")

      canvas.width = width

      canvas.height = height

      const context = canvas.getContext("2d", { willReadFrequently: true })

      if (!context) throw new Error("This browser could not open the image viewer.")

      context.imageSmoothingQuality = "high"

      function pixels(image: ImageBitmap) {

        context!.clearRect(0, 0, width, height)

        context!.drawImage(image, 0, 0, width, height)

        return context!.getImageData(0, 0, width, height)

      }

      return { name, source, width, height, left: pixels(first), right: pixels(second), calibration }

    } finally { second.close() }

  } finally { first.close() }

}



async function loadScene(scene: typeof scenes[number]) {

  const base = "/scenes/" + scene.id

  const [left, right, calibration, truthBytes] = await Promise.all([

    getAsset(base + "/left.webp").then(response => response.blob()),

    getAsset(base + "/right.webp").then(response => response.blob()),

    getAsset(base + "/calib.txt").then(response => response.text()),

    getAsset(base + "/ground-truth.f32").then(response => response.arrayBuffer()),

  ])

  const pair = await makePair(scene.name, "Middlebury 2014", left, right, calibration)

  if (truthBytes.byteLength !== pair.width * pair.height * 4) {

    throw new Error("The benchmark disparity dimensions do not match the scene.")

  }

  return { ...pair, truth: new Float32Array(truthBytes) }

}



function renderMap(values: Float32Array, pair: Pair, limits?: [number, number]) {

  const sorted = limits ? new Float32Array() : values.filter(Number.isFinite).sort()

  const low = limits?.[0] ?? sorted[Math.floor(sorted.length * 0.02)] ?? 0

  const high = limits?.[1] ?? sorted[Math.floor(sorted.length * 0.98)] ?? low

  const span = high - low || 1

  const swatch = new ImageData(pair.width, pair.height)

  for (let i = 0; i < values.length; i++) {

    const value = values[i], p = i * 4

    swatch.data[p + 3] = 255

    if (!Number.isFinite(value)) {

      swatch.data.set([23, 31, 43], p)

      continue

    }

    const index = Math.min(1, Math.max(0, (value - low) / span)) * (palette.length - 1)

    const start = Math.min(Math.floor(index), palette.length - 2)

    for (let channel = 0; channel < 3; channel++) {

      swatch.data[p + channel] = palette[start][channel]

        + (palette[start + 1][channel] - palette[start][channel]) * (index - start)

    }

  }

  return { swatch, low, high }

}



function Viewport({ image, name, guides, point, objects, onProbe, onProbeKey }: {

  image: ImageData; name: string; guides?: boolean; point?: Point | null

  objects?: ObjectReading[]; onProbe?: (event: MouseEvent<HTMLCanvasElement>) => void

  onProbeKey?: (event: KeyboardEvent<HTMLCanvasElement>) => void

}) {

  const ref = useRef<HTMLCanvasElement>(null)

  useEffect(() => {

    const context = ref.current?.getContext("2d")

    if (!context) return

    context.putImageData(image, 0, 0)

    if (guides) {

      context.strokeStyle = "#70e8f4"

      context.lineWidth = Math.max(1, image.width / 650)

      for (let i = 1; i < 9; i++) {

        const y = image.height * i / 9

        context.beginPath()

        context.moveTo(0, y)

        context.lineTo(image.width, y)

        context.stroke()

      }

    }

    if (point) {

      context.strokeStyle = "#fff"

      context.lineWidth = 2

      context.beginPath()

      context.moveTo(point.x - 7, point.y)

      context.lineTo(point.x + 7, point.y)

      context.moveTo(point.x, point.y - 7)

      context.lineTo(point.x, point.y + 7)

      context.stroke()

    }

    objects?.forEach(({ box }, index) => {

      const [x1, y1, x2, y2] = box

      context.lineWidth = Math.max(2, image.width / 350)

      context.strokeStyle = "#f8e8a2"

      context.strokeRect(x1, y1, x2 - x1, y2 - y1)

      context.fillStyle = "#f8e8a2"

      context.fillRect(x1, y1, 27, 26)

      context.fillStyle = "#172741"

      context.font = "bold 17px system-ui"

      context.fillText(String(index + 1), x1 + 5, y1 + 19)

    })

  }, [image, guides, point, objects])

  return <figure className="viewport">

    <figcaption>{name}</figcaption>

    <canvas ref={ref} aria-label={name} width={image.width} height={image.height}

      className={onProbe ? "probe" : undefined} onClick={onProbe} onKeyDown={onProbeKey}

      tabIndex={onProbeKey ? 0 : undefined} aria-describedby={onProbeKey ? "probe-help" : undefined} />

  </figure>

}

function filledOverlay(pair: Pair, initial: Float32Array, output: Float32Array) {
  const map = new ImageData(pair.width, pair.height)
  for (let i = 0; i < initial.length; i++) {
    const p = 4 * i
    const inferred = !Number.isFinite(initial[i]) && Number.isFinite(output[i])
    for (let c = 0; c < 3; c++) map.data[p + c] = inferred ? [254, 204, 83][c] : pair.left.data[p + c] * 0.43
    map.data[p + 3] = 255
  }
  return map
}
function DisparityExperiments({ pair, stereo, bm, filled, refined, onCompare, onRefine, busy }: {
  pair: Pair; stereo: Stereo; bm: Stereo | null; filled: Stereo | null; refined: Stereo | null
  onCompare: () => void; onRefine: () => void; busy: boolean

}) {

  const truth = pair.truth

  const evaluation = useMemo(() => truth ? evaluateDisparity(stereo.disparity, truth) : null, [stereo, truth])

  const bmEvaluation = useMemo(() => truth && bm ? evaluateDisparity(bm.disparity, truth) : null, [bm, truth])

  const refinementEvaluation = useMemo(() => truth && refined ? evaluateDisparity(refined.disparity, truth) : null, [refined, truth])
  const fillingEvaluation = useMemo(() => truth && filled ? evaluateDisparity(filled.disparity, truth) : null, [filled, truth])

  const comparison = useMemo(() => {

    const limits: [number, number] = [0, stereo.search - 1]

    return {

      sgbm: renderMap(stereo.disparity, pair, limits),

      bm: bm ? renderMap(bm.disparity, pair, limits) : null,

      filled: filled ? renderMap(filled.disparity, pair, limits) : null,
      refined: refined ? renderMap(refined.disparity, pair, limits) : null,
      filledMask: refined ? filledOverlay(pair, stereo.disparity, refined.disparity) : null,
      refinementError: refinementEvaluation ? renderMap(refinementEvaluation.error, pair, [0, 3]) : null,

      truth: truth ? renderMap(truth, pair, limits) : null,

      errors: evaluation ? renderMap(evaluation.error, pair, [0, 3]) : null,

    }

  }, [pair, stereo, bm, filled, refined, truth, evaluation, refinementEvaluation])

  const rows = [{ name: "StereoSGBM", result: stereo, metrics: evaluation }]

  if (bm) rows.push({ name: "StereoBM", result: bm, metrics: bmEvaluation })

  if (filled) rows.push({ name: "SGBM + simple filling", result: filled, metrics: fillingEvaluation })
  if (refined) rows.push({ name: "CNN refinement", result: refined, metrics: refinementEvaluation })
  const regionMetrics = useMemo(() => {
    if (!truth || !filled || !refined) return null
    const masks = stereoReferenceMasks(stereo.disparity)
    return [
      {name:"StereoSGBM", result:stereo},
      {name:"SGBM + simple filling", result:filled},
      {name:"CNN refinement", result:refined},
    ].map(({name, result}) => ({
      name,
      valid: evaluateDisparity(result.disparity, truth, masks.valid, pair.calibration),
      empty: evaluateDisparity(result.disparity, truth, masks.empty, pair.calibration),
    }))
  }, [truth, stereo, filled, refined, pair.calibration])
  const pairIsCustom = pair.source === "Custom stereo pair"

  const percent = (value: number | null | undefined) => value == null ? "—" : (100 * value).toFixed(1) + "%"

  const pixels = (value: number | null | undefined) => value == null ? "—" : value.toFixed(2) + " px"

  return <section className="experiment" aria-label="Disparity evaluation and comparison">

    <div className="experiment-heading">

      <div><h3>Benchmark and compare</h3><p>Compare the disparity estimates, reference errors, and CPU matching time.</p></div>

      <div className="experiment-actions">
        <button className="secondary" disabled={busy || !!bm} type="button" onClick={onCompare}>
          {bm ? "StereoBM computed" : "Compare with StereoBM"}
        </button>
        <button className="primary" disabled={busy || !!refined} type="button" onClick={onRefine}>
          {refined ? "CNN refinement computed" : "Run trained CNN"}
        </button>
      </div>

    </div>

    {pairIsCustom && <p className="figure-note">The CNN was trained on Middlebury scenes. Refinement may be unreliable on unfamiliar scenes, particularly with missing calibration or vertical misalignment.</p>}

    {comparison.truth && comparison.errors ? <>

      <div className="comparison">

        <Viewport name="Middlebury ground truth" image={comparison.truth.swatch} />

        <Viewport name="StereoSGBM absolute error" image={comparison.errors.swatch} />

      </div>

      <div className="evaluation-legends">

        <div className="legend"><span>0 px</span><span className="ramp" /><span>{stereo.search - 1} px</span></div>

        <div className="legend"><span>0 error</span><span className="ramp" /><span>3+ px</span></div>

      </div>

    </> : <p className="figure-note">Reference disparity is unavailable for this pair. You can still compare coverage and runtime.</p>}

    {comparison.bm && <>

      <div className="comparison algorithm-comparison">

        <Viewport name="StereoBM (9 × 9)" image={comparison.bm.swatch} />

        <Viewport name="StereoSGBM (5 × 5)" image={comparison.sgbm.swatch} />

      </div>

      <div className="legend comparison-legend"><span>0 px</span><span className="ramp" /><span>{stereo.search - 1} px · shared scale</span></div>

    </>}

    {comparison.refined && <>
      <div className="comparison algorithm-comparison">
        <Viewport name="SGBM simple filling" image={comparison.filled!.swatch} />
        <Viewport name="Learned CNN refinement" image={comparison.refined.swatch} />
      </div>
      {comparison.filledMask && <div className="inferred-mask">
        <Viewport name="Pixels inferred by CNN" image={comparison.filledMask} />
        <p className="figure-note">Yellow marks original SGBM gaps estimated by the CNN. These pixels are inferred from neighboring disparity and image context.</p>
      </div>}
      <div className="legend comparison-legend"><span>0 px</span><span className="ramp" /><span>{stereo.search - 1} px · shared scale</span></div>
      {comparison.refinementError && comparison.errors && <>
        <div className="comparison algorithm-comparison">
          <Viewport name="StereoSGBM absolute error (comparison)" image={comparison.errors.swatch} />
          <Viewport name="CNN absolute error" image={comparison.refinementError.swatch} />
        </div>
        <div className="legend comparison-legend"><span>0 error</span><span className="ramp" /><span>3+ px</span></div>
      </>}
      <p className="figure-note">The CNN estimates disparity in unmatched areas and applies learned corrections. Use the error metrics to judge the accuracy of its inferred values.</p>
      <p className="figure-note">CNN inference alone: {refined?.inferenceMs?.toFixed(0) ?? "—"} ms. The table includes the original SGBM time.</p>
      <TrainingEvidence />
    </>}
    <div className="table-wrap" tabIndex={0} aria-label="Scrollable matching performance table"><table>

      <caption>Matching performance</caption>

      <thead><tr><th scope="col">Algorithm</th><th scope="col">CPU time</th><th scope="col">{truth ? "GT coverage" : "Image coverage"}</th>

        {truth && <><th scope="col">MAE</th><th scope="col">RMSE</th><th scope="col">Bad 3 px</th></>}

      </tr></thead>

      <tbody>{rows.map(({ name, result, metrics }) => <tr key={name}>

        <th scope="row">{name}</th><td>{result.elapsedMs.toFixed(0)} ms</td>

        <td>{percent(truth ? metrics?.coverage : result.coverage)}</td>

        {truth && <><td>{pixels(metrics?.mae)}</td><td>{pixels(metrics?.rmse)}</td><td>{percent(metrics?.bad3)}</td></>}

      </tr>)}</tbody>

    </table></div>

    {regionMetrics && <div className="table-wrap fair-comparison" tabIndex={0} aria-label="Common reference region comparison">
      <table>
        <caption>Fair comparison on the same reference regions</caption>
        <thead><tr><th scope="col">Algorithm</th><th scope="col">SGBM-valid MAE / RMSE</th><th scope="col">SGBM-empty MAE / RMSE</th>
          {pair.calibration && <><th scope="col">Valid depth MAE / RMSE</th><th scope="col">Empty depth MAE / RMSE</th></>}
        </tr></thead>
        <tbody>{regionMetrics.map(row => <tr key={row.name}>
          <th scope="row">{row.name}</th><td>{pixels(row.valid.mae)} / {pixels(row.valid.rmse)}</td>
          <td>{pixels(row.empty.mae)} / {pixels(row.empty.rmse)}</td>
          {pair.calibration && <>
            <td>{row.valid.depthMae == null ? "—" : row.valid.depthMae.toFixed(3) + " / " + row.valid.depthRmse!.toFixed(3) + " m"}</td>
            <td>{row.empty.depthMae == null ? "—" : row.empty.depthMae.toFixed(3) + " / " + row.empty.depthRmse!.toFixed(3) + " m"}</td>
          </>}
        </tr>)}</tbody>
      </table>
      <p className="figure-note">Original SGBM has no estimate in its missing region. All three methods are evaluated over the identical reference masks.</p>
    </div>}

    {evaluation && <p className="figure-note">MAE and RMSE use matched reference pixels. Bad 3 px counts errors above 3 working-image pixels and missing estimates over all valid reference pixels. Coverage is the fraction of reference pixels with estimates. Error-map colors saturate at 3 px.</p>}

    <p className="figure-note">Both classical methods use the same disparity search range. CNN time includes StereoSGBM matching and refinement. Runtime initialization is excluded.</p>

  </section>

}



export default function Lab() {

  const [pair, setPair] = useState<Pair | null>(null)

  const [selection, setSelection] = useState<string>("motorcycle")

  const [stage, setStage] = useState<Stage>("alignment")

  const [guides, setGuides] = useState(false)

  const [alignment, setAlignment] = useState<Alignment | null>(null)

  const [uploads, setUploads] = useState(false)

  const [busy, setBusy] = useState("Loading sample scene…")

  const [error, setError] = useState("")

  const [stereo, setStereo] = useState<Stereo | null>(null)

  const [bm, setBm] = useState<Stereo | null>(null)

  const [filled, setFilled] = useState<Stereo | null>(null)
  const [refined, setRefined] = useState<Stereo | null>(null)
  const [depthSource, setDepthSource] = useState<"sgbm" | "refined">("sgbm")

  const [objects, setObjects] = useState<ObjectReading[] | null>(null)

  const [mapped, setMapped] = useState<{ swatch: ImageData; low: number; high: number } | null>(null)

  const [point, setPoint] = useState<Point | null>(null)

  const [unitMode, setUnitMode] = useState<"metres" | "relative">("metres")

  const worker = useRef<Worker | null>(null)

  const active = useRef(false)

  const locked = useRef(false)



  function acceptPair(next: Pair, selected: string) {

    setPair(next)

    setAlignment(null)

    setSelection(selected)

    setUploads(false)

    setStage("alignment")

    setStereo(null)

    setBm(null)

    setFilled(null)
    setRefined(null)
    setDepthSource("sgbm")

    setObjects(null)

    setMapped(null)

    setPoint(null)

    setUnitMode(next.calibration ? "metres" : "relative")

  }



  useEffect(() => {

    let current = true

    active.current = true

    loadScene(scenes[0]).then(next => {

      if (current) acceptPair(next, scenes[0].id)

    }).catch(reason => {

      if (current) setError(reason.message)

    }).finally(() => {

      if (current) setBusy("")

    })

    return () => {

      current = false

      active.current = false

      worker.current?.terminate()

      worker.current = null

    }

  }, [])



  async function operate(message: string, task: () => Promise<void>) {

    if (locked.current) return

    locked.current = true

    setBusy(message)

    setError("")

    try { await task() }

    catch (reason) {

      if (active.current) setError(reason instanceof Error ? reason.message : String(reason))

    } finally {

      if (active.current) setBusy("")

      locked.current = false

    }

  }



  function send<T>(payload: object) {

    return new Promise<T>((resolve, reject) => {

      const client = worker.current ?? new Worker("/vision-worker.js", { type: "module" })

      worker.current = client

      client.onmessage = ({ data }) => data.error ? reject(new Error(data.error)) : resolve(data.result)

      client.onerror = event => {

        client.terminate()

        worker.current = null

        reject(new Error(event.message || "The browser could not start image processing."))

      }

      client.postMessage(payload)

    })

  }



  async function openStage(next: Stage) {

    if (!pair || busy) return

    await operate(next === "objects" ? "Recognizing objects…" : "Matching stereo images on CPU…", async () => {

      setPoint(null)

      if (next === "alignment") { setStage(next); return }

      let computed = stereo

      if (!computed) {

        computed = await send<Stereo>({ kind: "stereo", width: pair.width, height: pair.height,

          left: pair.left.data, right: pair.right.data, calibration: pair.calibration })

        setStereo(computed)

      }

      const depthResult = depthSource === "refined" && refined ? refined : computed

      if (next === "objects") {

        if (!objects) {

          setObjects(await send<ObjectReading[]>({ kind: "objects", width: pair.width, height: pair.height,

            left: pair.left.data, depth: depthResult.depth, calibration: pair.calibration }))

        }

      } else {

        const values = next === "disparity" ? computed.disparity : depthResult.depth

        setMapped(renderMap(values, pair, next === "disparity" && pair.truth ? [0, computed.search - 1] : undefined))

      }

      setStage(next)

    })

  }



  async function compareAlgorithms() {

    if (!pair || !stereo || bm || busy) return

    await operate("Computing StereoBM on CPU…", async () => {

      setBm(await send<Stereo>({ kind: "stereo", algorithm: "bm", width: pair.width, height: pair.height,

        left: pair.left.data, right: pair.right.data, calibration: pair.calibration }))

    })

  }

  async function runRefinement() {
    if (!pair || !stereo || refined || busy) return
    await operate("Running the trained disparity refinement model…", async () => {
      const result = await send<{filled: Stereo; refined: Stereo}>({ kind: "refine", width: pair.width, height: pair.height,
        left: pair.left.data, disparity: stereo.disparity, search: stereo.search, calibration: pair.calibration })
      setFilled({ ...result.filled, elapsedMs: stereo.elapsedMs + result.filled.elapsedMs })
      setRefined({ ...result.refined, elapsedMs: stereo.elapsedMs + result.refined.elapsedMs })
    })
  }
  async function changeDepthSource(next: "sgbm" | "refined") {
    if (!pair || !stereo || next === depthSource || busy) return
    const result = next === "refined" ? refined : stereo
    if (!result) return
    if (stage === "objects") {
      await operate("Updating object distances…", async () => {
        const detections = await send<ObjectReading[]>({ kind: "objects", width: pair.width, height: pair.height,
          left: pair.left.data, depth: result.depth, calibration: pair.calibration })
        setObjects(detections)
        setDepthSource(next)
      })
    } else {
      setDepthSource(next)
      setObjects(null)
      setPoint(null)
      setMapped(renderMap(result.depth, pair))
    }
  }

  async function addPair(event: FormEvent<HTMLFormElement>) {

    event.preventDefault()

    const form = new FormData(event.currentTarget)

    await operate("Opening your stereo pair…", async () => {

      const left = form.get("left"), right = form.get("right"), file = form.get("calibration")

      if (!(left instanceof File) || !(right instanceof File) || !left.size || !right.size) {

        throw new Error("Choose a left image and a right image.")

      }

      await Promise.all([validateImageUpload(left), validateImageUpload(right)])
      const text = await readCalibrationUpload(file)

      const next = await makePair(left.name.replace(/\.[^.]+$/, ""), "Custom stereo pair", left, right, text)

      acceptPair(next, "custom")

      setBusy("Checking horizontal alignment…")
      try {
        setAlignment(await send<Alignment>({kind:"alignment", left:next.left.data, right:next.right.data,
          width:next.width, height:next.height, calibration:next.calibration}))
      } catch {
        setAlignment({status:"uncertain",matches:0,median:null,signed:null,p90:null})
      }

    })

  }



  function probe(event: MouseEvent<HTMLCanvasElement>) {

    if (!pair) return

    const bounds = event.currentTarget.getBoundingClientRect()

    setPoint({ x: Math.min(pair.width - 1, Math.floor((event.clientX - bounds.left) * pair.width / bounds.width)),

      y: Math.min(pair.height - 1, Math.floor((event.clientY - bounds.top) * pair.height / bounds.height)) })

  }



  function probeKey(event: KeyboardEvent<HTMLCanvasElement>) {

    if (!pair) return

    const directions: Record<string, [number, number]> = {

      ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1],

    }

    const move = directions[event.key]

    if (!move && event.key !== "Enter") return

    event.preventDefault()

    const origin = point ?? { x: Math.floor(pair.width / 2), y: Math.floor(pair.height / 2) }

    const step = event.shiftKey ? 10 : 1

    setPoint({

      x: Math.max(0, Math.min(pair.width - 1, origin.x + (move?.[0] ?? 0) * step)),

      y: Math.max(0, Math.min(pair.height - 1, origin.y + (move?.[1] ?? 0) * step)),

    })

  }

  const activeDepth = depthSource === "refined" && refined ? refined : stereo

  const relative = stage === "depth" && unitMode === "relative"

  const divisor = relative && pair?.calibration ? activeDepth?.reference ?? 1 : 1

  const unit = stage === "disparity" ? "px" : relative ? "× median" : "m"

  const probeValue = point && pair && stereo && activeDepth
    ? (stage === "disparity" ? stereo.disparity : activeDepth.depth)[point.y * pair.width + point.x] / divisor

    : null

  const nextStage = stages[stages.findIndex(item => item.id === stage) + 1]



  return <>

    <header className="topbar">

      <div className="brand"><span className="brand-icon" aria-hidden="true"><i /><i /></span> Stereo Depth Lab</div>

      <span className="topnote">Computer vision <span>/</span> Sujet 23</span>

    </header>

    <main>

      <section className="intro">

        <h1>Two views.<br className="mobile-break" /> One scene.</h1>

        <p>Compare a stereo pair, recover depth, and measure the objects you see.</p>

      </section>

      <div className="workbench">

        <aside className="sidebar" aria-label="Scene controls">

          <h2>Scenes</h2>

          <div className="scene-list">

            {scenes.map(scene => <button key={scene.id} className="scene" disabled={!!busy}

              aria-pressed={selection === scene.id} onClick={() =>

                operate("Loading " + scene.name + "…", async () => acceptPair(await loadScene(scene), scene.id))}>

              <span className={"thumb " + scene.id} aria-hidden="true" />

              <span><strong>{scene.name}</strong><small>{scene.detail}</small></span>

            </button>)}

            {selection === "custom" && <div className="current-upload">Your uploaded pair</div>}

          </div>

          <button className="upload-toggle" type="button" aria-expanded={uploads} disabled={!!busy}

            onClick={() => { setUploads(!uploads); setError("") }}>

            <span aria-hidden="true">{uploads ? "−" : "+"}</span> {uploads ? "Close upload" : "Upload stereo pair"}

          </button>

          {uploads && <form onSubmit={addPair} className="upload-form">

            <p>Use rectified images up to 20 MB each. Files stay on this device.</p>
            <label>Left image <input required name="left" type="file" accept={imageAccept} /></label>
            <label>Right image <input required name="right" type="file" accept={imageAccept} /></label>

            <label>Calibration <small>(optional)</small><input name="calibration" type="file" accept=".txt,text/plain" /></label>

            <button type="submit" className="primary" disabled={!!busy}>Open pair</button>

          </form>}

          <div className="scene-meta">

            <span className="section-label">Active pair</span>

            <strong>{pair?.name ?? "—"}</strong>

            <span>{pair ? pair.source : "Choose a scene"}</span>

            {pair && <span>{pair.width} × {pair.height} working pixels</span>}

          </div>

        </aside>

        <section className="analysis" aria-label="Stereo analysis" aria-busy={!!busy}>

          <nav className="stages" aria-label="Analysis stages">

            {stages.map((item, index) => <button key={item.id} onClick={() => void openStage(item.id)}

              disabled={!pair || !!busy} aria-current={stage === item.id ? "step" : undefined}>

              <span>{String(index + 1).padStart(2, "0")}</span>{item.name}

            </button>)}

          </nav>

          <div className="panel">

            <div className="panel-heading">

              <div><h2>{stages.find(item => item.id === stage)?.name}</h2><p>{stageCopy[stage]}</p></div>

              {stage === "alignment" && pair && <label className="toggle"><input type="checkbox" checked={guides}

                onChange={event => setGuides(event.target.checked)} /> Scanlines</label>}

              {(stage === "depth" || stage === "objects") && refined && <label className="toggle">Depth source
                <select value={depthSource} disabled={!!busy} onChange={event => void changeDepthSource(event.target.value as "sgbm" | "refined")}>
                  <option value="sgbm">StereoSGBM</option><option value="refined">Trained CNN</option>
                </select>
              </label>}

              {stage === "depth" && pair?.calibration && <label className="toggle">Show

                <select value={unitMode} onChange={event => setUnitMode(event.target.value as "metres" | "relative")}>

                  <option value="metres">Metres</option><option value="relative">Relative depth</option>

                </select>

              </label>}

            </div>

            {error && <p className="notice error" role="alert">{error}</p>}

            {alignment && alignment.status !== "likely-aligned" && <div className="notice alignment-warning" role="alert">
              {alignment.status === "misaligned"
                ? `Possible vertical misalignment: median absolute offset ${alignment.median?.toFixed(2)} px across ${alignment.matches} feature matches. Rectify the pair before interpreting disparity or CNN depth.`
                : "Alignment could not be verified reliably. Use the scanlines and confirm rectification before interpreting the results."}
            </div>}
            {alignment?.status === "likely-aligned" && stage === "alignment" && <p className="notice">
              Feature check: median vertical offset {alignment.median?.toFixed(2)} px across {alignment.matches} matches. Inspect the scanlines to confirm.
            </p>}

            {busy && <p className="notice progress" role="status">{busy}</p>}

            {pair ? <>

              {stage === "alignment" && <div className="comparison">

                <Viewport name="Left image" image={pair.left} guides={guides} />

                <Viewport name="Right image" image={pair.right} guides={guides} />

              </div>}

              {(stage === "disparity" || stage === "depth") && mapped && stereo && activeDepth && <>

                <div className="comparison">

                  <Viewport name="Left image" image={pair.left} point={point} />

                  <Viewport name={stage === "depth" ? "Estimated depth" : "Estimated disparity"}

                    image={mapped.swatch} point={point} onProbe={probe} onProbeKey={probeKey} />

                </div>

                <div className="measure-toolbar">

                  <div className="legend">

                    <span>{(mapped.low / divisor).toFixed(2)} {unit}</span><span className="ramp" />

                    <span>{(mapped.high / divisor).toFixed(2)} {unit}</span>

                  </div>

                  <span>{((stage === "depth" ? activeDepth.depthCoverage : stereo.coverage) * 100).toFixed(1)}% valid pixels</span>

                </div>

                <p className="sr-only" id="probe-help">Press Enter to read the center, or use arrow keys to move the probe. Hold Shift to move ten pixels.</p>

                <p className="figure-note" aria-live="polite">{point

                  ? Number.isFinite(probeValue) ? `Pixel (${point.x}, ${point.y}) · ${probeValue!.toFixed(2)} ${unit}` : "No estimate at this pixel."

                  : "Select a point on the map to read its value. Dark areas have no estimate."}</p>

                {stage === "depth" && relative && <p className="figure-note">A value of 1 equals the scene median. {pair.calibration ? "" : "The estimate uses inverse disparity because calibration is missing."}</p>}

                {stage === "disparity" && <DisparityExperiments pair={pair} stereo={stereo} bm={bm} filled={filled} refined={refined} onCompare={() => void compareAlgorithms()} onRefine={() => void runRefinement()} busy={!!busy} />}

                {stage === "depth" && (pair.calibration

                  ? <PointCloud key={pair.name + depthSource} image={pair.left} depth={activeDepth.depth} calibration={pair.calibration} />

                  : <section className="experiment"><h3>3D point cloud</h3><p className="figure-note">Provide a valid stereo calibration file to reconstruct metric 3D points. Relative depth remains available above.</p></section>)}

              </>}

              {stage === "objects" && objects && <>

                <Viewport name="Detected objects in the left image" image={pair.left} objects={objects} />

                {objects.length ? <div className="table-wrap"><table>

                  <caption>Object measurements</caption>

                  <thead><tr><th scope="col">Object</th><th scope="col">Confidence</th><th scope="col">Mask coverage</th>

                    <th scope="col">{pair.calibration ? "Median 3D distance" : "Relative depth"}</th></tr></thead>

                  <tbody>{objects.map((object, index) => <tr key={index}><th scope="row">{index + 1}. {object.label}</th>

                    <td>{(object.confidence * 100).toFixed(0)}%</td><td>{(object.coverage * 100).toFixed(0)}%</td>

                    <td>{object.distance === null ? "Insufficient depth" : `${object.distance.toFixed(2)} ${pair.calibration ? "m" : "× median"}`}</td>

                  </tr>)}</tbody>

                </table></div> : <p className="notice">No supported objects were detected in this view. Try the Motorcycle scene.</p>}

              </>}

            </> : <div className="empty-view">Select a sample or upload a stereo pair to start.</div>}

            <footer className="panel-footer">

              <span>{pair ? pair.calibration ? "Metric calibration available" : "Relative measurements" : "Stereo pair required"}</span>

              {nextStage && <button className="primary" disabled={!!busy || !pair}

                onClick={() => void openStage(nextStage.id)}>{{ disparity: "Compute disparity", depth: "View depth",

                  objects: "Recognize objects", alignment: "View alignment" }[nextStage.id]}</button>}

            </footer>

          </div>

        </section>

      </div>

      <footer className="site-footer">

        <span>Depth estimation and 3D vision</span>

        <a href="https://vision.middlebury.edu/stereo/data/scenes2014/">Middlebury Stereo 2014</a>

      </footer>

    </main>

  </>

}
