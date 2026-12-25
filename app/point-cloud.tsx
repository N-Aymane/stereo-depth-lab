"use client"

import { useEffect, useMemo, useRef, useState } from "react"
import type { PointerEvent } from "react"
import type { Calibration } from "./data"

type CloudPoint = { x: number; y: number; z: number; color: string }

export function buildCloud(image: ImageData, depth: Float32Array, calibration: Calibration) {
  const { width, height, data } = image
  const stride = Math.max(1, Math.ceil(Math.sqrt(width * height / 16000)))
  const samples: CloudPoint[] = []
  for (let y = 0; y < height; y += stride) {
    for (let x = 0; x < width; x += stride) {
      const index = y * width + x, z = depth[index]
      if (!Number.isFinite(z) || z <= 0) continue
      const offset = 4 * index
      samples.push({
        x: (x - calibration.cx) * z / calibration.fx,
        y: (y - calibration.cy) * z / calibration.fy,
        z, color: `rgb(${data[offset]}, ${data[offset + 1]}, ${data[offset + 2]})`,
      })
    }
  }
  if (!samples.length) return { points: [], clipped: 0 }
  const sortedDepth = samples.map(point => point.z).sort((a, b) => a - b)
  const limit = sortedDepth[Math.floor((sortedDepth.length - 1) * 0.98)]
  const points = samples.filter(point => point.z <= limit)
  const center = points.reduce((total, point) => ({
    x: total.x + point.x, y: total.y + point.y, z: total.z + point.z,
  }), { x: 0, y: 0, z: 0 })
  center.x /= points.length
  center.y /= points.length
  center.z /= points.length
  for (const point of points) {
    point.x -= center.x
    point.y -= center.y
    point.z -= center.z
  }
  return { points, clipped: samples.length - points.length }
}

export default function PointCloud({ image, depth, calibration }: {
  image: ImageData; depth: Float32Array; calibration: Calibration
}) {
  const cloud = useMemo(() => buildCloud(image, depth, calibration), [image, depth, calibration])
  const [yaw, setYaw] = useState(-20)
  const [pitch, setPitch] = useState(12)
  const [zoom, setZoom] = useState(1)
  const canvas = useRef<HTMLCanvasElement>(null)
  const drag = useRef<{ x: number; y: number } | null>(null)
  useEffect(() => {
    const element = canvas.current
    if (!element) return
    const ctx = element.getContext("2d")
    if (!ctx) return
    function draw() {
      if (!element || !ctx) return
      const bounds = element.getBoundingClientRect()
      const ratio = Math.min(window.devicePixelRatio || 1, 2)
      const w = Math.round(bounds.width * ratio), h = Math.round(bounds.height * ratio)
      if (w < 1 || h < 1) return
      element.width = w
      element.height = h
      ctx.fillStyle = "#162a38"
      ctx.fillRect(0, 0, w, h)
      const theta = yaw * Math.PI / 180, phi = pitch * Math.PI / 180
      const a = Math.cos(theta), b = Math.sin(theta), c = Math.cos(phi), d = Math.sin(phi)
      const projected = cloud.points.map(point => {
        const x = point.x * a + point.z * b
        const z = -point.x * b + point.z * a
        return { x, y: point.y * c - z * d, z: point.y * d + z * c, color: point.color }
      }).sort((p, q) => q.z - p.z)
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity
      for (const point of projected) {
        minX = Math.min(minX, point.x)
        maxX = Math.max(maxX, point.x)
        minY = Math.min(minY, point.y)
        maxY = Math.max(maxY, point.y)
      }
      const centerX = (minX + maxX) / 2, centerY = (minY + maxY) / 2
      const scale = 0.86 * zoom * Math.min(w / Math.max(1e-6, maxX - minX), h / Math.max(1e-6, maxY - minY))
      const size = Math.max(2 * ratio, Math.min(5 * ratio, w / 180 * zoom))
      for (const point of projected) {
        ctx.fillStyle = point.color
        ctx.fillRect(w / 2 + (point.x - centerX) * scale, h / 2 + (point.y - centerY) * scale, size, size)
      }
    }
    draw()
    const observer = new ResizeObserver(draw)
    observer.observe(element)
    return () => observer.disconnect()
  }, [cloud, yaw, pitch, zoom])

  function rotate(event: PointerEvent<HTMLCanvasElement>) {
    if (!drag.current) return
    const deltaX = event.clientX - drag.current.x
    const deltaY = event.clientY - drag.current.y
    drag.current = { x: event.clientX, y: event.clientY }
    setYaw(previous => ((previous + deltaX * 0.6 + 540) % 360) - 180)
    setPitch(previous => Math.max(-90, Math.min(90, previous + deltaY * 0.6)))
  }

  return <section className="experiment" aria-label="3D reconstruction">
    <div className="experiment-heading">
      <div><h3>3D point cloud</h3><p>Back-projected stereo depth, colored by the left image.</p></div>
      <button type="button" className="secondary" onClick={() => { setYaw(-20); setPitch(12); setZoom(1) }}>Reset view</button>
    </div>
    {cloud.points.length ? <>
      <canvas ref={canvas} className="cloud-canvas" aria-label="Interactive 3D point cloud"
        onPointerDown={event => { drag.current = { x: event.clientX, y: event.clientY }; event.currentTarget.setPointerCapture(event.pointerId) }}
        onPointerMove={rotate} onPointerUp={() => { drag.current = null }}
        onPointerCancel={() => { drag.current = null }}
        onLostPointerCapture={() => { drag.current = null }} />
      <div className="cloud-controls">
        <label>Rotate <input type="range" min="-180" max="180" step="1" value={yaw} onChange={event => setYaw(Number(event.target.value))} /></label>
        <label>Tilt <input type="range" min="-90" max="90" step="1" value={pitch} onChange={event => setPitch(Number(event.target.value))} /></label>
        <label>Zoom <input type="range" min="0.5" max="3" step="0.05" value={zoom} onChange={event => setZoom(Number(event.target.value))} /></label>
      </div>
      <p className="figure-note">{cloud.points.length.toLocaleString()} sampled surface points · metric camera coordinates · {cloud.clipped} farthest samples clipped for viewing. Drag the scene to rotate.</p>
    </> : <p className="notice">There are no valid depth points to reconstruct.</p>}
  </section>
}

