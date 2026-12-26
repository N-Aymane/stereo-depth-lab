"use client"

import { useEffect, useState } from "react"

type Epoch = { epoch: number; train_masked_l1: number; validation_mae_px: number; validation_bad3: number }
type TrainingReport = {
  model: string
  parameters: number
  training_device: string
  epochs: number
  best_epoch: number
  train_scenes: string[]
  validation_scenes: string[]
  holdout_scenes: string[]
  history: Epoch[]
}

export default function TrainingEvidence() {
  const [report, setReport] = useState<TrainingReport | null>(null)
  const [error, setError] = useState(false)
  useEffect(() => {
    let current = true
    fetch("/models/disparity-refiner-report.json")
      .then(response => {
        if (!response.ok) throw new Error("Training report unavailable")
        return response.json() as Promise<TrainingReport>
      })
      .then(data => { if (current) setReport(data) })
      .catch(() => { if (current) setError(true) })
    return () => { current = false }
  }, [])

  return <details className="training-evidence">
    <summary>Training evidence</summary>
    {error ? <p className="figure-note">The saved training report could not be loaded.</p>
      : !report ? <p className="figure-note" role="status">Loading training history…</p>
      : <>
        <p className="figure-note">{report.model} · {report.parameters.toLocaleString()} trainable parameters · {report.epochs} epochs · selected epoch {report.best_epoch}</p>
        <dl className="training-splits">
          <div><dt>Training scenes</dt><dd>{report.train_scenes.join(", ")}</dd></div>
          <div><dt>Validation scenes</dt><dd>{report.validation_scenes.join(", ")}</dd></div>
          <div><dt>Held-out demo scenes</dt><dd>{report.holdout_scenes.join(", ")}</dd></div>
        </dl>
        <div className="table-wrap" tabIndex={0} aria-label="Training history">
          <table>
            <caption>Recorded training and validation metrics</caption>
            <thead><tr><th scope="col">Epoch</th><th scope="col">Masked L1 loss</th><th scope="col">Val. MAE</th><th scope="col">Val. Bad 3 px</th></tr></thead>
            <tbody>{report.history.map(row => <tr key={row.epoch}>
              <th scope="row">{row.epoch}</th><td>{row.train_masked_l1.toFixed(4)}</td>
              <td>{row.validation_mae_px.toFixed(2)} px</td><td>{(row.validation_bad3 * 100).toFixed(1)}%</td>
            </tr>)}</tbody>
          </table>
        </div>
        <p className="figure-note">The recorded validation metrics select the deployed checkpoint. Motorcycle and Piano are excluded from training and validation.</p>
        <p className="figure-note"><a href="/models/disparity-refiner-report.json" download>Download the training report (JSON)</a></p>
      </>}
  </details>
}
