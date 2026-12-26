import { createServer } from "node:http"
import { readFile, writeFile } from "node:fs/promises"
import { createRequire } from "node:module"
import { resolve, sep, extname } from "node:path"
import assert from "node:assert/strict"

const require = createRequire(import.meta.url)
let playwright
try { playwright = require("playwright") }
catch { playwright = createRequire(resolve(".scratch/package.json"))("playwright") }

const root = resolve("out")
const headers = Object.fromEntries(JSON.parse(await readFile("vercel.json", "utf8")).headers[0].headers.map(item => [item.key,item.value]))
const mime = {".html":"text/html",".js":"text/javascript",".mjs":"text/javascript",".css":"text/css",
  ".json":"application/json",".wasm":"application/wasm",".webp":"image/webp",".txt":"text/plain"}
const server = createServer(async (req,res) => {
  try {
    const path = new URL(req.url,"http://localhost").pathname
    const file = resolve(root,"."+(path==="/" ? "/index.html" : decodeURIComponent(path)))
    if (!file.startsWith(root+sep)) throw new Error("Path outside build")
    res.writeHead(200,{...headers,"Content-Type":mime[extname(file)]||"application/octet-stream"})
    res.end(await readFile(file))
  } catch { res.writeHead(404);res.end() }
})
const suppliedUrl = process.argv[2] && process.argv[2] !== "local" ? process.argv[2] : null
if (!suppliedUrl) await new Promise(r=>server.listen(0,"127.0.0.1",r))
const url = suppliedUrl || "http://127.0.0.1:"+server.address().port
const output = process.argv[3] || "training/final-browser-test.json"
let browser
try {
  browser = await playwright.chromium.launch({
    ...(process.env.STEREO_BROWSER_PATH ? {executablePath: process.env.STEREO_BROWSER_PATH}:{}), headless:true,
  })
  const page = await browser.newPage({viewport:{width:1365,height:950}})
  await page.goto(url,{waitUntil:"domcontentloaded",timeout:90000})
  assert.equal(await page.title(),"Stereo Depth Lab")
  const report = await page.evaluate(async () => {
    const modelReport = await (await fetch("/models/disparity-refiner-report.json")).json()
    const worker = new Worker("/vision-worker.js",{type:"module"})
    function send(data) {
      return new Promise((resolve,reject)=>{
        worker.onmessage=e=>e.data.error?reject(new Error(e.data.error)):resolve(e.data.result)
        worker.onerror=e=>reject(new Error(e.message))
        worker.postMessage(data)
      })
    }
    const result = {}
    for (const scene of ["motorcycle","piano"]) {
      const base="/scenes/"+scene
      const bitmap=async side=>createImageBitmap(await (await fetch(base+"/"+side+".webp")).blob())
      const [a,b,text,truthBytes]=await Promise.all([bitmap("left"),bitmap("right"),
        fetch(base+"/calib.txt").then(r=>r.text()),fetch(base+"/ground-truth.f32").then(r=>r.arrayBuffer())])
      const ratio=Math.min(1,960/Math.max(a.width,a.height))
      const width=Math.round(a.width*ratio),height=Math.round(a.height*ratio)
      const sx=width/a.width,sy=height/a.height
      const canvas=document.createElement("canvas");canvas.width=width;canvas.height=height
      const ctx=canvas.getContext("2d",{willReadFrequently:true});ctx.imageSmoothingQuality="high"
      const pixels=image=>{ctx.clearRect(0,0,width,height);ctx.drawImage(image,0,0,width,height);return ctx.getImageData(0,0,width,height).data}
      const left=pixels(a),right=pixels(b);a.close();b.close()
      const fields=Object.fromEntries(text.trim().split("\n").map(line=>line.trim().split("=")))
      const cam=fields.cam0.replace(/[\[\]]/g,"").split(";").map(row=>row.trim().split(/\s+/).map(Number))
      const calibration={fx:cam[0][0]*sx,fy:cam[1][1]*sy,cx:(cam[0][2]+0.5)*sx-0.5,cy:(cam[1][2]+0.5)*sy-0.5,
        baseline:Number(fields.baseline)/1000,offset:Number(fields.doffs)*sx,ndisp:Number(fields.ndisp)*sx}
      const truth=new Float32Array(truthBytes)
      const raw=await send({kind:"stereo",width,height,left,right,calibration})
      const {filled,refined}=await send({kind:"refine",width,height,left,disparity:raw.disparity,search:raw.search,calibration})
      function metrics(method,subset) {
        let reference=0,estimated=0,bad=0,sum=0,squares=0,depthCount=0,depthSum=0,depthSquares=0
        for(let i=0;i<truth.length;i++){
          if(!Number.isFinite(truth[i])||truth[i]<0)continue
          const valid=Number.isFinite(raw.disparity[i])&&raw.disparity[i]>=0
          if(subset==="sgbm_valid"&&!valid||subset==="sgbm_empty"&&valid)continue
          reference++
          const d=method.disparity[i]
          if(!Number.isFinite(d)||d<0){bad++;continue}
          const delta=Math.abs(d-truth[i]);estimated++;sum+=delta;squares+=delta**2;if(delta>3)bad++
          const z=method.depth[i],gtDenom=truth[i]+calibration.offset
          if(Number.isFinite(z)&&gtDenom>0){
            const dz=Math.abs(z-calibration.fx*calibration.baseline/gtDenom)
            depthCount++;depthSum+=dz;depthSquares+=dz**2
          }
        }
        return {reference_pixels:reference,estimated_pixels:estimated,coverage:reference?estimated/reference:null,
          bad3:reference?bad/reference:null,mae_px:estimated?sum/estimated:null,rmse_px:estimated?Math.sqrt(squares/estimated):null,
          depth_mae_m:depthCount?depthSum/depthCount:null,depth_rmse_m:depthCount?Math.sqrt(depthSquares/depthCount):null,depth_evaluated_pixels:depthCount}
      }
      const methods={}
      for (const [name,method] of Object.entries({sgbm:raw,filled,refined})) {
        const objects=await send({kind:"objects",width,height,left,depth:method.depth,calibration})
        methods[name]={all:metrics(method,"all"),sgbm_valid:metrics(method,"sgbm_valid"),sgbm_empty:metrics(method,"sgbm_empty"),
          cpu_time_ms:name==="sgbm"?method.elapsedMs:raw.elapsedMs+method.elapsedMs,
          inference_ms:method.inferenceMs??null,objects}
      }
      result[scene]={width,height,search:raw.search,methods}
    }
    worker.terminate()
    return {model_sha256:modelReport.onnx_sha256,environment:location.origin.includes("127.0.0.1")?"local static production build":location.origin,
      user_agent:navigator.userAgent,metrics:result}
  })
  assert.equal(report.model_sha256,(JSON.parse(await readFile("public/models/disparity-refiner-report.json","utf8"))).onnx_sha256)
  await writeFile(output,JSON.stringify(report,null,2)+"\n")
  console.log(JSON.stringify(report,null,2))
} finally {
  await browser?.close()
  if (!suppliedUrl) server.close()
}
