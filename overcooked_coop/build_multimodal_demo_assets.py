"""Build self-contained HTML player and animated dashboard GIF from multimodal_demo_data.json."""
import argparse
import base64
import io
import json
import os
from typing import Any, Dict, List

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int) -> ImageFont.FreeTypeFont:
    for p in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _detect_key_moments(steps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    moments = []
    for i, s in enumerate(steps):
        t = s["t"]
        if i == 0:
            moments.append({"t": t, "kind": "Start", "label": f"t={t} Start", "caption": "Episode starts: initial trust wV=0.50, wL=0.50. | 回合开始：初始视觉/语言信任权重均为 0.50。"})
            continue
        prev = steps[i - 1]
        if s["queried"]:
            moments.append({"t": t, "kind": "Query", "label": f"t={t} [Q!] Query", "caption": f"Epistemic Conflict D_epi={s['D_epi']:.2f} > tau or uncertain -> Conformal Gate [Q!] fires! | 认知冲突或不确定性触发共形澄清询问 [Q!]！"})
        elif s["true_recipe"] != prev["true_recipe"]:
            r_name = "R0 (Yellow)" if s["true_recipe"] == 0 else "R1 (Green)"
            moments.append({"t": t, "kind": "Flip", "label": f"t={t} Flip->{r_name[:2]}", "caption": f"Active recipe switches to {r_name}. | 目标食谱切换为 {r_name}。"})
        elif abs(s["w_V"] - prev["w_V"]) >= 0.08:
            moments.append({"t": t, "kind": "Trust", "label": f"t={t} Trust Shift", "caption": f"FOV evidence updates online trust: wV={s['w_V']:.2f}, wL={s['w_L']:.2f}. | 视野物理证据触发在线信任更新：视觉={s['w_V']:.2f}，语言={s['w_L']:.2f}。"})
        elif s["reward"] >= 19.0:
            moments.append({"t": t, "kind": "Delivery", "label": f"t={t} +20 Soup!", "caption": f"Valid soup delivered (+20)! Cum score={s['cum_reward']:.0f}. | 成功交付正确汤品 (+20)，累计得分 {s['cum_reward']:.0f}。"})
    # Deduplicate close non-query moments, keep up to 14
    filtered = []
    for m in moments:
        if m["kind"] in ("Start", "Query", "Delivery") or not filtered or (m["t"] - filtered[-1]["t"] >= 10):
            filtered.append(m)
    return filtered[:14]


def _reencode_b64_jpeg(png_b64: str, quality: int = 80) -> str:
    img = Image.open(io.BytesIO(base64.b64decode(png_b64))).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_html(data: Dict[str, Any], out_html: str, share_mode: bool = False) -> None:
    moments = _detect_key_moments(data["steps"])
    payload = dict(data)
    payload["key_moments"] = moments
    if share_mode:
        comp_steps = []
        for i, s in enumerate(data["steps"]):
            ns = dict(s)
            is_key = (
                i == 0
                or s["queried"]
                or s["reward"] >= 19.0
                or (i > 0 and s["true_recipe"] != data["steps"][i - 1]["true_recipe"])
                or (i > 0 and abs(s["w_V"] - data["steps"][i - 1]["w_V"]) >= 0.08)
            )
            if (i % 4 == 0) or is_key:
                ns["kitchen_b64"] = _reencode_b64_jpeg(s["kitchen_b64"], quality=75)
                ns["fov_b64"] = _reencode_b64_jpeg(s["fov_b64"], quality=75)
            else:
                ns["kitchen_b64"] = ""
                ns["fov_b64"] = ""
            comp_steps.append(ns)
        payload["steps"] = comp_steps
    json_str = json.dumps(payload, separators=(",", ":"))
    img_mime = "image/jpeg" if share_mode else "image/png"
    banner_html = (
        '<div style="background:#0f172a;border:1px solid #334155;border-left:4px solid #10b981;border-radius:8px;padding:10px 14px;margin-bottom:12px;font-size:12.5px;line-height:1.5;color:#cbd5e1;">'
        '<b>How to Read This Demo:</b> Real-time OvercookedV2 multimodal coordination under a 30%-noisy unseen partner (<i>demo_cook_simple</i>, <i>Heldout-Noisy</i>, seed=6000). '
        '<b>CoopSync (Epistemic)</b> scores <b>+80</b> (4 valid / 0 bad soups, 3 <code>[Q!]</code> queries) vs. same-seed <b>RNN-FCP</b> (<b>-20</b>, 0 valid / 1 bad).<br/>'
        '<b>使用说明：</b>部分可观测双人协作厨房（30% 噪声未知队友）：<b>CoopSync</b> 融合局部视觉 <i>b<sup>V</sup></i> 与伙伴语言 <i>b<sup>L</sup></i>，在认知冲突 <i>D<sub>epi</sub></i> 超阈值时触发共形澄清 <code>[Q!]</code> 并通过视野证据在线调整信任权重 <i>(w<sub>V</sub>, w<sub>L</sub>)</i>。点击下方关键时刻按钮或拖动进度条即可交互查看。'
        '</div>'
    ) if share_mode else ""

    html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>CoopSync Multimodal Dynamic Process Demo</title>
<style>
  :root { --bg:#0b1120; --card:#111827; --border:#1f2937; --text:#f1f5f9; --muted:#94a3b8; --green:#10b981; --blue:#38bdf8; --yellow:#facc15; --red:#f87171; --purple:#a78bfa; }
  * { box-sizing:border-box; margin:0; padding:0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
  body { background:var(--bg); color:var(--text); padding:16px; max-width:1320px; margin:0 auto; }
  .topbar { display:flex; justify-content:space-between; align-items:center; background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px 18px; margin-bottom:12px; flex-wrap:wrap; gap:10px; }
  .title { font-size:18px; font-weight:700; }
  .sub { font-size:12px; color:var(--muted); margin-top:2px; }
  .scorebox { display:flex; gap:14px; align-items:center; font-size:13px; }
  .pill { padding:4px 10px; border-radius:6px; font-weight:700; }
  .pill-cs { background:rgba(16,185,129,0.18); color:var(--green); border:1px solid var(--green); }
  .pill-fcp { background:rgba(56,189,248,0.14); color:var(--blue); border:1px solid #1d4ed8; }
  .grid { display:grid; grid-template-columns: 1.05fr 1.15fr; gap:12px; }
  @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px; }
  .card-title { font-size:12px; text-transform:uppercase; letter-spacing:0.06em; color:var(--muted); margin-bottom:8px; font-weight:700; display:flex; justify-content:space-between; }
  .views { display:flex; gap:12px; align-items:flex-start; }
  .view-box { text-align:center; }
  .view-box img { border-radius:6px; border:1px solid #334155; image-rendering:pixelated; display:block; }
  .view-lbl { font-size:11px; color:var(--muted); margin-top:4px; }
  .speech { margin-top:10px; background:#0f172a; border:1px solid #334155; border-radius:8px; padding:10px; min-height:76px; }
  .badge { display:inline-block; font-size:10px; font-weight:700; padding:2px 6px; border-radius:4px; margin-right:6px; }
  .b-honest { background:rgba(16,185,129,0.2); color:var(--green); }
  .b-corrupt { background:rgba(248,113,113,0.22); color:var(--red); }
  .b-silent { background:rgba(148,163,184,0.2); color:var(--muted); }
  .b-query { background:rgba(250,204,21,0.22); color:var(--yellow); }
  .bars { margin-top:10px; display:flex; flex-direction:column; gap:8px; }
  .bar-row { display:grid; grid-template-columns: 115px 1fr 90px; align-items:center; gap:8px; font-size:12px; }
  .bar-track { height:14px; background:#1e293b; border-radius:7px; overflow:hidden; display:flex; }
  .bar-r0 { background:var(--yellow); transition:width 0.08s; }
  .bar-r1 { background:var(--green); transition:width 0.08s; }
  canvas { width:100%; height:150px; background:#0f172a; border:1px solid #1e293b; border-radius:8px; display:block; }
  .controls { margin-top:12px; background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px; }
  .ctrl-row { display:flex; align-items:center; gap:10px; flex-wrap:wrap; }
  button { background:#1e293b; color:var(--text); border:1px solid #334155; border-radius:6px; padding:6px 11px; font-size:12px; cursor:pointer; font-weight:600; }
  button:hover { background:#334155; }
  button.active { background:#059669; border-color:var(--green); }
  input[type=range] { flex:1; min-width:200px; accent-color:var(--green); }
  .moments { display:flex; flex-wrap:wrap; gap:6px; margin-top:10px; }
  .m-btn { font-size:11px; padding:4px 8px; background:#0f172a; }
  .caption { margin-top:8px; font-size:12px; color:#cbd5e1; background:#0f172a; padding:7px 10px; border-radius:6px; border-left:3px solid var(--green); }
</style>
</head>
<body>
<div class="topbar">
  <div>
    <div class="title">CoopSync Multimodal Dynamic Process — Interactive Episode Player</div>
    <div class="sub" id="metaLine"></div>
  </div>
  <div class="scorebox">
    <span class="pill pill-cs" id="csScore">CoopSync: 0</span>
    <span class="pill pill-fcp" id="fcpScore">Same-Seed RNN-FCP: 0</span>
  </div>
</div>
__SHARE_BANNER__
<div class="grid">
  <div class="card">
    <div class="card-title"><span>Visual Observation &amp; Partner Speech</span><span id="stepBadge">t = 0 / 399</span></div>
    <div class="views">
      <div class="view-box"><img id="kitchenImg" width="320" height="200"/><div class="view-lbl">Full Kitchen State (Reference)</div></div>
      <div class="view-box"><img id="fovImg" width="160" height="160"/><div class="view-lbl">Ego 5×5 Local FOV (Actual Input)</div></div>
    </div>
    <div class="speech" id="speechBox"></div>
    <div class="bars">
      <div class="bar-row"><span>Vision b<sup>V</sup> (CNN-GRU)</span><div class="bar-track"><div class="bar-r0" id="bv0"></div><div class="bar-r1" id="bv1"></div></div><span id="bvTxt"></span></div>
      <div class="bar-row"><span>Language b<sup>L</sup> (Text)</span><div class="bar-track"><div class="bar-r0" id="bl0"></div><div class="bar-r1" id="bl1"></div></div><span id="blTxt"></span></div>
      <div class="bar-row"><span>Fused b (to Policy)</span><div class="bar-track"><div class="bar-r0" id="bf0"></div><div class="bar-r1" id="bf1"></div></div><span id="bfTxt"></span></div>
    </div>
  </div>

  <div class="card">
    <div class="card-title"><span>Chart 1: Epistemic Conflict D<sub>epi</sub> vs. Threshold &tau; = 0.15</span><span id="conflictStat"></span></div>
    <canvas id="cConflict" width="600" height="150"></canvas>
    <div class="card-title" style="margin-top:12px;"><span>Chart 2: Online Trust Weights (w<sub>V</sub> Vision vs. w<sub>L</sub> Language)</span><span id="trustStat"></span></div>
    <canvas id="cTrust" width="600" height="150"></canvas>
  </div>
</div>

<div class="controls">
  <div class="ctrl-row">
    <button id="playBtn" onclick="togglePlay()">Pause</button>
    <button onclick="stepBy(-1)">-1 Step</button>
    <button onclick="stepBy(1)">+1 Step</button>
    <button onclick="setSpeed(0.5)" id="sp05">0.5x</button>
    <button onclick="setSpeed(1)" id="sp1" class="active">1x</button>
    <button onclick="setSpeed(2)" id="sp2">2x</button>
    <button onclick="setSpeed(4)" id="sp4">4x</button>
    <input type="range" id="scrubber" min="0" max="399" value="0" oninput="jumpTo(parseInt(this.value))"/>
  </div>
  <div class="moments" id="momentBtns"></div>
  <div class="caption" id="captionBox"></div>
</div>

<script>
const DATA = __DATA_JSON__;
const steps = DATA.steps;
let cur = 0, playing = true, speed = 1, timer = null;

document.getElementById("metaLine").textContent =
  `Layout: ${DATA.layout} | Regime: ${DATA.regime} | Seed: ${DATA.ep_seed} | Ego Slot: ${DATA.ego_slot} | Partner: seed_${DATA.partner_seed} | Queries: ${DATA.coopsync_summary.queries}`;
document.getElementById("fcpScore").textContent =
  `Same-Seed RNN-FCP: ${DATA.rnn_fcp_summary.return} (${DATA.rnn_fcp_summary.soups_ok} ok, ${DATA.rnn_fcp_summary.soups_bad} bad)`;

const mb = document.getElementById("momentBtns");
DATA.key_moments.forEach(m => {
  const b = document.createElement("button");
  b.className = "m-btn";
  b.textContent = m.label;
  b.onclick = () => { playing = false; document.getElementById("playBtn").textContent = "Play"; jumpTo(m.t, m.caption); };
  mb.appendChild(b);
});

function drawChart(canvasId, seriesList, tCur, threshold, querySteps, yMax) {
  const cv = document.getElementById(canvasId);
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height, padL = 36, padR = 10, padT = 10, padB = 20;
  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = "#1e293b"; ctx.lineWidth = 1;
  [0, 0.25, 0.5, 0.75, 1.0].forEach(f => {
    const y = padT + (1 - f) * (H - padT - padB);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.fillStyle = "#64748b"; ctx.font = "10px sans-serif";
    ctx.fillText((f * yMax).toFixed(2), 4, y + 3);
  });
  if (threshold !== null) {
    const yt = padT + (1 - threshold / yMax) * (H - padT - padB);
    ctx.save(); ctx.setLineDash([4, 4]); ctx.strokeStyle = "#facc15";
    ctx.beginPath(); ctx.moveTo(padL, yt); ctx.lineTo(W - padR, yt); ctx.stroke(); ctx.restore();
  }
  seriesList.forEach(ser => {
    ctx.strokeStyle = ser.color; ctx.lineWidth = 2;
    ctx.beginPath();
    steps.forEach((s, idx) => {
      const x = padL + (idx / 399) * (W - padL - padR);
      const y = padT + (1 - Math.min(s[ser.key], yMax) / yMax) * (H - padT - padB);
      if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  });
  querySteps.forEach(qt => {
    const x = padL + (qt / 399) * (W - padL - padR);
    ctx.fillStyle = "#facc15"; ctx.beginPath(); ctx.arc(x, padT + 6, 4, 0, Math.PI * 2); ctx.fill();
  });
  const xp = padL + (tCur / 399) * (W - padL - padR);
  ctx.strokeStyle = "#f8fafc"; ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(xp, padT); ctx.lineTo(xp, H - padB); ctx.stroke();
}

const queryTs = steps.filter(s => s.queried).map(s => s.t);

function renderFrame(idx, customCaption) {
  cur = Math.max(0, Math.min(399, idx));
  const s = steps[cur];
  document.getElementById("scrubber").value = cur;
  const rLbl = s.true_recipe === 0 ? "R0 (Yellow)" : "R1 (Green)";
  document.getElementById("stepBadge").textContent = `t = ${s.t} / 399 | True: ${rLbl} | Act: ${s.ego_action}`;
  document.getElementById("csScore").textContent = `CoopSync: ${s.cum_reward.toFixed(0)} (r=${s.reward >= 0 ? "+" : ""}${s.reward})`;
  let kB64 = s.kitchen_b64, fB64 = s.fov_b64;
  if (!kB64) { for (let j = cur; j >= 0; j--) { if (steps[j].kitchen_b64) { kB64 = steps[j].kitchen_b64; fB64 = steps[j].fov_b64; break; } } }
  document.getElementById("kitchenImg").src = "data:__IMG_MIME__;base64," + kB64;
  document.getElementById("fovImg").src = "data:__IMG_MIME__;base64," + fB64;

  let badge = s.partner_msg ? (s.msg_is_corrupted ? `<span class="badge b-corrupt">NOISY / WRONG</span>` : `<span class="badge b-honest">HONEST</span>`) : `<span class="badge b-silent">SILENT</span>`;
  let qHtml = s.queried ? `<div style="margin-top:6px;color:#facc15;font-size:12px;"><span class="badge b-query">[Q!] CLARIFY</span>Partner reply: "${s.query_reply}"</div>` : "";
  document.getElementById("speechBox").innerHTML = `${badge}<span style="font-size:13px;">${s.partner_msg || "(No utterance)"}</span>${qHtml}`;

  const setBar = (id0, id1, txtId, arr) => {
    document.getElementById(id0).style.width = (arr[0] * 100).toFixed(1) + "%";
    document.getElementById(id1).style.width = (arr[1] * 100).toFixed(1) + "%";
    document.getElementById(txtId).textContent = `[${arr[0].toFixed(2)}, ${arr[1].toFixed(2)}]`;
  };
  setBar("bv0", "bv1", "bvTxt", s.b_V);
  setBar("bl0", "bl1", "blTxt", s.b_L);
  setBar("bf0", "bf1", "bfTxt", s.b_fused);
  document.getElementById("conflictStat").textContent = `cV=${s.c_V.toFixed(2)} cL=${s.c_L.toFixed(2)} D_epi=${s.D_epi.toFixed(3)} unc=${s.unc_flag}`;
  document.getElementById("trustStat").textContent = `wV=${s.w_V.toFixed(2)} wL=${s.w_L.toFixed(2)}`;

  drawChart("cConflict", [{key:"D_epi", color:"#38bdf8"}], cur, 0.15, queryTs, 0.70);
  drawChart("cTrust", [{key:"w_V", color:"#10b981"}, {key:"w_L", color:"#f87171"}], cur, null, queryTs, 1.0);

  if (customCaption) {
    document.getElementById("captionBox").textContent = customCaption;
  } else {
    const near = DATA.key_moments.find(m => m.t === cur);
    document.getElementById("captionBox").textContent = near ? near.caption : `Step t=${s.t}: Vision=${s.b_V[0].toFixed(2)}/${s.b_V[1].toFixed(2)}, Lang=${s.b_L[0].toFixed(2)}/${s.b_L[1].toFixed(2)}, wV=${s.w_V.toFixed(2)}.`;
  }
}

function jumpTo(t, cap) { renderFrame(t, cap); }
function stepBy(d) { playing = false; document.getElementById("playBtn").textContent = "Play"; renderFrame(cur + d); }
function togglePlay() {
  playing = !playing;
  document.getElementById("playBtn").textContent = playing ? "Pause" : "Play";
}
function setSpeed(sp) {
  speed = sp;
  ["sp05","sp1","sp2","sp4"].forEach(id => document.getElementById(id).classList.remove("active"));
  document.getElementById(sp === 0.5 ? "sp05" : "sp" + sp).classList.add("active");
  restartLoop();
}
function restartLoop() {
  if (timer) clearInterval(timer);
  timer = setInterval(() => { if (playing) renderFrame((cur + 1) % 400); }, Math.round(120 / speed));
}
renderFrame(0);
restartLoop();
</script>
</body>
</html>
"""
    html = html.replace("__DATA_JSON__", json_str).replace("__IMG_MIME__", img_mime).replace("__SHARE_BANNER__", banner_html)
    with open(out_html, "w") as f:
        f.write(html)
    print(f"SAVED_HTML {out_html} ({os.path.getsize(out_html)/1e6:.2f} MB)")


def build_gif(data: Dict[str, Any], out_gif: str) -> None:
    steps = data["steps"]
    # Select ~115 key + uniform frames
    chosen = set(range(0, 400, 4))
    for i, s in enumerate(steps):
        if s["queried"] or s["reward"] >= 19.0 or (i > 0 and s["true_recipe"] != steps[i - 1]["true_recipe"]):
            chosen.add(i)
    frame_idxs = sorted(chosen)

    W, H = 960, 540
    f_title = _load_font(17)
    f_sub = _load_font(13)
    f_tiny = _load_font(11)

    depi_vals = [s["D_epi"] for s in steps]
    wv_vals = [s["w_V"] for s in steps]
    wl_vals = [s["w_L"] for s in steps]
    q_ts = [s["t"] for s in steps if s["queried"]]

    pil_frames, durations = [], []
    for idx in frame_idxs:
        s = steps[idx]
        img = Image.new("RGB", (W, H), (11, 17, 32))
        d = ImageDraw.Draw(img)

        # Header
        d.rectangle([0, 0, W, 44], fill=(17, 24, 39))
        r_str = "R0 (Yellow)" if s["true_recipe"] == 0 else "R1 (Green)"
        d.text((14, 12), f"CoopSync Multimodal Process | {data['layout']} ({data['regime']}, seed={data['ep_seed']})", fill=(241, 245, 249), font=f_title)
        d.text((W - 260, 14), f"t={s['t']:3d} | {r_str} | Score: {s['cum_reward']:+.0f} (FCP: {data['rnn_fcp_summary']['return']:+.0f})", fill=(52, 211, 153), font=f_sub)

        # Kitchen & FOV
        k_img = Image.open(io.BytesIO(base64.b64decode(s["kitchen_b64"]))).resize((288, 180), Image.NEAREST)
        f_img = Image.open(io.BytesIO(base64.b64decode(s["fov_b64"]))).resize((150, 150), Image.NEAREST)
        img.paste(k_img, (16, 62))
        img.paste(f_img, (318, 76))
        d.text((16, 246), "Full Kitchen (Reference)", fill=(148, 163, 184), font=f_tiny)
        d.text((318, 230), "Ego 5x5 Local FOV", fill=(148, 163, 184), font=f_tiny)

        # Speech Box
        d.rectangle([16, 270, 468, 365], fill=(15, 23, 42), outline=(51, 65, 85), width=1)
        tag = "NOISY/WRONG" if s["msg_is_corrupted"] else ("HONEST" if s["partner_msg"] else "SILENT")
        tcol = (248, 113, 113) if s["msg_is_corrupted"] else ((52, 211, 153) if s["partner_msg"] else (148, 163, 184))
        d.text((24, 278), f"Partner [{tag}]:", fill=tcol, font=f_sub)
        msg_txt = (s["partner_msg"] or "(Silent)")[:54]
        d.text((24, 298), msg_txt, fill=(241, 245, 249), font=f_sub)
        if s["queried"]:
            d.text((24, 324), f"[Q!] Clarify -> \"{(s['query_reply'] or '')[:42]}\"", fill=(250, 204, 21), font=f_sub)

        # Probability Bars
        d.rectangle([16, 378, 468, 522], fill=(15, 23, 42), outline=(51, 65, 85), width=1)
        for bi, (lbl, vec) in enumerate([("Vision b^V", s["b_V"]), ("Language b^L", s["b_L"]), ("Fused b_t", s["b_fused"])]):
            yy = 390 + bi * 42
            d.text((26, yy), lbl, fill=(203, 213, 225), font=f_sub)
            bx, bw, bh = 135, 220, 16
            d.rectangle([bx, yy, bx + bw, yy + bh], fill=(30, 41, 59))
            w0 = int(bw * vec[0])
            d.rectangle([bx, yy, bx + w0, yy + bh], fill=(250, 204, 21))
            d.rectangle([bx + w0, yy, bx + bw, yy + bh], fill=(16, 185, 129))
            d.text((bx + bw + 10, yy), f"[{vec[0]:.2f}, {vec[1]:.2f}]", fill=(241, 245, 249), font=f_tiny)

        # Right Charts: Conflict & Trust
        def draw_mini_chart(x0, y0, cw, ch, title, sers, y_max, tau=None):
            d.rectangle([x0, y0, x0 + cw, y0 + ch], fill=(15, 23, 42), outline=(51, 65, 85), width=1)
            d.text((x0 + 10, y0 + 6), title, fill=(203, 213, 225), font=f_sub)
            px0, py0, px1, py1 = x0 + 36, y0 + 28, x0 + cw - 12, y0 + ch - 18
            if tau is not None:
                yt = int(py1 - (tau / y_max) * (py1 - py0))
                d.line([(px0, yt), (px1, yt)], fill=(250, 204, 21), width=1)
            for vals, col in sers:
                pts = [(int(px0 + (ti / 399) * (px1 - px0)), int(py1 - (min(v, y_max) / y_max) * (py1 - py0))) for ti, v in enumerate(vals)]
                d.line(pts, fill=col, width=2)
            for qt in q_ts:
                qx = int(px0 + (qt / 399) * (px1 - px0))
                d.ellipse([qx - 3, py0, qx + 3, py0 + 6], fill=(250, 204, 21))
            xp = int(px0 + (s["t"] / 399) * (px1 - px0))
            d.line([(xp, py0), (xp, py1)], fill=(248, 250, 252), width=2)

        draw_mini_chart(484, 62, 460, 215, f"Epistemic Conflict D_epi={s['D_epi']:.3f} vs tau=0.15 (cV={s['c_V']:.2f}, cL={s['c_L']:.2f})", [(depi_vals, (56, 189, 248))], 0.70, tau=0.15)
        draw_mini_chart(484, 290, 460, 232, f"Online Trust: wV (Green)={s['w_V']:.2f} vs wL (Red)={s['w_L']:.2f}", [(wv_vals, (16, 185, 129)), (wl_vals, (248, 113, 113))], 1.0)

        pil_frames.append(img.convert("P", palette=Image.ADAPTIVE))
        durations.append(900 if (s["queried"] or s["reward"] >= 19.0) else 130)

    pil_frames[0].save(out_gif, save_all=True, append_images=pil_frames[1:], duration=durations, loop=0, optimize=True)
    print(f"SAVED_GIF {out_gif} ({len(pil_frames)} frames, {os.path.getsize(out_gif)/1e6:.2f} MB)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-json", default="reports/figures_ocv2/multimodal_demo_data.json")
    parser.add_argument("--out-dir", default="reports/figures_ocv2")
    args = parser.parse_args()
    with open(args.in_json) as f:
        data = json.load(f)
    os.makedirs(args.out_dir, exist_ok=True)
    build_html(data, os.path.join(args.out_dir, "coopsync_multimodal_demo.html"), share_mode=False)
    build_html(data, os.path.join(args.out_dir, "CoopSync_Multimodal_Demo_Share.html"), share_mode=True)
    build_gif(data, os.path.join(args.out_dir, "demo_multimodal_process.gif"))


if __name__ == "__main__":
    main()
