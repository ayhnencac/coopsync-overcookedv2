"""Build a single-file, plain-language Chinese explainer HTML with embedded CoopSync interactive demo."""
import argparse
import json
import os
from typing import Any, Dict

from overcooked_coop.build_multimodal_demo_assets import _detect_key_moments, _reencode_b64_jpeg


def build_explainer(data: Dict[str, Any], out_html: str) -> None:
    moments = _detect_key_moments(data["steps"])
    payload = dict(data)
    payload["key_moments"] = moments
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

    html = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>CoopSync：实时多模态协作智能体（图文讲解 + 现场互动 Demo）</title>
<style>
  :root {
    --bg:#0b1120; --card:#111827; --card2:#0f172a; --border:#1f2937;
    --text:#f1f5f9; --muted:#94a3b8; --green:#10b981; --blue:#38bdf8;
    --yellow:#facc15; --red:#f87171; --purple:#a78bfa; --orange:#fb923c;
  }
  * { box-sizing:border-box; margin:0; padding:0; font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", "Segoe UI", Roboto, sans-serif; }
  body { background:var(--bg); color:var(--text); padding:20px 16px 48px; max-width:1280px; margin:0 auto; line-height:1.6; }
  .hero { background:linear-gradient(135deg, #0f172a 0%, #111827 60%, #064e3b 100%); border:1px solid #1e293b; border-radius:14px; padding:26px 24px; margin-bottom:20px; }
  .hero h1 { font-size:26px; font-weight:800; letter-spacing:-0.01em; margin-bottom:8px; }
  .hero .tagline { font-size:16px; color:#cbd5e1; margin-bottom:16px; }
  .kpis { display:flex; flex-wrap:wrap; gap:10px; }
  .kpi { background:rgba(15,23,42,0.85); border:1px solid #334155; border-radius:999px; padding:6px 14px; font-size:13px; font-weight:700; }
  .kpi-g { border-color:var(--green); color:var(--green); }
  .kpi-b { border-color:var(--blue); color:var(--blue); }
  .kpi-y { border-color:var(--yellow); color:var(--yellow); }

  .sec { margin-top:22px; background:var(--card); border:1px solid var(--border); border-radius:12px; padding:20px; }
  .sec-hdr { font-size:18px; font-weight:800; margin-bottom:12px; display:flex; align-items:center; gap:8px; }
  .sec-num { background:var(--green); color:#052e16; font-size:12px; font-weight:800; padding:2px 8px; border-radius:6px; }
  .sec-sub { font-size:13.5px; color:var(--muted); margin-bottom:14px; }

  .cards4 { display:grid; grid-template-columns: repeat(4, 1fr); gap:12px; }
  .cards2 { display:grid; grid-template-columns: repeat(2, 1fr); gap:14px; }
  @media (max-width: 960px) { .cards4 { grid-template-columns: repeat(2, 1fr); } }
  @media (max-width: 700px) { .cards4, .cards2 { grid-template-columns: 1fr; } }
  .mini-card { background:var(--card2); border:1px solid #1e293b; border-radius:10px; padding:14px; }
  .mini-card .icon { font-size:20px; margin-bottom:6px; display:inline-block; }
  .mini-card h3 { font-size:14.5px; font-weight:700; margin-bottom:5px; }
  .mini-card p { font-size:13px; color:#cbd5e1; }
  .bad-card { border-left:4px solid var(--red); }
  .warn-card { border-left:4px solid var(--orange); }

  .flow { display:grid; grid-template-columns: repeat(4, 1fr); gap:12px; }
  @media (max-width: 960px) { .flow { grid-template-columns: repeat(2, 1fr); } }
  @media (max-width: 640px) { .flow { grid-template-columns: 1fr; } }
  .step-box { background:var(--card2); border:1px solid #334155; border-top:3px solid var(--blue); border-radius:10px; padding:14px; position:relative; }
  .step-box.s2 { border-top-color:var(--purple); }
  .step-box.s3 { border-top-color:var(--yellow); }
  .step-box.s4 { border-top-color:var(--green); }
  .step-tag { font-size:11px; font-weight:800; color:var(--muted); text-transform:uppercase; margin-bottom:4px; }
  .step-box h3 { font-size:14.5px; font-weight:700; margin-bottom:6px; }
  .step-box p { font-size:12.5px; color:#cbd5e1; }

  .tour { display:grid; grid-template-columns: repeat(4, 1fr); gap:10px; margin-bottom:14px; }
  @media (max-width: 900px) { .tour { grid-template-columns: repeat(2, 1fr); } }
  .tour-btn { text-align:left; background:var(--card2); border:1px solid #334155; border-radius:8px; padding:10px 12px; cursor:pointer; color:var(--text); transition:0.15s; }
  .tour-btn:hover { border-color:var(--green); background:#162033; }
  .tour-btn .t-time { font-size:11px; font-weight:800; color:var(--yellow); margin-bottom:2px; }
  .tour-btn .t-title { font-size:13px; font-weight:700; margin-bottom:2px; }
  .tour-btn .t-desc { font-size:11.5px; color:var(--muted); }

  /* Embedded Player */
  .player-wrap { background:#090e1a; border:1px solid #334155; border-radius:10px; padding:12px; }
  .p-top { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:10px; padding-bottom:8px; border-bottom:1px solid #1e293b; }
  .scorebox { display:flex; gap:10px; align-items:center; font-size:12.5px; flex-wrap:wrap; }
  .pill { padding:4px 10px; border-radius:6px; font-weight:700; }
  .pill-cs { background:rgba(16,185,129,0.18); color:var(--green); border:1px solid var(--green); }
  .pill-fcp { background:rgba(56,189,248,0.14); color:var(--blue); border:1px solid #1d4ed8; }
  .p-grid { display:grid; grid-template-columns: 1.05fr 1.15fr; gap:12px; }
  @media (max-width: 900px) { .p-grid { grid-template-columns: 1fr; } }
  .p-card { background:var(--card); border:1px solid var(--border); border-radius:8px; padding:10px; }
  .card-title { font-size:11.5px; text-transform:uppercase; letter-spacing:0.05em; color:var(--muted); margin-bottom:8px; font-weight:700; display:flex; justify-content:space-between; }
  .views { display:flex; gap:10px; align-items:flex-start; flex-wrap:wrap; }
  .view-box { text-align:center; }
  .view-box img { border-radius:6px; border:1px solid #334155; image-rendering:pixelated; display:block; max-width:100%; height:auto; }
  .view-lbl { font-size:11px; color:var(--muted); margin-top:4px; }
  .speech { margin-top:8px; background:var(--card2); border:1px solid #334155; border-radius:8px; padding:9px; min-height:70px; }
  .badge { display:inline-block; font-size:10px; font-weight:700; padding:2px 6px; border-radius:4px; margin-right:6px; }
  .b-honest { background:rgba(16,185,129,0.2); color:var(--green); }
  .b-corrupt { background:rgba(248,113,113,0.22); color:var(--red); }
  .b-silent { background:rgba(148,163,184,0.2); color:var(--muted); }
  .b-query { background:rgba(250,204,21,0.22); color:var(--yellow); }
  .bars { margin-top:8px; display:flex; flex-direction:column; gap:7px; }
  .bar-row { display:grid; grid-template-columns: 112px 1fr 86px; align-items:center; gap:8px; font-size:12px; }
  .bar-track { height:13px; background:#1e293b; border-radius:7px; overflow:hidden; display:flex; }
  .bar-r0 { background:var(--yellow); transition:width 0.08s; }
  .bar-r1 { background:var(--green); transition:width 0.08s; }
  canvas { width:100%; height:142px; background:var(--card2); border:1px solid #1e293b; border-radius:8px; display:block; }
  .controls { margin-top:10px; background:var(--card); border:1px solid var(--border); border-radius:8px; padding:10px; }
  .ctrl-row { display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
  button.ctrl { background:#1e293b; color:var(--text); border:1px solid #334155; border-radius:6px; padding:5px 10px; font-size:12px; cursor:pointer; font-weight:600; }
  button.ctrl:hover { background:#334155; }
  button.ctrl.active { background:#059669; border-color:var(--green); }
  input[type=range] { flex:1; min-width:180px; accent-color:var(--green); }
  .moments { display:flex; flex-wrap:wrap; gap:6px; margin-top:8px; }
  .m-btn { font-size:11px; padding:4px 8px; background:var(--card2); color:var(--text); border:1px solid #334155; border-radius:5px; cursor:pointer; }
  .m-btn:hover { border-color:var(--green); }
  .caption { margin-top:8px; font-size:12px; color:#cbd5e1; background:var(--card2); padding:7px 10px; border-radius:6px; border-left:3px solid var(--green); }

  table { width:100%; border-collapse:collapse; font-size:13px; margin-top:6px; }
  th, td { padding:9px 10px; text-align:left; border-bottom:1px solid #1e293b; }
  th { color:var(--muted); font-size:12px; text-transform:uppercase; background:var(--card2); }
  tr.ours { background:rgba(16,185,129,0.10); font-weight:700; }
  .tbl-bar-wrap { width:120px; height:8px; background:#1e293b; border-radius:4px; overflow:hidden; display:inline-block; vertical-align:middle; margin-right:6px; }
  .tbl-bar { height:100%; background:var(--green); }
  .tbl-bar.bad { background:var(--red); }
  .tbl-bar.mid { background:var(--blue); }
</style>
</head>
<body>

<div class="hero">
  <h1>CoopSync：实时多模态协作智能体（OvercookedV2）</h1>
  <div class="tagline">“快脑动手 + 慢脑看人听话 + 发现不对劲才开口问” — 让 AI 在噪声、延迟和盲区中既快又稳地与陌生队友配合做菜</div>
  <div class="kpis">
    <span class="kpi kpi-g">+62.5 综合均分（+96.5% vs RNN-FCP）</span>
    <span class="kpi kpi-b">10.3 ms/步（97 Hz 实时控制）</span>
    <span class="kpi kpi-y">3.2× 更少追问（认知冲突门控）</span>
  </div>
</div>

<div class="sec">
  <div class="sec-hdr"><span class="sec-num">01</span>我们在解决什么问题？（游戏规则）</div>
  <div class="sec-sub">在一个双人合作的厨房里，AI 必须与从未见过的“陌生队友”配合做汤，同时面对四个现实难题：</div>
  <div class="cards4">
    <div class="mini-card">
      <span class="icon">⏱️</span>
      <h3>400 步实时快节奏</h3>
      <p>每局只有 400 步，动作慢半拍就会错过上菜时机，需要毫秒级（&lt;15 ms）实时决策。</p>
    </div>
    <div class="mini-card">
      <span class="icon">🔭</span>
      <h3>5×5 局部视野盲区</h3>
      <p>AI 只能看到身边 5×5 的小格子，经常看不到墙另一边队友在拿黄洋葱还是绿菜。</p>
    </div>
    <div class="mini-card">
      <span class="icon">🍲</span>
      <h3>菜谱动态翻转（+20 / -20）</h3>
      <p>每上完一碗汤，顾客订单会随机在黄汤（R0）/ 绿汤（R1）间切换；上对 +20，上错倒扣 -20！</p>
    </div>
    <div class="mini-card">
      <span class="icon">🗣️</span>
      <h3>30% 噪声 / 延迟陌生队友</h3>
      <p>队友可能沉默、说话延迟 15 步（过时消息），甚至有 30% 概率说胡话或直接报反菜谱。</p>
    </div>
  </div>
</div>

<div class="sec">
  <div class="sec-hdr"><span class="sec-num">02</span>为什么以前的方法不行？</div>
  <div class="cards2">
    <div class="mini-card bad-card">
      <h3>❌ 纯大模型直接 Prompt（VLM-CoT / ProAgent-Style VLM）</h3>
      <p><b>太慢 + 盲信语言（Sycophancy）：</b>用 7B 视觉语言大模型直接做规划，推理延迟高达 <b>66–768 ms/步</b>；更致命的是，当队友说错话而画面明明是另一种菜时，大模型有 <b>96%–99% 概率盲信错误文字</b>，导致狂上错菜扣分（综合仅 <b>-46.7 / -74.4 分</b>）。</p>
    </div>
    <div class="mini-card warn-card">
      <h3>⚠️ 传统多智能体强化学习（RNN-FCP / RNN-OP）</h3>
      <p><b>跑得极快但“耳聋”：</b>纯 RL 策略只需 <b>1.4 ms/步</b>，但它完全听不懂队友的自然语言提示。一旦看不到菜谱指示灯，只能靠猜或等队友先放菜，在菜谱频繁翻转时束手无策（最强基线 RNN-FCP 仅 <b>+31.8 分</b>）。</p>
    </div>
  </div>
</div>

<div class="sec">
  <div class="sec-hdr"><span class="sec-num">03</span>CoopSync 怎么解决的？（4 步通俗图解）</div>
  <div class="sec-sub">受人类“快慢双系统”启发，我们把“看与听的推理”和“手脚动作”解耦，只在真正冲突时才开口确认：</div>
  <div class="flow">
    <div class="step-box">
      <div class="step-tag">Step 1 · 双路解耦感知</div>
      <h3>👁️ 视觉 b<sup>V</sup> + 🗣️ 语言 b<sup>L</sup></h3>
      <p>轻量 CNN-GRU（<b>0.99 ms</b>）看 5×5 画面猜菜谱，文本编码器听队友说话，两边独立打分、互不污染，彻底杜绝大模型盲信文字。</p>
    </div>
    <div class="step-box s2">
      <div class="step-tag">Step 2 · 认知冲突度量</div>
      <h3>⚡ 认知冲突 D<sub>t</sub><sup>epi</sup></h3>
      <p>用双方确定度 min(c<sub>V</sub>, c<sub>L</sub>) 加权 JS 散度：区分<b>“视野盲区没看见”</b>（不乱冲突）和<b>“眼耳都很确定但互相打架”</b>。</p>
    </div>
    <div class="step-box s3">
      <div class="step-tag">Step 3 · 保形门控追问</div>
      <h3>💬 门控 [Q!] 少问 3.2×</h3>
      <p>只有认知冲突 D<sub>t</sub><sup>epi</sup> &gt; τ 或融合后仍不确定时，才触发一次 <code>[Q!]</code> 向队友确认，避免高频打扰（追问次数降为 <b>5.15 次/局</b>）。</p>
    </div>
    <div class="step-box s4">
      <div class="step-tag">Step 4 · 在线调权 + 快脑</div>
      <h3>⚖️ 信任权重 + 10ms 出招</h3>
      <p>一旦在视野里抓到队友报假菜谱，立刻调高视觉权重 w<sub>V</sub>、压低语言权重 w<sub>L</sub>；FCP 快脑策略根据融合信念以 <b>97 Hz</b> 稳健上菜。</p>
    </div>
  </div>
</div>

<div class="sec">
  <div class="sec-hdr"><span class="sec-num">04</span>现场互动 Demo（真实 400 步对局回放）</div>
  <div class="sec-sub">真实测试局：<b>demo_cook_simple（隔断厨房）· Heldout-Noisy（30% 噪声未知队友）· seed=6000</b>。点击下面 4 张“一键导览”卡片可直接跳到关键时刻！</div>

  <div class="tour">
    <button class="tour-btn" onclick="jumpGuided(0, 't=0 开局：队友说出含糊提示“Almost ready, keep going.”，系统不确定触发第 1 次 [Q!] 追问，立刻拿到绿汤信号。')">
      <div class="t-time">📍 t = 0 · 开局澄清</div>
      <div class="t-title">含糊提示触发 [Q!]</div>
      <div class="t-desc">队友说话含糊，门控首次追问锁定绿汤</div>
    </button>
    <button class="tour-btn" onclick="jumpGuided(146, 't=146 上菜：CoopSync 稳稳端出第 1 碗绿汤 (+20)，随后 t=147 菜谱翻转为黄汤！')">
      <div class="t-time">🍲 t = 146 · 成功上菜</div>
      <div class="t-title">端出绿汤 +20 分</div>
      <div class="t-desc">紧接着 t=147 菜谱翻转为黄汤 (R0)</div>
    </button>
    <button class="tour-btn" onclick="jumpGuided(235, 't=235–236 高能抓包！[Q!] 追问时噪声队友回复了错误的黄汤，但视野里看到真绿菜，在线信任瞬间将视觉权重 w_V 从 0.10 拉高到 0.86，照样稳拿 +20！')">
      <div class="t-time">🚨 t = 235 · 抓到队友撒谎</div>
      <div class="t-title">w<sub>V</sub> 飙升 0.10 → 0.86</div>
      <div class="t-desc">语言报错菜，视觉抓包调权，照样拿 +20</div>
    </button>
    <button class="tour-btn" onclick="jumpGuided(362, 't=362 冲突门控：眼耳再次出现明显分歧，认知冲突 D_epi=0.159 > 0.15 精准触发第 3 次 [Q!]，全剧终 CoopSync +80 vs RNN-FCP -20！')">
      <div class="t-time">⚡ t = 362 · 认知冲突触发</div>
      <div class="t-title">D<sub>epi</sub>=0.159 &gt; τ 触发 [Q!]</div>
      <div class="t-desc">最终 CoopSync +80（4对0错）vs FCP -20</div>
    </button>
  </div>

  <div class="player-wrap">
    <div class="p-top">
      <div style="font-size:13px;color:var(--muted);" id="metaLine"></div>
      <div class="scorebox">
        <span class="pill pill-cs" id="csScore">CoopSync: 0</span>
        <span class="pill pill-fcp" id="fcpScore">同种子 RNN-FCP: 0</span>
      </div>
    </div>
    <div class="p-grid">
      <div class="p-card">
        <div class="card-title"><span>视觉画面 &amp; 队友语音</span><span id="stepBadge">t = 0 / 399</span></div>
        <div class="views">
          <div class="view-box"><img id="kitchenImg" width="300" height="188"/><div class="view-lbl">全局厨房（参考视角）</div></div>
          <div class="view-box"><img id="fovImg" width="150" height="150"/><div class="view-lbl">AI 5×5 局部视野（实际输入）</div></div>
        </div>
        <div class="speech" id="speechBox"></div>
        <div class="bars">
          <div class="bar-row"><span>视觉 b<sup>V</sup> (CNN)</span><div class="bar-track"><div class="bar-r0" id="bv0"></div><div class="bar-r1" id="bv1"></div></div><span id="bvTxt"></span></div>
          <div class="bar-row"><span>语言 b<sup>L</sup> (Text)</span><div class="bar-track"><div class="bar-r0" id="bl0"></div><div class="bar-r1" id="bl1"></div></div><span id="blTxt"></span></div>
          <div class="bar-row"><span>融合 b (喂给快脑)</span><div class="bar-track"><div class="bar-r0" id="bf0"></div><div class="bar-r1" id="bf1"></div></div><span id="bfTxt"></span></div>
        </div>
      </div>

      <div class="p-card">
        <div class="card-title"><span>图表 1：认知冲突 D<sub>epi</sub> vs 阈值 &tau; = 0.15</span><span id="conflictStat"></span></div>
        <canvas id="cConflict" width="580" height="142"></canvas>
        <div class="card-title" style="margin-top:10px;"><span>图表 2：在线信任权重 (绿=视觉 w<sub>V</sub> · 红=语言 w<sub>L</sub>)</span><span id="trustStat"></span></div>
        <canvas id="cTrust" width="580" height="142"></canvas>
      </div>
    </div>

    <div class="controls">
      <div class="ctrl-row">
        <button class="ctrl" id="playBtn" onclick="togglePlay()">暂停</button>
        <button class="ctrl" onclick="stepBy(-1)">-1 步</button>
        <button class="ctrl" onclick="stepBy(1)">+1 步</button>
        <button class="ctrl" onclick="setSpeed(0.5)" id="sp05">0.5x</button>
        <button class="ctrl active" onclick="setSpeed(1)" id="sp1">1x</button>
        <button class="ctrl" onclick="setSpeed(2)" id="sp2">2x</button>
        <button class="ctrl" onclick="setSpeed(4)" id="sp4">4x</button>
        <input type="range" id="scrubber" min="0" max="399" value="0" oninput="jumpTo(parseInt(this.value))"/>
      </div>
      <div class="moments" id="momentBtns"></div>
      <div class="caption" id="captionBox"></div>
    </div>
  </div>
</div>

<div class="sec">
  <div class="sec-hdr"><span class="sec-num">05</span>实验成绩单（3 张官方地图 × 5 种未知队友）</div>
  <div class="sec-sub">全部结果均在严格未见过的测试队友（<code>seed_3, seed_4</code>）上测得（MARL 每格 24 局，ProAgent-VLM 每格 6 局）：</div>
  <table>
    <thead>
      <tr>
        <th>方法</th>
        <th>综合均分（越高越好）</th>
        <th>正确汤 / 局</th>
        <th>错误汤 / 局</th>
        <th>追问次数 / 局</th>
        <th>单步耗时</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><code>VLM-CoT-Prompt</code> (Qwen2.5-VL-7B)</td>
        <td><span class="tbl-bar-wrap"><span class="tbl-bar bad" style="width:45%"></span></span>-46.67</td>
        <td>0.58</td><td>2.92</td><td>0.00</td><td>768.3 ms</td>
      </tr>
      <tr>
        <td><code>ProAgent-Style VLM</code> (2-Step + 合法过滤)</td>
        <td><span class="tbl-bar-wrap"><span class="tbl-bar bad" style="width:70%"></span></span>-74.44</td>
        <td>1.78</td><td>5.50</td><td>0.00</td><td>7.05 ms*</td>
      </tr>
      <tr>
        <td><code>RNN-OP</code> (Other-Play, ICML'20)</td>
        <td><span class="tbl-bar-wrap"><span class="tbl-bar mid" style="width:4%"></span></span>+0.95</td>
        <td>1.60</td><td>1.56</td><td>0.00</td><td>1.36 ms</td>
      </tr>
      <tr>
        <td><code>RNN-FCP</code> (Fictitious Co-Play)</td>
        <td><span class="tbl-bar-wrap"><span class="tbl-bar mid" style="width:48%"></span></span>+31.81</td>
        <td>1.86</td><td>0.27</td><td>0.00</td><td>1.38 ms</td>
      </tr>
      <tr>
        <td><code>Abl: Naive JS</code> (无认知冲突加权)</td>
        <td><span class="tbl-bar-wrap"><span class="tbl-bar mid" style="width:75%"></span></span>+49.99</td>
        <td>2.97</td><td>0.46</td><td>16.50</td><td>10.14 ms</td>
      </tr>
      <tr class="ours">
        <td>🌟 <code>CoopSync (Epistemic, Ours)</code></td>
        <td><span class="tbl-bar-wrap"><span class="tbl-bar" style="width:95%"></span></span>+62.52</td>
        <td>3.59</td><td>0.45</td><td>5.15</td><td>10.29 ms (97 Hz)</td>
      </tr>
    </tbody>
  </table>
  <p style="font-size:11.5px;color:var(--muted);margin-top:8px;">* 注：ProAgent-Style VLM 的 7.05 ms/步为“确定性合法动作跳过 VLM 推理”后的均摊耗时（单次 VLM 2 步推理约 145 ms）。</p>
</div>

<script>
const DATA = __DATA_JSON__;
const steps = DATA.steps;
let cur = 0, playing = true, speed = 1, timer = null;

document.getElementById("metaLine").textContent =
  `地图: ${DATA.layout} | 队友类型: ${DATA.regime} | 种子: ${DATA.ep_seed} | 主角槽位: ${DATA.ego_slot} | 追问次数: ${DATA.coopsync_summary.queries}`;
document.getElementById("fcpScore").textContent =
  `同种子 RNN-FCP: ${DATA.rnn_fcp_summary.return} (${DATA.rnn_fcp_summary.soups_ok} 对, ${DATA.rnn_fcp_summary.soups_bad} 错)`;

const mb = document.getElementById("momentBtns");
DATA.key_moments.forEach(m => {
  const b = document.createElement("button");
  b.className = "m-btn";
  b.textContent = m.label;
  b.onclick = () => jumpGuided(m.t, m.caption);
  mb.appendChild(b);
});

function jumpGuided(t, cap) {
  playing = false;
  document.getElementById("playBtn").textContent = "继续播放";
  jumpTo(t, cap);
}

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
  const rLbl = s.true_recipe === 0 ? "R0 (黄汤)" : "R1 (绿汤)";
  document.getElementById("stepBadge").textContent = `t = ${s.t} / 399 | 真实菜谱: ${rLbl}`;
  document.getElementById("csScore").textContent = `CoopSync: ${s.cum_reward.toFixed(0)} (本步=${s.reward >= 0 ? "+" : ""}${s.reward})`;

  let kB64 = s.kitchen_b64, fB64 = s.fov_b64;
  if (!kB64) { for (let j = cur; j >= 0; j--) { if (steps[j].kitchen_b64) { kB64 = steps[j].kitchen_b64; fB64 = steps[j].fov_b64; break; } } }
  document.getElementById("kitchenImg").src = "data:image/jpeg;base64," + kB64;
  document.getElementById("fovImg").src = "data:image/jpeg;base64," + fB64;

  let badge = s.partner_msg ? (s.msg_is_corrupted ? `<span class="badge b-corrupt">噪声 / 报错</span>` : `<span class="badge b-honest">正常提示</span>`) : `<span class="badge b-silent">沉默</span>`;
  let qHtml = s.queried ? `<div style="margin-top:6px;color:#facc15;font-size:12px;"><span class="badge b-query">[Q!] 触发澄清</span>队友回复: "${s.query_reply}"</div>` : "";
  document.getElementById("speechBox").innerHTML = `${badge}<span style="font-size:13px;">${s.partner_msg || "(无发言)"}</span>${qHtml}`;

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
    document.getElementById("captionBox").textContent = near ? near.caption : `第 t=${s.t} 步：视觉=${s.b_V[0].toFixed(2)}/${s.b_V[1].toFixed(2)}，语言=${s.b_L[0].toFixed(2)}/${s.b_L[1].toFixed(2)}，视觉信任权重 wV=${s.w_V.toFixed(2)}。`;
  }
}

function jumpTo(t, cap) { renderFrame(t, cap); }
function stepBy(d) { playing = false; document.getElementById("playBtn").textContent = "继续播放"; renderFrame(cur + d); }
function togglePlay() {
  playing = !playing;
  document.getElementById("playBtn").textContent = playing ? "暂停" : "继续播放";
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
    html = html.replace("__DATA_JSON__", json_str)
    with open(out_html, "w") as f:
        f.write(html)
    print(f"SAVED_EXPLAINER {out_html} ({os.path.getsize(out_html)/1e6:.2f} MB)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-json", default="reports/figures_ocv2/multimodal_demo_data.json")
    parser.add_argument("--out-html", default="reports/figures_ocv2/CoopSync_Explainer_With_Demo.html")
    args = parser.parse_args()
    with open(args.in_json) as f:
        data = json.load(f)
    build_explainer(data, args.out_html)


if __name__ == "__main__":
    main()
