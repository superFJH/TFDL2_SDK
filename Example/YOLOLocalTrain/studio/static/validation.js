"use strict";

// The job list is polled. Load detailed plots only for the selected, completed run.
function validationPanel(job) {
  if (job.stage !== "done") return "";
  return job.has_plots
    ? '<div class="stack" id="validation"><section class="panel pad">正在读取验证结果…</section></div>'
    : '<section class="panel pad"><h3>验证集结果</h3><p>此历史任务未保存图表。下一次训练或续训后会生成。</p></section>';
}

async function mountValidation(job) {
  const root = $("#validation");
  const base = url("/jobs/" + job.id + "/");
  try {
    const report = await api(base + "validation-plots.json");
    if (!root.isConnected) return;
    root.innerHTML = '<section class="panel pad v-samples"></section><section class="panel pad v-curves"></section>';
    sampleViewer(root.querySelector(".v-samples"), report, base);
    curveViewer(root.querySelector(".v-curves"), report, job);
  } catch (e) {
    root.innerHTML = `<section class="panel pad err">验证图表加载失败 · ${esc(e.message)}</section>`;
  }
}

function sampleViewer(root, { samples, names, confidence }, base) {
  let index = 0;
  root.innerHTML = `<div class="row between v-toolbar"><h3>验证集对照</h3>
    <div class="row"><button aria-label="上一张验证图">${icon("back")}</button>
    <b class="v-index"></b><button aria-label="下一张验证图">${icon("arrow")}</button></div></div>
    <div class="v-pair"></div>
    <div class="row between v-toolbar"><small>验证快照 · 预测置信度 &gt; ${Math.round(confidence * 100)}% · 点击图片放大</small>
    <label class="row"><input type="checkbox" checked>显示标签</label></div>`;
  const [prev, next] = root.querySelectorAll("button");
  const show = root.querySelector("input");
  const pair = root.querySelector(".v-pair");
  let labelChoice;
  function draw() {
    const sample = samples[index];
    show.checked = labelChoice ?? Math.max(sample.predictions.length, sample.truth.length) <= 20;
    const [left, top, width, height] = sample.viewport;
    const src = base + "val/" + encodeURIComponent(sample.file);
    const font = Math.max(width, height) / 36;
    function picture(title, boxes, stroke) {
      const shapes = boxes.map(([cls, x, y, x2, y2, score]) => {
        const label = esc(names[cls]) + (score == null ? "" : " " + Math.round(score * 100) + "%");
        const right = x >= left + width * 0.7;
        const tx = right ? Math.min(left + width, x2) : Math.max(left, x);
        const ty = Math.max(top + font, y - 2);
        return `<g><title>${label}</title>
          <rect x="${x}" y="${y}" width="${x2-x}" height="${y2-y}" fill="none" stroke="${stroke}" stroke-width="2" vector-effect="non-scaling-stroke"/>
          ${show.checked ? `<text x="${tx}" y="${ty}" text-anchor="${right ? "end" : "start"}" font-size="${font}" font-weight="650" fill="white" paint-order="stroke" stroke="#142735" stroke-width="${font/4}">${label}</text>` : ""}</g>`;
      }).join("");
      return `<button type="button" aria-label="放大${title}"><span><i></i>${title} · ${boxes.length} 个目标</span>
        <svg role="img" aria-label="${title}" viewBox="${sample.viewport.join(" ")}">
        <image href="${src}" x="${left}" y="${top}" width="${width}" height="${height}" preserveAspectRatio="none"/>${shapes}</svg></button>`;
    }
    root.querySelector(".v-index").textContent = (index + 1) + " / " + samples.length;
    prev.disabled = index === 0;
    next.disabled = index === samples.length - 1;
    pair.innerHTML = picture("真实标注", sample.truth, "#01d2a3") + picture("模型预测", sample.predictions, "#3386ff");
  }
  prev.onclick = () => { index--; draw(); };
  next.onclick = () => { index++; draw(); };
  show.onchange = () => { labelChoice = show.checked; draw(); };
  pair.onclick = (event) => {
    const source = event.target.closest("button");
    if (!source) return;
    const modal = $("#dialog");
    modal.classList.add("v-zoom");
    modal.innerHTML = `<div class="row between"><h3>${source.querySelector("span").textContent}</h3>
      ${button("close", "", "close", "icon", 'aria-label="关闭"')}</div>`;
    modal.append(source.querySelector("svg").cloneNode(true));
    modal.addEventListener("close", () => modal.classList.remove("v-zoom"), { once: true });
    modal.showModal();
  };
  draw();
}

const plotTypes = {
  pr: ["PR", "召回率", "精确率"],
  r: ["R-C", "置信度", "召回率"],
  p: ["P-C", "置信度", "精确率"],
  f1: ["F1-C", "置信度", "F1"],
  ar: ["AR@K", "每图每类最多保留的检测框数 K", "平均召回率"],
  matrix: ["混淆矩阵"],
};

function curveViewer(root, report, job) {
  const { names, curves } = report;
  let type = "pr";
  root.innerHTML = `<div class="row between v-toolbar"><h3>验证曲线</h3>
    <select aria-label="验证曲线类别">${option(-1, "全部类别 · 宏平均", true)}
      ${names.map((name, i) => option(i, name)).join("")}</select></div>
    <div class="row v-tabs">${Object.entries(plotTypes).map(([id, [label]]) =>
      `<button data-plot="${id}">${label}</button>`).join("")}</div>
    <div class="v-body"></div>
    <div class="row between v-toolbar"><small class="v-note"></small>
      ${link(job, "validation-plots.json", "图表数据")}</div>`;
  const select = root.querySelector("select");
  const body = root.querySelector(".v-body");
  const note = root.querySelector(".v-note");
  function draw() {
    const cls = Number(select.value);
    const series = (k) => {
      const rows = curves[k];
      return cls >= 0 ? rows[cls] : rows[0].map((_, i) => rows.reduce((s, row) => s + row[i], 0) / rows.length);
    };
    for (const tab of root.querySelectorAll("[data-plot]"))
      tab.setAttribute("aria-pressed", String(tab.dataset.plot === type));
    select.disabled = type === "matrix";
    if (type === "matrix") {
      body.innerHTML = confusionTable(report);
      note.textContent = "行是预测，列是真值 · IoU ≥ 0.50 · 置信度 > " + percent(report.confidence);
      return;
    }
    const ar = type === "ar";
    const values = series(type);
    const f1 = series("f1");
    const best = f1.indexOf(Math.max(...f1));
    const detail = ar
      ? [1, 10, 100].map(k => `AR@${k}　${percent(values[k-1])}`).join("　 ·　")
      : `最高 F1　${num(f1[best], 3)}　 ·　对应置信度　${percent(best / (f1.length-1))}`;
    body.innerHTML = `<div class="v-line"></div><div class="v-summary">${detail}</div>`;
    plotLine(body.querySelector(".v-line"), type, values, ar ? 99 : type === "pr" ? 0 : best);
    note.textContent = ar ? "IoU 0.50–0.95，步长 0.05 · 每张图按类别和置信度排序" :
      "IoU ≥ 0.50 · 移动指针或使用方向键读取曲线";
  }
  select.onchange = draw;
  for (const tab of root.querySelectorAll("[data-plot]"))
    tab.onclick = () => { type = tab.dataset.plot; draw(); };
  draw();
}

function plotLine(host, type, values, cursor) {
  const [title, xName, yName] = plotTypes[type];
  const ar = type === "ar";
  const n = values.length - 1;
  const x = i => 49 + 556 * i / n;
  const y = v => 17 + 183 * (1 - v);
  const path = values.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(2)},${y(v).toFixed(2)}`).join("");
  const grid = Array.from({ length: 6 }, (_, i) => {
    const tick = ar ? Math.max(1, i * 20) : i * 20 + "%";
    const xp = x(ar ? tick - 1 : n * i / 5);
    return `<path d="M49 ${y(i/5)}H605 M${xp} 17V200" stroke="#e5ebef"/>
      <text x="41" y="${y(i/5)+4}" text-anchor="end">${i*20}%</text>
      <text x="${xp}" y="220" text-anchor="middle">${tick}</text>`;
  }).join("");
  host.innerHTML = `<div class="row between v-toolbar"><b>${yName}</b><output></output></div>
    <svg viewBox="0 0 632 252" role="slider" aria-label="${title} 曲线 · ${xName}" tabindex="0"
      aria-valuemin="0" aria-valuemax="${n}">
      <g font-size="12" fill="#627486">${grid}<text x="327" y="246" text-anchor="middle">${xName}</text></g>
      <path d="${path} L605 200 H49 Z" fill="#098a80" opacity=".07"/>
      <path d="${path}" fill="none" stroke="#008573" stroke-linejoin="round" stroke-width="2.6"/>
      <line stroke="#648b99" stroke-dasharray="4 3" y1="17" y2="200"/>
      <circle r="5" fill="#008573" stroke="white" stroke-width="2"/>
    </svg>`;
  const svg = host.querySelector("svg");
  function mark(i) {
    cursor = Math.min(n, Math.max(0, i));
    const px = x(cursor);
    const line = svg.querySelector("line");
    line.setAttribute("x1", px);
    line.setAttribute("x2", px);
    svg.querySelector("circle").setAttribute("cx", px);
    svg.querySelector("circle").setAttribute("cy", y(values[cursor]));
    const label = (ar ? "K " + (cursor + 1) : xName + " " + percent(cursor/n)) +
      "　" + yName + " " + percent(values[cursor]);
    host.querySelector("output").textContent = label;
    svg.setAttribute("aria-valuenow", cursor);
    svg.setAttribute("aria-valuetext", label);
  }
  svg.onpointermove = svg.onpointerdown = (e) => {
    const pt = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.getScreenCTM().inverse());
    mark(Math.round((pt.x - 49) / 556 * n));
  };
  svg.onkeydown = (e) => {
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      mark(cursor + (e.key === "ArrowLeft" ? -1 : 1));
    }
  };
  mark(cursor);
}

function confusionTable({ names, matrix }) {
  const labels = [...names, "背景"];
  const totals = labels.map((_, c) => matrix.reduce((sum, row) => sum + row[c], 0));
  return `<div class="scroll v-matrix"><table><thead><tr><th>预测 ＼ 真值</th>
    ${labels.map(n => `<th>${esc(n)}</th>`).join("")}</tr></thead><tbody>
    ${matrix.map((row, i) => `<tr><th>${esc(labels[i])}</th>${row.map((v, k) => {
      const ratio = totals[k] ? v / totals[k] : 0;
      return `<td class="heat-${Math.round(ratio*4)}" title="${esc(labels[k])} → ${esc(labels[i])} · ${percent(ratio)}">${v}</td>`;
    }).join("")}</tr>`).join("")}</tbody></table></div>`;
}
