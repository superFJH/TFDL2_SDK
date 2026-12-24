"use strict";
const $ = (s) => document.querySelector(s);
const icons = {
  grid: "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
  scan: "M8 3H3v5m13-5h5v5M3 16v5h5m8 0h5v-5M7 8h10v8H7z",
  chart: "M3 3v18h18M7 15l4-5 4 2 6-8",
  cube: "M12 2 3 7v10l9 5 9-5V7zM3 7l9 5 9-5m-9 5v10",
  plus: "M5 12h14M12 5v14",
  close: "m6 6 12 12M18 6 6 18",
  upload: "M4 15v5h16v-5M12 16V3m-5 5 5-5 5 5",
  download: "M4 15v5h16v-5M12 3v13m-5-5 5 5 5-5",
  check: "m4 12 5 5L20 6",
  arrow: "M4 12h16m-6-6 6 6-6 6",
  back: "M20 12H4m6-6-6 6 6 6",
  search: "M18 10a8 8 0 1 1-16 0 8 8 0 1 1 16 0Zm-2 6 6 6",
  chip: "M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3",
  spark: "m10 3 2.2 6.8L19 12l-6.8 2.2L10 21l-2.2-6.8L1 12l6.8-2.2ZM19 2v6m-3-3h6",
  play: "M6 4v16l14-8z",
  edit: "M5 15 16 4l4 4L9 19l-5 1zM13 7l4 4",
  photo: "M3 4h18v16H3zM3 17l6-6 5 5 3-3 4 4M16 8v1",
  list: "M4 6h16M4 12h16M4 18h16",
  folder: "M3 5h7l2 2h9v12H3z",
  trash: "M4 6h16M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7m4-7v7",
};
const icon = (name, size = 17) =>
  `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.75" aria-hidden="true"><path d="${icons[name]}"/></svg>`;
const esc = (s) =>
  String(s ?? "").replace(
    /[<>&"']/g,
    (c) => ({ "<": "&lt;", ">": "&gt;", "&": "&amp;", '"': "&quot;", "'": "&#39;" })[c],
  );
const pages = {
  assets: ["数据资产", "grid"],
  label: ["智能标注", "scan"],
  train: ["训练中心", "chart"],
  export: ["模型导出", "cube"],
};
const stages = {
  queued: "等待设备",
  loading: "加载模型",
  convert: "转换并校准前缀",
  features: "提取 NPU 特征",
  train: "训练中",
  validate: "验证精度",
  quantize: "整网 INT8 量化",
  done: "已完成",
  failed: "失败",
};
const kinds = { train: "训练", extend: "续训", export: "导出" };
const color = (i) => ["#15c6a8", "#6494ff", "#ffbb43", "#f177ba", "#b192fe", "#fc715e"][i % 6];
const button = (act, text, ico, cls = "", attrs = "") =>
  `<button type="button" data-act="${act}" class="${cls}" ${attrs}>${ico ? icon(ico) : ""}${esc(text)}</button>`;
const option = (v, label, sel) => `<option value="${esc(v)}" ${sel ? "selected" : ""}>${esc(label)}</option>`;
let projects = [],
  p,
  config,
  page = "assets",
  filter = "all",
  split = "all",
  query = "",
  chosen = new Set(),
  jobId,
  doc,
  drag,
  toastTimer,
  refreshTimer;
const rows = () => Object.values(p.assets);
const url = (suffix = "") => "/api/" + p.id + suffix;
const photo = (item, thumb = false) => url("/images/" + item.id + (thumb ? "?thumb" : ""));
const active = (j) => j && !["done", "failed"].includes(j.stage);
const percent = (v) => (v == null ? "—" : (100 * v).toFixed(2) + "%");
const num = (v, n = 2) => (v == null ? "—" : v.toFixed(n));
const duration = (s) =>
  s == null
    ? "—"
    : s < 60
      ? Math.max(0, Math.round(s)) + " 秒"
      : Math.floor(s / 60) + " 分 " + Math.floor(s % 60) + " 秒";
function toast(text, bad = false) {
  clearTimeout(toastTimer);
  const el = $("#toast");
  el.textContent = text;
  el.hidden = false;
  el.className = bad ? "bad" : "";
  toastTimer = setTimeout(() => (el.hidden = true), bad ? 6500 : 3000);
}
async function api(path, body, options = {}) {
  const init = body ? { method: "POST", headers: { "X-Studio": "1" }, body } : {};
  if (body && !(body instanceof FormData)) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  const res = await fetch(path, { ...init, ...options });
  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    throw Error(data.error || "请求失败 · HTTP " + res.status);
  }
  return res.json();
}
function shell() {
  const sel = p
    ? `<div class="caps">当前项目</div><select id="switch" aria-label="切换项目">${projects.map((x) => option(x.id, x.name, p.id === x.id)).join("")}</select>`
    : "";
  $("#rail").innerHTML =
    `<div class="brand"><img src="/static/mark.svg" width="35" alt="">TFDL2 <span>Studio</span></div>
  <div class="railprojects">${sel}${button("new", "新建项目", "plus", "new")}</div>
  ${
    p
      ? `<nav>${Object.entries(pages)
          .map(([id, [title, ico]]) => button(id, title, ico, page === id ? "current" : ""))
          .join("")}</nav>`
      : ""
  }
  <section class="device">${icon("chip", 22)}<div><b>NPU40T</b><small>${config.sam ? "SAM3 · TFLLM Torch" : "未配置 SAM3"}</small></div><i class="led ${p?.busy ? "working" : ""}" title="${p?.busy ? "设备忙" : "本地服务就绪"}"></i></section>`;
  $("#bar").innerHTML =
    `<div class="row">${icon("folder")} ${esc(p?.name || "本地工作台")} <span class="slash">/</span> <strong>${p ? pages[page][0] : "项目"}</strong></div>
  <span class="local"><i class="led"></i> ${p?.busy ? "设备运行中" : "本地服务已连接"}</span>`;
}
async function load(id) {
  stopSAM();
  config = await api("/api/projects");
  projects = config.projects;
  const current = projects.find((x) => x.id === id) || projects[0];
  p = current ? await api("/api/" + current.id) : null;
  if (p) localStorage.setItem("studio-project", p.id);
  chosen.clear();
  filter = split = "all";
  query = "";
  jobId = null;
  doc = null;
  page = "assets";
  render();
}
function render() {
  clearTimeout(refreshTimer);
  shell();
  if (!p) {
    $("#view").innerHTML = empty(
      "folder",
      "创建第一个检测项目",
      "定义检测类别，导入图片，用 SAM3 辅助标注。",
      button("new", "新建项目", "plus", "primary"),
    );
    return;
  }
  ({ assets: assetsPage, label: annotate, train: trainPage, export: exportPage })[page]();
  if (p.busy || p.jobs.some(active)) schedule();
}
function schedule() {
  clearTimeout(refreshTimer);
  refreshTimer = setTimeout(async () => {
    const project = p;
    try {
      const data = await api(url("/jobs"));
      if (project !== p) return;
      const changed = JSON.stringify(data.jobs) !== JSON.stringify(p.jobs) || p.busy !== data.busy;
      Object.assign(p, data);
      if (changed) {
        shell();
        if (page === "train") trainPage();
        if (page === "export") exportPage();
        if (page === "label" && doc?.waiting && !p.busy) prepareAsset();
      }
      const clock = $("#elapsed");
      if (clock) clock.textContent = duration(Date.now() / 1000 - Number(clock.dataset.start));
      if (p.busy || p.jobs.some(active)) schedule();
    } catch {
      if (p === project) schedule();
    }
  }, 900);
}
const title = (name, sub, actions = "") =>
  `<div class="title"><div><h1>${esc(name)}</h1><p>${esc(sub)}</p></div><div class="row">${actions}</div></div>`;
const empty = (ico, heading, body, action = "") =>
  `<div class="empty panel">${icon(ico, 36)}<h2>${esc(heading)}</h2><p>${esc(body)}</p>${action}</div>`;
function modal(heading, content, submit, run) {
  const modal = $("#dialog");
  modal.innerHTML = `<form><div class="row between"><h2>${esc(heading)}</h2>${button("close", "", "close", "icon", 'aria-label="关闭"')}</div>${content}
 <p class="err" role="alert"></p><footer>${button("close", "取消")}<button class="primary" type="submit">${esc(submit)}</button></footer></form>`;
  modal.querySelector("form").onsubmit = async (e) => {
    e.preventDefault();
    const btn = e.submitter;
    btn.disabled = true;
    try {
      await run(new FormData(e.target));
      modal.close();
    } catch (err) {
      modal.querySelector(".err").textContent = err.message;
    } finally {
      btn.disabled = false;
    }
  };
  modal.showModal();
}
function newProject() {
  modal(
    "新建项目",
    `<label>项目名称<input name="name" required maxlength="80" placeholder="例如，装配线零件检测"></label>
  <label>检测类别<textarea name="classes" required placeholder="螺丝，螺母，垫片" rows="3"></textarea></label>
  <p>用逗号或换行分隔。保存后类别顺序固定，对应 YOLO 类别编号。</p>`,
    "创建项目",
    async (f) => {
      const x = await api("/api/projects", {
        name: f.get("name"),
        classes: f
          .get("classes")
          .split(/[,，\n]/)
          .map((x) => x.trim())
          .filter(Boolean),
      });
      await load(x.id);
    },
  );
}
function upload() {
  modal(
    "导入图片",
    `<label>加入数据集<select name="split"><option value="train">训练集</option><option value="val">验证集</option></select></label>
 <label class="drop">${icon("upload", 25)} 选择或拖入图片<input type="file" name="images" multiple required accept="image/jpeg,image/png,image/webp,.txt"></label>
 <p>支持 JPG、PNG、WebP，单次最多 200 张、128 MB。自动去重。可同时选择同名 YOLO TXT，导入后直接标为已确认。</p>`,
    "导入",
    async (f) => {
      const r = await api(url("/upload"), f);
      await load(p.id);
      toast(`已导入 ${r.count} 张，跳过 ${r.duplicates} 张重复图片`);
    },
  );
}
function visibleRows() {
  return rows().filter(
    (a) =>
      (filter === "all" || (filter === "done") === a.reviewed) &&
      (split === "all" || split === a.split) &&
      a.name.toLowerCase().includes(query.toLowerCase()),
  );
}
function assetsPage() {
  const list = rows(),
    done = list.filter((a) => a.reviewed).length,
    n = list.length,
    train = list.filter((a) => a.split === "train").length;
  $("#view").innerHTML =
    title(
      "数据资产",
      `${p.classes.length} 个检测类别 · ${p.classes.join("、")}`,
      (done
        ? '<a class="button" download href="' +
          url("/dataset.zip") +
          '">' +
          icon("download") +
          "导出数据集</a>"
        : "") +
        button("upload", "导入图片", "upload") +
        button("label", "开始标注", "scan", "primary", n ? "" : "disabled"),
    ) +
    `<section class="panel summary">
 <div><span>全部图片</span><strong>${n}</strong></div><div><span>训练集</span><strong>${train}</strong></div><div><span>验证集</span><strong>${n - train}</strong></div>
 <div class="grow"><div class="row between"><span>标注进度</span><b>${done} / ${n}</b></div><div class="track"><i style="width:${n ? (done / n) * 100 : 0}%"></i></div></div></section>
 <div class="toolbar"><div class="tabs">${[
   ["all", "全部", n],
   ["todo", "待标注", n - done],
   ["done", "已确认", done],
 ]
   .map(([k, t, v]) => button("filter", t + " " + v, null, filter === k ? "selected" : "", `data-key="${k}"`))
   .join("")}</div>
 <div class="row"><select id="split" aria-label="数据集筛选">${[
   ["all", "全部数据集"],
   ["train", "训练集"],
   ["val", "验证集"],
 ]
   .map(([k, v]) => option(k, v, split === k))
   .join("")}</select>
 <div class="search">${icon("search", 16)}<input id="search" placeholder="搜索图片名称" aria-label="搜索图片名称" value="${esc(query)}"></div></div></div>
 <div id="batch"></div><div id="gallery"></div>`;
  gallery();
}
function gallery() {
  const list = visibleRows();
  $("#batch").innerHTML = list.length
    ? `<div class="batch row"><label class="row"><input type="checkbox" id="all" ${list.every((a) => chosen.has(a.id)) ? "checked" : ""}>全选</label>
 ${chosen.size ? `已选 ${chosen.size} 张 ${button("toTrain", "移入训练集")}${button("toVal", "移入验证集")}${button("delete", "删除", "trash", "danger")}` : ""}</div>`
    : "";
  $("#gallery").innerHTML = list.length
    ? `<div class="gallery">${list
        .map(
          (a) => `<article class="tile ${chosen.has(a.id) ? "picked" : ""}">
 <input type="checkbox" data-check="${a.id}" aria-label="选择 ${esc(a.name)}" ${chosen.has(a.id) ? "checked" : ""}>
 <button class="photo" data-act="open" data-key="${a.id}"><img src="${photo(a, true)}" alt="${esc(a.name)}" loading="lazy">
 <span class="set">${a.split === "train" ? "训练" : "验证"}</span></button>
 <div class="caption"><b title="${esc(a.name)}">${esc(a.name)}</b>
 <div class="row between"><span>${a.width} × ${a.height}</span><span class="tag ${a.reviewed ? "good" : "pending"}">${a.reviewed ? "已确认 · " + a.boxes.length + " 框" : "待标注"}</span></div></div></article>`,
        )
        .join("")}</div>`
    : empty(
        "photo",
        rows().length ? "没有匹配的图片" : "还没有图片",
        rows().length ? "请调整筛选条件。" : "先导入训练集和验证集，再开始标注。",
        button("upload", "导入图片", "upload", "primary"),
      );
}

const encoderOptions = {
  balanced: "均衡 · 1008 px",
  fast: "快速 · 672 px",
  quality: "精细 · 1008 px",
};
const encoderHints = {
  balanced: "NPU 计算全局注意力，保留完整输入尺寸。",
  fast: "按分割轮廓取框，密集小目标建议用 1008 px 复核。",
  quality: "保留 Torch 注意力，适合复核细节。",
};
// A per-tab sequence prevents a late HTTP request from preempting a newer selection.
const samClient = crypto.randomUUID().replaceAll("-", "");
let samSequence = 0;
const samView = () => ({ client: samClient, seq: ++samSequence });
const samDuration = (ms) =>
  ms < 1 ? "< 1 ms" : ms < 100 ? Math.round(ms) + " ms" : (ms / 1000).toFixed(2) + " 秒";

function stopSAM(replacing = false) {
  if (!doc?.controller) return;
  doc.controller.abort();
  doc.controller = null;
  doc.detecting = false;
  // A replacement encode already cancels the previous image at the worker.
  if (!replacing) api("/api/sam/cancel", samView(), { keepalive: true }).catch(() => {});
}
function encodingStatus(state, message) {
  doc.prep = { state, message };
  const el = $("#encoding");
  if (el) {
    el.dataset.state = state;
    el.textContent = message;
  }
}
async function prepareAsset() {
  if (!doc || !config.sam) return;
  stopSAM(!p.busy);
  doc.waiting = !!p.busy;
  if (doc.waiting) {
    encodingStatus("waiting", "设备忙，空闲后自动编码");
    return;
  }
  const current = doc;
  const controller = new AbortController();
  current.controller = controller;
  encodingStatus("working", "正在后台编码，可直接输入提示或画框");
  try {
    const r = await api(url("/sam/" + current.item.id + "/encode"),
      { mode: current.encoder, ...samView() }, { signal: controller.signal });
    if (current !== doc || controller.signal.aborted) return;
    if (r.cancelled) {
      encodingStatus("waiting", "后台编码已取消，识别时将自动重试");
      return;
    }
    const details = [
      "图像已就绪",
      r.cache === "features" ? "复用图像特征" : "后台编码 " + samDuration(r.encode_ms),
    ];
    if (!r.model_reused) details.push("模型初始化 " + samDuration(r.model_init_ms));
    encodingStatus("ready", details.join(" · "));
    if (current.detecting) $("#saminfo").textContent = "正在处理提示…";
  } catch (err) {
    if (current === doc && !controller.signal.aborted)
      encodingStatus("waiting", "后台编码未完成，识别时将重试");
  }
}
function openAsset(item) {
  stopSAM(!!item && !p.busy);
  drag = null;
  const mode = localStorage.getItem("sam3-mode");
  doc = item
    ? {
        item,
        boxes: structuredClone(item.boxes),
        selected: -1,
        candidates: [],
        get drafts() {
          return this.candidates.filter((b) => b.score >= this.threshold / 100);
        },
        mode: "draw",
        encoder: Object.hasOwn(encoderOptions, mode) ? mode : "balanced",
        cls: 0,
        text: p.classes[0],
        threshold: 25,
        dirty: false,
      }
    : null;
  page = "label";
  render();
  if (item) prepareAsset();
}
function annotate() {
  if (!doc) {
    const a = rows().find((r) => !r.reviewed) || rows()[0];
    if (a) return openAsset(a);
    $("#view").innerHTML = empty(
      "scan",
      "还没有可以标注的图片",
      "导入图片后可以使用 SAM3 或手动画框。",
      button("assets", "数据资产", "grid"),
    );
    return;
  }
  const { item, mode, cls } = doc;
  const at = rows().indexOf(item);
  $("#view").innerHTML =
    title(
      "智能标注",
      item.name +
        " · " +
        item.width +
        " × " +
        item.height +
        " · " +
        (item.split === "train" ? "训练集" : "验证集"),
      button("prev", "", "back", "", `aria-label="上一张" ${at === 0 ? "disabled" : ""}`) +
        `<b>${at + 1} / ${rows().length}</b>` +
        button("next", "", "arrow", "", `aria-label="下一张" ${at === rows().length - 1 ? "disabled" : ""}`) +
        button("save", "确认标注", "check", "primary", doc.detecting ? "disabled" : ""),
    ) +
    `<div class="work"><div><section class="panel annotator"><div class="row tools">
 ${button("draw", "手动画框", "edit", mode === "draw" ? "soft" : "")}
 ${button("prompt", "框选提示", "scan", mode === "prompt" ? "soft" : "", config.sam ? "" : "disabled")}
 <span class="hint">${mode === "draw" ? "拖动框可移动，拖右下角可调整大小" : "在目标周围拖出一个框，交给 SAM3 识别"}</span></div>
 <div class="stage"><figure><img draggable="false" src="${photo(item)}" alt="${esc(item.name)}">
 <svg id="canvas" viewBox="0 0 1000 1000" preserveAspectRatio="none"></svg></figure></div></section>
 <div class="strip">${rows()
   .slice(Math.max(0, at - 3), at + 7)
   .map(
     (a) =>
       `<button data-act="open" data-key="${a.id}" class="${item === a ? "chosen" : ""}"><img src="${photo(a, true)}" alt="${esc(a.name)}">${a.reviewed ? icon("check", 14) : ""}</button>`,
   )
   .join("")}</div></div>
 <div class="stack"><section class="panel pad"><h3>${icon("spark", 19)} SAM3 辅助标注</h3>
 <label>目标类别<select id="class">${p.classes.map((n, i) => option(i, n, i === cls)).join("")}</select></label>
 <label>图像编码<select id="encoder" ${doc.detecting ? "disabled" : ""}>${Object.entries(encoderOptions)
   .map(([key, title]) => option(key, title, key === doc.encoder))
   .join("")}</select></label>
 <p class="hint" id="encoderHint">${encoderHints[doc.encoder]}</p>
 ${config.sam ? `<div id="encoding" role="status" data-state="${doc.prep?.state || ""}">${esc(doc.prep?.message)}</div>` : ""}
 <label>文本提示<input id="prompt" value="${esc(doc.text)}" placeholder="例如 pill 或 red car" maxlength="180"></label>
 <label>最低置信度 <b id="level">${doc.threshold}%</b><input type="range" min="5" max="95" step="1" value="${doc.threshold}" id="threshold"></label>
 <div id="candidateCount" class="hint" aria-live="polite"></div>
 ${button("sam", "识别目标", "spark", "primary full", config.sam && !doc.detecting ? "" : "disabled")}
 <p id="saminfo">${esc(doc.info || (config.sam ? "" : "请在服务端配置 SAM3_CHECKPOINT。"))}</p><div id="proposals"></div></section>
 <section class="panel pad"><div class="row between"><h3 id="labelcount"></h3>${button("clear", "清空", null, "text")}</div><div id="boxes"></div></section></div></div>`;
  const canvas = $("#canvas");
  canvas.onpointerdown = beginDrag;
  canvas.onpointermove = moveDrag;
  canvas.onpointerup = endDrag;
  canvas.onpointercancel = () => {
    drag = null;
    overlays();
  };
  overlays();
}
function shape(b, i, draft = false) {
  const [x, y, w, h] = b.box.map((v) => v * 1000),
    c = draft ? "#ffce5c" : color(b.cls);
  const polygon =
    draft && b.polygon.length
      ? `<polygon points="${b.polygon.map(([x, y]) => [1000 * x, 1000 * y].join(",")).join(" ")}" fill="${c}" fill-opacity=".26" stroke-width="1"/>`
      : "";
  const rect = `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${c}" fill-opacity="${draft ? 0.04 : 0.1}" stroke-dasharray="${draft ? "5 4" : "none"}" />`;
  const handle =
    !draft && i === doc.selected
      ? `<rect data-grip="1" x="${x + w - 9}" y="${y + h - 9}" width="18" height="18" fill="white"/>`
      : "";
  return `<g ${draft ? "data-draft" : "data-box"}="${i}" stroke="${c}" stroke-width="${!draft && i === doc.selected ? 3 : 1.8}">${polygon}${rect}${handle}</g>`;
}
function paint() {
  $("#canvas").innerHTML =
    doc.boxes.map((b, i) => shape(b, i)).join("") +
    doc.drafts.map((b, i) => shape(b, i, true)).join("") +
    (drag?.temp ? shape({ box: drag.temp, cls: doc.cls }, -2) : "");
}
function overlays() {
  paint();
  $("#labelcount").textContent = `已标目标 · ${doc.boxes.length}`;
  $("#boxes").innerHTML =
    doc.boxes
      .map(
        (b, i) => `<div class="row between boxrow ${doc.selected === i ? "focused" : ""}">
 <button data-act="select" data-key="${i}"><i style="background:${color(b.cls)}"></i>${i + 1} · ${esc(p.classes[b.cls])}</button>
 ${button("remove", "", "close", "icon", `data-key="${i}" aria-label="删除框 ${i + 1}"`)}</div>`,
      )
      .join("") || "<p>未画框时，可将图片确认为背景。</p>";
  const drafts = doc.drafts;
  $("#candidateCount").textContent = doc.candidates.length
    ? `显示 ${drafts.length} / ${doc.candidates.length} 个待选框 · 拖动即时筛选`
    : doc.info && !doc.detecting ? "当前没有待选框" : "";
  $("#proposals").innerHTML = drafts.length
    ? `<div class="row">${button("accept", "采纳可见 " + drafts.length, "check", "soft")}${button("reject", "丢弃可见")}</div>
 <div class="drafts">${drafts.map((b, i) => `<div class="row between" data-candidate="${i}"><span>#${i + 1} · ${Math.round(b.score * 100)}%</span><div class="row">${button("one", "", "check", "icon", `data-key="${i}" aria-label="采纳候选 ${i + 1}"`)}${button("drop", "", "close", "icon", `data-key="${i}" aria-label="移除候选 ${i + 1}"`)}</div></div>`).join("")}</div>`
    : "";
}
const clamp = (x, max = 1) => Math.min(max, Math.max(0, x));
function point(e) {
  const r = $("#canvas").getBoundingClientRect();
  return [clamp((e.clientX - r.left) / r.width), clamp((e.clientY - r.top) / r.height)];
}
function beginDrag(e) {
  if (e.button !== 0 || drag || doc.detecting) return;
  const suggestion = e.target.closest("[data-draft]");
  if (suggestion) return accept(+suggestion.dataset.draft);
  const target = e.target.closest("[data-box]");
  const i = target && doc.mode === "draw" ? +target.dataset.box : -1;
  doc.selected = i;
  drag = { start: point(e), i, grip: e.target.hasAttribute("data-grip"), original: doc.boxes[i]?.box };
  $("#canvas").setPointerCapture(e.pointerId);
  overlays();
}
function moveDrag(e) {
  if (!drag) return;
  const [x, y] = point(e),
    [sx, sy] = drag.start;
  if (drag.i < 0) drag.temp = [Math.min(sx, x), Math.min(sy, y), Math.abs(x - sx), Math.abs(y - sy)];
  else {
    const [a, b, w, h] = drag.original;
    doc.boxes[drag.i].box = drag.grip
      ? [a, b, Math.min(1 - a, Math.max(0.003, w + x - sx)), Math.min(1 - b, Math.max(0.003, h + y - sy))]
      : [clamp(a + x - sx, 1 - w), clamp(b + y - sy, 1 - h), w, h];
    doc.dirty = true;
  }
  paint();
}
function endDrag() {
  if (!drag) return;
  const box = drag.temp;
  drag = null;
  if (box && Math.min(box[2], box[3]) > 0.003) {
    if (doc.mode === "prompt") {
      runSAM(box);
      overlays();
      return;
    }
    doc.boxes.push({ cls: doc.cls, box });
    doc.dirty = true;
    doc.selected = doc.boxes.length - 1;
  }
  overlays();
}
async function runSAM(box) {
  if (!doc || doc.detecting) return;
  const current = doc;
  if (current.drafts.length && !confirm("新提示会替换未采纳的候选框，继续吗？")) return;
  current.detecting = true;
  current.controller ??= new AbortController();
  const { signal } = current.controller;
  $("#encoder").disabled = true;
  $('#view [data-act="save"]').disabled = true;
  $('#view [data-act="sam"]').disabled = true;
  doc.info = doc.prep?.state === "working" ? "图像编码中，完成后自动识别…" : "SAM3 正在识别…";
  $("#saminfo").textContent = doc.info;
  try {
    const r = await api(url("/sam/" + doc.item.id), {
      text: doc.text,
      box,
      // Fetch once at the slider floor so lowering it can reveal previously hidden boxes.
      threshold: Number($("#threshold").min) / 100,
      mode: doc.encoder,
      ...samView(),
    }, { signal });
    if (current !== doc || signal.aborted) return;
    if (r.cancelled) {
      current.info = "已取消本次识别";
      return;
    }
    if (doc.prep?.state !== "ready" && r.cache !== "result")
      encodingStatus("ready", "图像已就绪");
    const details = [
      `共检出 ${r.items.length} 个候选`,
      `${r.resolution} px`,
      r.model_reused ? "复用模型" : "模型初始化 " + samDuration(r.model_init_ms),
    ];
    if (r.cache === "result") {
      details.push("复用结果");
    } else {
      details.push(r.cache === "features" ? "复用图像特征" : "图像编码 " + samDuration(r.encode_ms));
      details.push("提示与后处理 " + samDuration(r.decode_ms));
    }
    details.push("服务端总计 " + samDuration(r.request_ms));
    doc.info = details.join(" · ");
    doc.candidates = r.items;
  } catch (err) {
    if (!signal.aborted) current.info = err.message;
  } finally {
    if (current === doc && !signal.aborted) {
      current.detecting = false;
      if (page === "label") annotate();
    }
  }
}
function takeDrafts(i) {
  const visible = doc.drafts;
  const picked = new Set(i == null ? visible : [visible[i]]);
  doc.candidates = doc.candidates.filter((b) => !picked.has(b));
  return picked;
}
function accept(i) {
  for (const b of takeDrafts(i)) doc.boxes.push({ cls: doc.cls, box: b.box });
  doc.dirty = true;
  doc.mode = "draw";
  annotate();
}
function leave() {
  return (
    page !== "label" ||
    (!doc?.dirty && !doc?.drafts.length) ||
    confirm("未确认的修改和候选框将被丢弃，继续吗？")
  );
}
async function save() {
  if (doc.drafts.length) return toast("请先采纳或丢弃黄色候选框。", true);
  if (!doc.boxes.length && !confirm("确认这是一张没有目标的背景图？")) return;
  const current = doc;
  const a = await api(url("/labels/" + doc.item.id), { rev: doc.item.rev, boxes: doc.boxes });
  Object.assign(current.item, a);
  current.dirty = false;
  if (doc === current && page === "label") {
    toast("已保存 " + a.boxes.length + " 个目标");
    const list = rows(),
      idx = list.indexOf(current.item);
    openAsset([...list.slice(idx + 1), ...list.slice(0, idx)].find((a) => !a.reviewed) || current.item);
  }
}

const models = (m) => m.replace(/^yolo/, "YOLO");
const resolution = (side) => `${side} × ${side}`;
const link = (j, file, label) =>
  `<a class="button" href="${url("/jobs/" + j.id + "/" + file)}" download>${icon("download", 15)} ${esc(label)}</a>`;
const stamp = (j) =>
  new Date(j.started * 1000).toLocaleString("zh-CN", {
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  });
const badge = (j) =>
  `<span class="tag ${j.stage === "done" ? "good" : j.stage === "failed" ? "error" : "pending"}">${stages[j.stage]}</span>`;
const cuts = (model) => {
  const b = model.startsWith("yolov8") ? 10 : 11;
  return [5, 8, b, b + 3, b + 6, b + 12]
    .map((n) => option(n, n + (n === b ? " · 冻结主干" : n === b + 12 ? " · 仅训练检测头" : " 层"), n === b))
    .join("");
};
const count = (split) => rows().filter((r) => r.reviewed && r.split === split).length;
async function submitJob(body) {
  const project = p;
  const j = await api(url("/jobs"), body);
  if (p !== project) return;
  jobId = j.id;
  p.jobs.unshift(j);
  p.busy = j.kind;
  page = j.kind === "export" ? "export" : "train";
  render();
}
function startTraining() {
  if (!config.models.length) return toast("没有可用的本地权重，请先运行 download.py。", true);
  const model = config.models.includes("yolov8s") ? "yolov8s" : config.models[0];
  modal(
    "开始训练",
    `<p>仅使用已确认的图片，训练集 ${count("train")} 张，验证集 ${count("val")} 张。两组都需要覆盖所有类别。</p>
 <div class="fields"><label>基座模型<select id="model" name="model">${config.models.map((m) => option(m, models(m), m === model)).join("")}</select></label>
 <label>冻结位置<select name="freeze" id="freeze">${cuts(model)}</select></label>
 <label>训练轮数<input type="number" name="epochs" min="1" max="500" value="8" required></label>
 <label>批大小<input type="number" name="batch" min="1" max="64" value="16" required></label>
 <label>CPU 线程<input type="number" name="threads" min="1" max="${config.cpus}" value="${Math.min(config.cpus, 32)}" required></label>
 <label>输入尺寸<select name="imgsz" required>${config.image_sizes.map((s) => option(s, resolution(s), s === config.default_imgsz)).join("")}</select></label></div>
 <p>较大的输入能保留更多小目标细节，也会增加耗时和内存占用。续训和导出沿用所选尺寸。</p>`,
    "开始训练",
    (f) =>
      submitJob({
        kind: "train",
        model: f.get("model"),
        freeze: +f.get("freeze"),
        imgsz: +f.get("imgsz"),
        batch: +f.get("batch"),
        epochs: +f.get("epochs"),
        threads: +f.get("threads"),
      }),
  );
}
function extend(j) {
  modal(
    "继续训练",
    `<p>${models(j.model)} 已完成 ${j.epoch} 轮。沿用 ${resolution(j.imgsz)} 输入、${j.counts.train} 张训练图、${j.counts.val} 张验证图和 AdamW 状态，新标注只参与新建训练。</p>
 <label>追加轮数<input type="number" name="epochs" min="1" max="500" value="3" required></label>`,
    "继续训练",
    (f) => submitJob({ kind: "extend", parent: j.id, epochs: +f.get("epochs") }),
  );
}
function exportJob(j) {
  modal(
    "导出 FB 模型",
    `<p>使用 ${models(j.model)} 第 ${j.epoch} 轮的权重，以 ${resolution(j.imgsz)} 输入进行整网 INT8 校准，在原验证集复测精度。完成后可下载模型、配置和验证报告。</p>`,
    "开始导出",
    () => submitJob({ kind: "export", parent: j.id }),
  );
}
function chart(j) {
  const data = j.loss;
  if (!data.length) return '<div class="placeholder">完成第 1 轮后显示曲线</div>';
  const w = 680,
    h = 236,
    min = 0,
    max = Math.max(1, Math.ceil(Math.max(...data) * 1.08));
  const x = (i) => (data.length === 1 ? w / 2 : 50 + ((w - 80) * i) / (data.length - 1)),
    y = (v) => h - 32 - ((h - 50) * (v - min)) / (max - min);
  const points = data.map((v, i) => [x(i), y(v)].join(",")).join(" ");
  const ticks = Array.from({ length: 5 }, (_, i) => (i * max) / 4);
  return `<svg class="chart" role="img" aria-label="各轮训练损失" viewBox="0 0 ${w} ${h}"><defs><linearGradient id="fade" x1="0" x2="0" y1="0" y2="1"><stop stop-color="#0eae9b" stop-opacity=".20"/><stop offset="1" stop-color="#0eae9b" stop-opacity=".01"/></linearGradient></defs>
 ${ticks.map((t) => `<path d="M50 ${y(t)}H${w - 30}" stroke="#e5ebef" stroke-dasharray="4 4"/><text x="37" y="${y(t) + 4}" text-anchor="end">${+t.toFixed(2)}</text>`).join("")}
 <polygon points="${x(0)},${y(min)} ${points} ${x(data.length - 1)},${y(min)}" fill="url(#fade)"/>
 <polyline points="${points}" stroke="#069987" stroke-width="2.8" stroke-linejoin="round" fill="none"/>
 ${data
   .map(
     (
       v,
       i,
     ) => `<circle cx="${x(i)}" cy="${y(v)}" r="${data.length > 60 ? 2 : 4.5}" stroke="white" stroke-width="1.8" fill="#079986"><title>第 ${i + 1} 轮 · loss ${v}</title></circle>
 ${i % Math.max(1, Math.ceil(data.length / 12)) === 0 ? `<text x="${x(i)}" y="${h - 9}" text-anchor="middle">${i + 1}</text>` : ""}`,
   )
   .join("")}</svg>`;
}
const metric = (title, value, unit = "") =>
  `<div><span>${title}</span><strong>${value}<small>${unit}</small></strong></div>`;
function jobList(list, selected) {
  return `<div class="panel pad history"><h3>任务记录 <small>${list.length}</small></h3>${list
    .map(
      (j) => `<button class="historyitem ${j === selected ? "active" : ""}" data-key="${j.id}" data-act="job">
 <div class="row between"><b>${models(j.model)} · ${j.imgsz}</b>${badge(j)}</div><div class="row between"><span>${kinds[j.kind]} · ${j.total} 轮</span><span>${stamp(j)}</span></div></button>`,
    )
    .join("")}</div>`;
}
function selectedJob() {
  const jobs = p.jobs.filter((j) => (j.kind === "export") === (page === "export"));
  return jobs.find((j) => j.id === jobId) || jobs[0];
}
function progress(j) {
  const done = j.stage === "done",
    elapsed = (j.finished || Date.now() / 1000) - j.started;
  const pct =
    j.kind === "export"
      ? done
        ? 100
        : j.stage === "validate"
          ? 88
          : j.stage === "quantize"
            ? 45
            : 5
      : (j.epoch / j.total) * 100;
  return `<div class="row between"><h2>${models(j.model)} <span class="light">/</span> ${kinds[j.kind]} ${badge(j)}</h2>
 <small>${stamp(j)} · <span ${active(j) ? 'id="elapsed" data-start="' + j.started + '"' : ""}>${duration(elapsed)}</span></small></div>
 <p>${resolution(j.imgsz)}　·　冻结前 ${j.freeze} 层　·　训练 ${j.counts.train} 张　·　验证 ${j.counts.val} 张　·　Batch ${j.batch}　·　${j.threads} 线程</p>
 <div class="track"><i style="width:${pct}%"></i></div><div class="row between status"><b>${j.kind === "export" ? "整网 INT8" : "第 " + j.epoch + " / " + j.total + " 轮"}</b>
 <span>${j.stage === "train" ? `批次 ${j.step} / ${j.steps} · 预计剩余 ${duration(j.eta_s)}` : done ? "已完成" : stages[j.stage]}</span></div>
 ${j.error ? `<p class="err">${esc(j.error)}</p>` : ""}`;
}
function trainPage() {
  const list = p.jobs.filter((j) => j.kind !== "export"),
    j = selectedJob();
  const start = button("start", "开始训练", "play", "primary", p.busy ? "disabled" : "");
  $("#view").innerHTML =
    title(
      "训练中心",
      `已确认 ${count("train")} 张训练图，${count("val")} 张验证图。新任务使用当前标注。`,
      start,
    ) +
    (!j
      ? empty(
          "chart",
          "暂无训练任务",
          "每轮结束后会显示 loss，训练完成后可查看验证集预测对照和评估曲线。",
          button("label", "去标注", "scan"),
        )
      : `<div class="jobgrid"><div class="stack">
 <section class="panel pad jobhead">${progress(j)}
 <div class="metrics">${metric("当前 Loss", num(j.loss.at(-1), 4))}${metric("训练吞吐", num(j.images_per_s, 1), "张/秒")}${metric("AP50", percent(j.map50))}${metric("mAP50–95", percent(j.map50_95))}</div>
 ${j.stage === "done" ? `<div class="row end">${button("extend", "继续训练", "plus", "", p.busy ? "disabled" : "")}${button("exportJob", "导出 FB", "cube", "primary", p.busy ? "disabled" : "")}</div>` : ""}</section>
 <section class="panel pad"><div class="row between"><h3>训练损失</h3><span class="legend"><i></i> Loss / Epoch</span></div>${chart(j)}
 <details><summary>逐轮数据 · ${j.loss.length} 轮</summary><div class="scroll"><table><thead><tr><th>轮次</th><th>Loss</th><th>变化</th></tr></thead><tbody>${j.loss.map((v, i) => `<tr><td>${i + 1}</td><td>${v.toFixed(6)}</td><td>${i ? num(v - j.loss[i - 1], 4) : "—"}</td></tr>`).join("")}</tbody></table></div></details></section>
 ${validationPanel(j)}
 <section class="panel pad"><h3>任务详情</h3><p>Ultralytics 增强 · ${resolution(j.imgsz)} · NPU INT8 前向 · CPU FP32 训练</p>
 ${
   j.stage === "done"
     ? `<p>本次训练 ${num(j.train_s)} 秒，平均使用 ${num(j.avg_cpu, 1)} 个 CPU 核。验证耗时 ${num(j.eval_s)} 秒。</p>
 <p>${Object.entries(j.ap_by_class)
   .map(([k, v]) => esc(k) + " AP " + percent(v))
   .join("　")}</p>`
     : ""
 }
 <div class="row links">${link(j, "worker.log", "运行日志")}${j.stage === "done" ? link(j, "metrics.json", "本次指标") + link(j, "suffix.pt", "后缀权重") : ""}</div></section>
 </div>${jobList(list, j)}</div>`);
  if (j?.has_plots) mountValidation(j);
}
function exportPage() {
  const finished = p.jobs.filter((j) => j.kind !== "export" && j.stage === "done"),
    list = p.jobs.filter((j) => j.kind === "export"),
    j = selectedJob();
  const source = finished.find((x) => x.id === j?.parent);
  $("#view").innerHTML =
    title(
      "模型导出",
      "将训练后的检测器量化为整网 INT8 FB，在同一验证集上复测。",
      button("chooseExport", "导出 FB", "cube", "primary", finished.length && !p.busy ? "" : "disabled"),
    ) +
    (!j
      ? empty(
          "cube",
          "暂无导出记录",
          finished.length ? "选择已完成的训练任务开始导出。" : "请先完成一次训练。",
          button("train", "训练中心", "chart"),
        )
      : `<div class="jobgrid"><div class="stack">
 <section class="panel pad jobhead">${progress(j)}<p>来源　${models(j.model)} · 第 ${j.epoch} 轮 · ${source ? stamp(source) : ""}</p>${link(j, "worker.log", "运行日志")}</section>
 ${
   j.stage === "done"
     ? `<section class="panel pad"><h3>部署验证</h3><div class="metrics">${metric("混合 mAP50–95", percent(source?.map50_95))}${metric("INT8 mAP50–95", percent(j.map50_95))}${metric("INT8 AP50", percent(j.map50))}${metric("FB 大小", num(j.size / 1048576, 1), "MB")}</div></section>
 ${validationPanel(j)}
 <section class="panel pad"><h3>${icon("cube")} 模型文件</h3><p>部署时请将 detector.quant.fb 与 detector.json 放在同一目录。完整包内含验证报告。</p>
 <div class="row links">${link(j, "detector.zip", "完整部署包") + link(j, "detector.quant.fb", "FB 模型") + link(j, "detector.json", "配置 JSON") + link(j, "validation.json", "验证报告")}</div></section>`
     : ""
 }
 </div>${jobList(list, j)}</div>`);
  if (j?.has_plots) mountValidation(j);
}
function chooseExport() {
  const list = p.jobs.filter((j) => j.kind !== "export" && j.stage === "done");
  modal(
    "选择训练任务",
    `<label>源模型<select name="parent">${list.map((j) => option(j.id, models(j.model) + " · " + resolution(j.imgsz) + " · 第 " + j.epoch + " 轮 · " + stamp(j))).join("")}</select></label><p>会使用选中任务的原始数据快照进行校准和验证。</p>`,
    "开始导出",
    (f) => submitJob({ kind: "export", parent: f.get("parent") }),
  );
}

document.addEventListener("click", async (e) => {
  const btn = e.target.closest("[data-act]");
  if (!btn) return;
  const { act, key } = btn.dataset,
    i = Number(key);
  try {
    if (act === "close") return $("#dialog").close();
    if (act === "new") {
      if (leave()) newProject();
      return;
    }
    if (act in pages) {
      if (!leave()) return;
      stopSAM();
      doc = null;
      page = act;
      jobId = null;
      render();
      return;
    }
    if (act === "open" || act === "prev" || act === "next") {
      if (!leave()) return;
      openAsset(
        act === "open" ? p.assets[key] : rows()[rows().indexOf(doc.item) + (act === "prev" ? -1 : 1)],
      );
      return;
    }
    if (act === "filter") {
      filter = key;
      chosen.clear();
      assetsPage();
      return;
    }
    if (act === "upload") return upload();
    if (["toTrain", "toVal", "delete"].includes(act)) {
      if (
        act === "delete" &&
        !confirm(`确定删除选中的 ${chosen.size} 张图片及当前标注？已有训练快照将保留。`)
      )
        return;
      await api(url("/assets"), {
        action: { toTrain: "train", toVal: "val", delete: "delete" }[act],
        ids: [...chosen],
      });
      await load(p.id);
      return;
    }
    if (act === "start") return startTraining();
    if (act === "extend") return extend(selectedJob());
    if (act === "chooseExport") return chooseExport();
    if (act === "exportJob") return exportJob(selectedJob());
    if (act === "job") {
      jobId = key;
      render();
      return;
    }
    if (act === "save") return await save();
    if (act === "draw" || act === "prompt") {
      doc.mode = act;
      annotate();
      return;
    }
    if (act === "sam") return await runSAM();
    if (act === "accept" || act === "one") return accept(act === "one" ? i : null);
    if (act === "reject" || act === "drop") takeDrafts(act === "drop" ? i : null);
    if (act === "clear" && doc.boxes.length && confirm("清空当前图片上的所有检测框？")) {
      doc.boxes = [];
      doc.dirty = true;
      doc.selected = -1;
    }
    if (act === "remove") {
      doc.boxes.splice(i, 1);
      doc.selected = -1;
      doc.dirty = true;
    }
    if (act === "select") {
      doc.selected = i;
      doc.cls = doc.boxes[i].cls;
      $("#class").value = doc.cls;
    }
    if (doc) overlays();
  } catch (error) {
    toast(error.message, true);
  }
});
document.addEventListener("change", async (e) => {
  const el = e.target;
  try {
    if (el.id === "switch") {
      if (leave()) await load(el.value);
      else el.value = p.id;
    }
    if (el.id === "split") {
      split = el.value;
      chosen.clear();
      gallery();
    }
    if (el.id === "all") {
      chosen = new Set(el.checked ? visibleRows().map((a) => a.id) : []);
      gallery();
    }
    if (el.dataset.check) {
      if (el.checked) chosen.add(el.dataset.check);
      else chosen.delete(el.dataset.check);
      gallery();
    }
    if (el.id === "encoder") {
      doc.encoder = el.value;
      localStorage.setItem("sam3-mode", doc.encoder);
      $("#encoderHint").textContent = encoderHints[doc.encoder];
      prepareAsset();
    }
    if (el.id === "model") $("#freeze").innerHTML = cuts(el.value);
    if (el.id === "class") {
      doc.cls = +el.value;
      if (doc.selected >= 0) {
        doc.boxes[doc.selected].cls = doc.cls;
        doc.dirty = true;
      }
      doc.text = p.classes[doc.cls];
      $("#prompt").value = doc.text;
      overlays();
    }
  } catch (error) {
    toast(error.message, true);
  }
});
document.addEventListener("input", (e) => {
  const el = e.target;
  if (el.id === "search") {
    query = el.value;
    chosen.clear();
    gallery();
  }
  if (el.id === "prompt") doc.text = el.value;
  if (el.id === "threshold") {
    doc.threshold = +el.value;
    $("#level").textContent = el.value + "%";
    overlays();
  }
});
document.addEventListener("keydown", (e) => {
  if (e.target.id === "prompt" && e.key === "Enter" && !e.isComposing && config.sam) runSAM();
});
for (const event of ["pointerover", "pointerout"])
  document.addEventListener(event, (e) => {
    const row = e.target.closest("[data-candidate]");
    if (row)
      document
        .querySelector('#canvas [data-draft="' + row.dataset.candidate + '"]')
        ?.classList.toggle("highlight", event === "pointerover");
  });
window.addEventListener("pagehide", () => stopSAM());
window.addEventListener("pageshow", (e) => {
  if (e.persisted && page === "label" && doc) prepareAsset();
});
window.addEventListener("beforeunload", (e) => {
  if (doc?.dirty || doc?.drafts.length) {
    e.preventDefault();
    e.returnValue = true;
  }
});
load(localStorage.getItem("studio-project")).catch((e) => toast(e.message, true));
