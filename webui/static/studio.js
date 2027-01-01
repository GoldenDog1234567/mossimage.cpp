"use strict";

const byId = (id) => document.getElementById(id);
const root = document.body.dataset.root;
const form = byId("studio");
const submitButton = byId("enqueue");
const submitStatus = byId("submit-status");
const formError = byId("form-error");
const submitArea = formError.parentElement;
let invalidField;
let oldDescription;

const tabs = Array.from(form.querySelectorAll('[role="tab"]'));
function selectTab(tab) {
  for (const item of tabs) {
    item.setAttribute("aria-selected", String(item === tab));
    item.tabIndex = item === tab ? 0 : -1;
    byId(item.getAttribute("aria-controls")).hidden = item !== tab;
  }
}
tabs.forEach((tab, index) => {
  tab.addEventListener("click", () => selectTab(tab));
  tab.addEventListener("keydown", (event) => {
    const next = {ArrowRight: index + 1, ArrowLeft: index - 1, Home: 0, End: tabs.length - 1}[event.key];
    if (next == null) return;
    event.preventDefault();
    const item = tabs[(next + tabs.length) % tabs.length];
    selectTab(item);
    item.focus();
  });
});

const referenceOptions = byId("reference-options");
const modeLinks = Array.from(byId("content").querySelectorAll("a"));
let generationMode = "txt2img";
function showWorkspace(view) {
  const generate = view === "txt2img" || view === "reference";
  if (generate && view !== generationMode) {
    generationMode = view;
    clearFormError();
    selectTab(byId("params-tab"));
  }
  for (const link of modeLinks) {
    if (link.hash === `#${view}`) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  byId("settings").hidden = byId("prompt-bar").hidden = !generate;
  byId("image-metadata").hidden = view !== "png-info";
  byId("image-history").hidden = view !== "history";
  byId("job-queue").hidden = view !== "queue";
  byId("cache-panel").hidden = view !== "model-cache";
  if (view === "model-cache") {
    byId("cache-heading").focus({preventScroll: true});
    loadCache();
  }
  if (referenceOptions) referenceOptions.hidden = referenceOptions.disabled = generationMode !== "reference";
}

function navigate(view) {
  if (location.hash !== `#${view}`) history.pushState(null, "", `#${view}`);
  showWorkspace(view);
}

function openDetails(control) {
  const panel = control.closest('[role="tabpanel"]');
  if (panel) selectTab(byId(panel.getAttribute("aria-labelledby")));
  for (let element = control.parentElement; element; element = element.parentElement) {
    if (element instanceof HTMLDetailsElement) element.open = true;
  }
}

function clearFormError() {
  if (invalidField) {
    invalidField.removeAttribute("aria-invalid");
    if (oldDescription) invalidField.setAttribute("aria-describedby", oldDescription);
    else invalidField.removeAttribute("aria-describedby");
    invalidField = null;
  }
  formError.hidden = true;
  formError.textContent = "";
  submitArea.prepend(formError);
}

function showFormError(text, name) {
  clearFormError();
  invalidField = name && form.querySelector(`[name="${CSS.escape(name)}"]:not(:disabled)`);
  if (invalidField) {
    openDetails(invalidField);
    const field = invalidField.closest(".field");
    if (field?.matches("label")) field.after(formError);
    else if (field) field.append(formError);
    oldDescription = invalidField.getAttribute("aria-describedby");
    invalidField.setAttribute("aria-describedby", [oldDescription, formError.id].filter(Boolean).join(" "));
    invalidField.setAttribute("aria-invalid", "true");
  }
  formError.hidden = false;
  formError.textContent = text;
  (invalidField || formError).focus();
}

form.addEventListener("invalid", (event) => {
  // Only the first invalid control can receive focus. Don't switch away for a later hidden field.
  if (event.target === form.querySelector("input:invalid, select:invalid, textarea:invalid")) openDetails(event.target);
  else event.preventDefault();
}, true);
form.addEventListener("input", () => { if (!formError.hidden) clearFormError(); });
form.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey) && !event.isComposing && !byId("settings").hidden) {
    event.preventDefault();
    if (!event.repeat && !submitButton.disabled) form.requestSubmit(submitButton);
  }
});

// Only numeric inputs are serialized; a precise value outside the slider's usual range stays intact.
const sliders = form.querySelectorAll("input[type=range][data-for]");
function syncSliders() {
  for (const slider of sliders) {
    const number = byId(slider.dataset.for);
    if (number.value === "") continue;
    slider.max = Math.max(Number(slider.dataset.usualMax), number.valueAsNumber);
    slider.value = number.value;
  }
}
for (const slider of sliders) {
  const number = byId(slider.dataset.for);
  slider.dataset.usualMax = slider.max;
  slider.addEventListener("input", () => { number.value = slider.value; });
  number.addEventListener("input", syncSliders);
}
byId("swap-size").addEventListener("click", () => {
  const width = byId("width"), height = byId("height");
  [width.value, height.value] = [height.value, width.value];
  width.dispatchEvent(new Event("input", {bubbles: true}));
});
const reuseSeed = byId("reuse-seed");
function setSeed(value) {
  byId("seed").value = value;
  byId("seed").dispatchEvent(new Event("input", {bubbles: true}));
}
byId("random-seed").addEventListener("click", () => setSeed(-1));
reuseSeed.addEventListener("click", () => setSeed(reuseSeed.dataset.seed));

function bindOptions(name, group, enabled) {
  const control = byId(name);
  if (!control) return;
  const fields = byId(group);
  const update = () => { fields.hidden = fields.disabled = !enabled(control); };
  control.addEventListener("change", update);
  update();
}

bindOptions("snapref_adapter", "snapref-settings", (select) => select.value !== "");
bindOptions("step_cache", "cache-settings", (checkbox) => checkbox.checked);

const references = [];
const snapMode = byId("snapref_mode");
const snapBranches = byId("snapref-branches");
function updateSnapRoles() {
  if (!snapBranches) return;
  const active = byId("snapref_adapter").value !== "";
  const mix = active && snapMode.value === "mix";
  const shared = active && snapMode.value === "character_style";
  snapBranches.hidden = snapBranches.disabled = !(mix || shared);
  writeText(byId("snapref-role-hint"), mix ? "在上方每张参考图旁选择用途。默认首张取角色，其余取风格。" :
    shared ? "每张参考图同时提供角色和风格。" : "");
  let characters = 0;
  references.forEach(({role, key}, i) => {
    role.hidden = role.disabled = !mix;
    role.setAttribute("aria-label", `第 ${i + 1} 张参考图用途：${key.split("/")[1]}`);
    if (!mix || role.value !== "style") characters++;
  });
  const multi = active && characters >= 2 && (mix || shared || snapMode.value === "character");
  byId("snapref-multi-option").hidden = byId("snapref_multi_character").disabled = !multi;
}
snapMode?.addEventListener("change", updateSnapRoles);
byId("snapref_adapter")?.addEventListener("change", updateSnapRoles);
const fileInput = byId("references");
const useReference = byId("use-reference");
let uploading = false;

function imagePath(key) {
  return "api/images/" + key.split("/").map(encodeURIComponent).join("/");
}

function updateReferenceCount() {
  updateSnapRoles();
  writeText(byId("reference-count"), references.length ? `${references.length} / 4` : "");
  useReference.disabled = uploading || references.length >= 4;
  useReference.textContent = references.length >= 4 ? "参考图已满" : "用作参考图";
}

function addReference(key, savedRole) {
  const name = key.split("/")[1];
  const row = document.createElement("li");
  const thumbnail = new Image(44, 44);
  thumbnail.alt = "";
  thumbnail.src = root + imagePath(key) + "?thumbnail=1";
  const label = document.createElement("span");
  label.textContent = name;
  thumbnail.onerror = () => { label.textContent = `${name} · 无法读取，请移除后重选`; };
  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "secondary";
  remove.textContent = "移除";
  remove.setAttribute("aria-label", `移除参考图 ${name}`);
  const description = document.createElement("div");
  description.className = "field";
  description.append(label);
  const item = {key};
  if (snapBranches) {
    const role = document.createElement("select");
    role.name = "snapref_role";
    role.add(new Option("角色", "char"));
    role.add(new Option("风格", "style"));
    role.add(new Option("角色与风格", "cs"));
    role.value = ["char", "style", "cs"].includes(savedRole) ? savedRole : references.length ? "style" : "char";
    role.addEventListener("change", updateSnapRoles);
    description.append(role);
    item.role = role;
  }
  references.push(item);
  remove.addEventListener("click", () => {
    references.splice(references.indexOf(item), 1);
    row.remove();
    clearFormError();
    updateReferenceCount();
    saveDraft();
    writeText(byId("reference-status"), "已从本次任务移除，原图仍保存在历史中。");
    fileInput.focus();
  });
  row.append(thumbnail, description, remove);
  byId("reference-list").append(row);
  updateReferenceCount();
}

if (fileInput) {
  byId("pick-history").addEventListener("click", () => {
    navigate("history");
    loadHistory("input", 1);
    byId("history-heading").focus();
  });
  useReference.addEventListener("click", () => {
    if (!useReference.dataset.key || uploading || references.length >= 4) return;
    navigate("reference");
    addReference(useReference.dataset.key);
    clearFormError();
    saveDraft();
    openDetails(fileInput);
    writeText(byId("reference-status"), `已添加第 ${references.length} 张参考图。`);
    byId("reference-list").lastElementChild.querySelector("button").focus();
  });
  fileInput.addEventListener("change", async () => {
    const files = Array.from(fileInput.files);
    fileInput.value = "";
    if (!files.length) return;
    const status = byId("reference-status");
    writeText(status, "");
    if (references.length + files.length > 4) {
      showFormError("一个任务最多使用 4 张参考图。先移除一张，再添加新图。", "references");
      return;
    }
    if (files.some((file) => file.size > 8 * 1024 * 1024)) {
      showFormError("参考图单张最大 8 MiB，请缩小后重新添加。", "references");
      return;
    }
    const data = new FormData();
    files.forEach((file) => data.append("references", file));
    uploading = fileInput.disabled = true;
    updateReferenceCount();
    writeText(status, "正在保存参考图…");
    try {
      const {keys} = await post("api/inputs", data);
      keys.forEach((key) => addReference(key));
      saveDraft();
      writeText(status, `已保存到输入历史，共选中 ${references.length} 张。`);
      if (historyKind === "input") loadHistory("input", 1);
    } catch (error) {
      fileInput.disabled = false;
      writeText(status, "");
      showFormError(error instanceof TypeError ? "上传中断，请检查连接后重选。" : error.message, "references");
    } finally {
      uploading = fileInput.disabled = false;
      if (submitStatus.dataset.waiting) {
        delete submitStatus.dataset.waiting;
        writeText(submitStatus, "");
      }
      updateReferenceCount();
    }
  });
}

let catalogVersion = 0;
function bindRefresh(button, status, path, label, key, update) {
  button?.addEventListener("click", async () => {
    if (button.hasAttribute("aria-busy")) return;
    button.setAttribute("aria-busy", "true");
    button.setAttribute("aria-disabled", "true");
    status.className = "hint";
    writeText(status, `正在扫描 ${label} 文件…`);
    const version = catalogVersion;
    try {
      const result = await post(path);
      // A slow HTTP reply must not undo a newer catalog published by another browser.
      if (version === catalogVersion) update(result[key]);
      const count = result[key].length;
      if (result.errors) status.className = "error";
      writeText(status, `${label} 列表已刷新 · ${count} 个可用` +
        (result.errors ? `。${result.errors} 个文件无法读取，请检查后重试。` :
          count ? "" : "。请检查模型目录或配置，文件复制完成后再刷新。"));
    } catch (error) {
      status.className = "error";
      writeText(status, error instanceof TypeError ? "无法连接工作台，请检查连接后重新刷新。" : error.message);
    } finally {
      button.removeAttribute("aria-busy");
      button.removeAttribute("aria-disabled");
    }
  });
}

const unet = byId("dit_file");
const refreshUnets = byId("refresh-unets");
function checkUnet() {
  if (!unet) return;
  const missing = byId("unet-missing");
  missing.hidden = !unet.selectedOptions[0]?.dataset.waiting;
  unet.setCustomValidity(missing.hidden ? "" : missing.textContent);
  if (invalidField !== unet) {
    if (missing.hidden) {
      unet.removeAttribute("aria-invalid");
      unet.removeAttribute("aria-describedby");
    } else {
      unet.setAttribute("aria-invalid", "true");
      unet.setAttribute("aria-describedby", missing.id);
    }
  }
}
unet?.addEventListener("change", () => {
  unet.querySelector("option[data-waiting]")?.remove();
  checkUnet();
  writeText(byId("unet-status"), "");
});
bindRefresh(refreshUnets, byId("unet-status"), "api/unets/refresh", "UNet", "unets", (unets) => {
  updateOptions(unet, unets);
  checkUnet();
});

const addLora = byId("add-lora");
const refreshLoras = byId("refresh-loras");
let appendLora;
let updateLoras;
if (addLora) {
  const list = byId("lora-list");
  const template = byId("lora-template").content;
  const choices = template.querySelector("select");
  const status = byId("lora-status");
  const missing = byId("lora-missing");
  const max = Number(form.dataset.maxLoras);
  updateLoras = (names) => {
    if (names) updateOptions(choices, names, false);
    const available = choices.options.length;
    const count = list.children.length;
    writeText(byId("lora-available"), `${available} 个可用`);
    byId("lora-unavailable").hidden = available > 0;
    addLora.disabled = !available || count >= max;
    let unavailable = false;
    Array.from(list.children).forEach((row, index) => {
      const select = row.querySelector("select");
      if (names) updateOptions(select, names);
      const waiting = Boolean(select.selectedOptions[0]?.dataset.waiting);
      select.setCustomValidity(waiting ? missing.textContent : "");
      if (waiting) unavailable = true;
      row.querySelector("legend").textContent = `第 ${index + 1} 条 LoRA`;
      row.querySelector("[data-remove]").setAttribute("aria-label", `移除第 ${index + 1} 条 LoRA`);
    });
    missing.hidden = !unavailable;
    writeText(byId("lora-count"), count ? `${count}${unavailable ? " · 缺失" : ""}` : "");
  };
  appendLora = () => {
    const row = template.firstElementChild.cloneNode(true);
    row.querySelector("select").addEventListener("change", (event) => {
      event.target.querySelector("option[data-waiting]")?.remove();
      updateLoras();
    });
    row.querySelector("[data-remove]").addEventListener("click", () => {
      row.remove();
      if (!formError.hidden) clearFormError();
      updateLoras();
      saveDraft();
      (addLora.disabled ? refreshLoras || byId("loras-tab") : addLora).focus();
    });
    list.append(row);
    return row;
  };
  addLora.addEventListener("click", () => {
    appendLora().querySelector("select").focus();
    updateLoras();
    saveDraft();
  });
  bindRefresh(refreshLoras, status, "api/loras/refresh", "LoRA", "loras", updateLoras);
}

// Remember this browser's draft. Images live on the server; the browser stores only library keys.
const draftKey = `moss-studio:${root}:draft-v1`;
const draftFields = form.querySelectorAll("select[id], textarea[name], input[type=number][id], input[type=checkbox]");
function saveDraft() {
  const fields = {};
  for (const field of draftFields) {
    fields[field.name] = field.type === "checkbox" ? field.checked : field.value;
  }
  const loras = Array.from(form.querySelectorAll(".lora-row"), (row) =>
    [row.querySelector("select").value, row.querySelector("input").value]);
  try {
    localStorage.setItem(draftKey, JSON.stringify({fields, loras, generationMode, keys: references.map((item) => item.key),
      roles: references.map((item) => item.role?.value)}));
  } catch { /* Private browsing may disable storage. Server-side history is independent. */ }
}

function restoreChoice(select, name) {
  // The background ComfyUI scan may publish this option later. Never silently substitute a different model.
  if (name && !Array.from(select.options).some((item) => item.value === name)) {
    const waiting = new Option(`待识别或不可用：${name}`, name);
    waiting.dataset.waiting = "true";
    select.add(waiting);
  }
  select.value = name;
}

function restoreDraft() {
  let draft;
  try { draft = JSON.parse(localStorage.getItem(draftKey)); } catch { return; }
  if (!draft?.fields) return;
  for (const field of draftFields) {
    const value = draft.fields[field.name];
    if (field.type === "checkbox" && typeof value === "boolean") field.checked = value;
    if (typeof value !== "string") continue;
    if (field instanceof HTMLSelectElement) restoreChoice(field, value);
    else field.value = value;
  }
  if (addLora && Array.isArray(draft.loras)) {
    for (const pair of draft.loras.slice(0, Number(form.dataset.maxLoras))) {
      if (!Array.isArray(pair) || pair.length !== 2 || !pair.every((v) => typeof v === "string")) continue;
      const row = appendLora();
      restoreChoice(row.querySelector("select"), pair[0]);
      row.querySelector("input").value = pair[1];
    }
  }
  if (fileInput && Array.isArray(draft.keys)) {
    for (const [i, key] of draft.keys.slice(0, 4).entries()) {
      if (typeof key === "string" && /^(input|output|results)\/[^./][^/]*$/u.test(key)) addReference(key, draft.roles?.[i]);
    }
    if (draft.generationMode === "reference" || (!draft.generationMode && references.length)) generationMode = "reference";
  }
  for (const name of ["snapref_adapter", "step_cache"]) byId(name)?.dispatchEvent(new Event("change"));
}

async function requestJSON(path, options) {
  const response = await fetch(root + path, options);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(payload.error || "请求未能完成，请刷新页面后再试。");
    error.field = payload.field;
    throw error;
  }
  return payload;
}

function post(path, body) {
  return requestJSON(path, {method: "POST", body, headers: {"X-Moss-WebUI": "1"}});
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (submitButton.disabled || byId("settings").hidden) return;
  if (generationMode === "reference" && uploading) {
    submitStatus.dataset.waiting = "true";
    writeText(submitStatus, "参考图正在保存，请稍后再提交。");
    return;
  }
  if (generationMode === "reference" && !references.length) {
    showFormError("请添加参考图，或切换到「文生图」。", "references");
    return;
  }
  clearFormError();
  saveDraft();
  const data = new FormData(form);
  data.delete("references");
  if (generationMode === "reference") references.forEach(({key}) => data.append("reference_ids", key));
  submitButton.disabled = true;
  submitButton.setAttribute("aria-busy", "true");
  byId("view-proof").hidden = true;
  submitStatus.textContent = "正在提交任务…";
  try {
    const reply = await post("api/jobs", data);
    selectedImage = null;
    selectedId = reply.id;
    renderJobs();
    submitStatus.textContent = "已加入队列。";
    byId("view-proof").hidden = false;
  } catch (error) {
    submitStatus.textContent = "";
    showFormError(error instanceof TypeError ? "无法连接工作台。请先查看任务队列，再尝试重新提交。" : error.message, error.field);
  } finally {
    submitButton.disabled = false;
    submitButton.removeAttribute("aria-busy");
  }
});

const statusLabels = {queued: "排队中", loading: "准备模型", running: "正在生成", cancelling: "正在取消",
  ok: "已完成", cancelled: "已取消", error: "生成失败"};
const phaseLabels = {text_encoder: "编码提示词", dit_load: "载入 DiT", denoise: "采样去噪", decode: "解码成图"};
const active = (job) => ["loading", "running", "cancelling"].includes(job.status);
const cancellable = (job) => ["queued", "loading", "running"].includes(job.status);
const rowList = byId("queue-list");
const rows = new Map();
const pendingCancels = new Set();
const proofImage = byId("proof-image");
const download = byId("download");
const cancelSelected = byId("cancel-selected");
const progressBar = byId("progress-bar");
let jobs = [];
let selectedId = null;
let proofUrl = null;
let selectedImage = null;
let lastOutput = null;

function apiPath(id, name) { return `api/jobs/${id}/${name}`; }

function seconds(value) {
  const total = Math.max(0, Math.round(value));
  return total < 60 ? `${total} 秒` : `${Math.floor(total / 60)} 分 ${total % 60} 秒`;
}

function writeText(element, text) {
  if (element.textContent !== text) element.textContent = text;
}

const readMetadata = byId("read-metadata");
const metadataFile = byId("metadata-file");
const metadataStatus = byId("metadata-status");
const metadataError = byId("metadata-error");
const metadataResult = byId("metadata-result");
const applyMetadata = byId("apply-metadata");
let metadataRequest = 0;
let imageMetadata = null;

async function showMetadata(source, request) {
  const version = ++metadataRequest;
  metadataError.hidden = true;
  metadataResult.hidden = true;
  writeText(metadataStatus, `正在读取：${source}`);
  try {
    const {metadata} = await request();
    if (version !== metadataRequest) return;
    imageMetadata = metadata;
    if (!metadata) {
      writeText(metadataStatus, `${source} · 未找到 MossInfer 元数据。`);
      return;
    }
    byId("metadata-prompt").value = metadata.prompt ?? "";
    byId("metadata-negative").value = metadata.negative_prompt ?? "";
    writeText(byId("metadata-settings"), metadata.settings);
    const hasPrompts = metadata.prompt !== null || metadata.negative_prompt !== null;
    applyMetadata.hidden = !hasPrompts;
    metadataResult.hidden = false;
    writeText(metadataStatus, `${source} · ${hasPrompts ? "已读取" : "已读取生成参数；文件未保存提示词"}。`);
  } catch (error) {
    if (version !== metadataRequest) return;
    writeText(metadataStatus, "");
    metadataError.hidden = false;
    writeText(metadataError, error instanceof TypeError ? "暂时无法连接工作台，请重试。" : error.message);
  }
}

readMetadata.addEventListener("click", () => {
  const {path, name} = readMetadata.dataset;
  if (path) showMetadata(name, () => requestJSON(path));
});
metadataFile.addEventListener("change", () => {
  const [file] = metadataFile.files;
  metadataFile.value = "";
  if (!file) return;
  const body = new FormData();
  body.append("image", file);
  showMetadata(file.name, () => post("api/metadata", body));
});
applyMetadata.addEventListener("click", () => {
  if (!imageMetadata) return;
  for (const field of ["prompt", "negative_prompt"]) {
    if (imageMetadata[field] !== null) byId(field).value = imageMetadata[field];
  }
  navigate(generationMode);
  clearFormError();
  saveDraft();
  byId(imageMetadata.prompt !== null ? "prompt" : "negative_prompt").focus();
  writeText(submitStatus, "已填回 PNG 中的提示词。");
});

async function cancelJob(id) {
  if (pendingCancels.has(id)) return;
  const feedback = byId("queue-action");
  const focused = document.activeElement;
  const focusAfter = focused === cancelSelected ? byId("phase") : rows.get(id)?.querySelector(".job-pick");
  pendingCancels.add(id);
  renderJobs();
  try {
    const reply = await post(apiPath(id, "cancel"));
    writeText(feedback, reply.status === "cancelling" ? "已发送取消请求。" : `任务${statusLabels[reply.status]}。`);
  } catch (error) {
    writeText(feedback, error instanceof TypeError ? "暂时无法取消：与工作台的连接已中断。" : error.message);
  } finally {
    pendingCancels.delete(id);
    renderJobs();
    if (document.activeElement === document.body) focusAfter?.focus();
  }
}

const openViewer = byId("open-viewer");
const viewer = byId("viewer");
const stage = byId("viewer-stage");
const favorite = byId("favorite");
const favoriteStatus = byId("favorite-status");
let favoritePath = "";
let zoom = 1;
let fitted = true;
let drag = null;

function fitScale() {
  return Math.min(stage.clientWidth / proofImage.naturalWidth, stage.clientHeight / proofImage.naturalHeight);
}

function setZoom(scale, point) {
  if (!viewer.open || !proofImage.naturalWidth) return;
  const bounds = stage.getBoundingClientRect();
  const image = proofImage.getBoundingClientRect();
  const x = point?.clientX ?? bounds.left + bounds.width / 2;
  const y = point?.clientY ?? bounds.top + bounds.height / 2;
  const fit = fitScale();
  const min = Math.min(fit, 1) / 2, max = Math.max(fit * 2, 4);
  fitted = scale == null;
  zoom = fitted ? fit : Math.max(min, Math.min(max, scale));
  proofImage.width = Math.round(proofImage.naturalWidth * zoom);
  // Keep the pixel under the pointer (or the centre of the viewport) in place.
  stage.scrollLeft = fitted ? 0 : (x - image.left) * proofImage.width / image.width - (x - bounds.left);
  stage.scrollTop = fitted ? 0 : (y - image.top) * proofImage.height / image.height - (y - bounds.top);
  stage.toggleAttribute("data-pan", zoom > fit);
  byId("zoom-in").disabled = zoom >= max;
  byId("zoom-out").disabled = zoom <= min;
  writeText(byId("zoom-level"), `${Math.round(zoom * 100)}%`);
}

openViewer.addEventListener("click", () => {
  if (!proofImage.naturalWidth) return;
  // Show the already loaded frame, including a live preview, without another request.
  stage.append(proofImage);
  byId("viewer-actions").prepend(favorite);
  stage.before(favoriteStatus);
  viewer.showModal();
  setZoom();
});
byId("close-viewer").addEventListener("click", () => viewer.close());
viewer.addEventListener("close", () => {
  drag = null;
  proofImage.removeAttribute("width");
  openViewer.append(proofImage);
  download.before(favorite);
  byId("job-announcement").before(favoriteStatus);
  if (!openViewer.hidden) openViewer.focus({preventScroll: true});
});
byId("zoom-fit").addEventListener("click", () => setZoom());
byId("zoom-in").addEventListener("click", () => setZoom(zoom * 1.25));
byId("zoom-out").addEventListener("click", () => setZoom(zoom / 1.25));
new ResizeObserver(() => { if (viewer.open && fitted) setZoom(); }).observe(stage);
stage.addEventListener("wheel", (event) => {
  if (event.ctrlKey || event.metaKey) return;
  event.preventDefault();
  setZoom(zoom * (event.deltaY < 0 ? 1.15 : 1 / 1.15), event);
}, {passive: false});
proofImage.draggable = false;
stage.addEventListener("pointerdown", (event) => {
  if (event.pointerType !== "mouse" || event.button !== 0 || event.target !== proofImage) return;
  drag = {x: event.clientX, y: event.clientY, left: stage.scrollLeft, top: stage.scrollTop, moved: false};
  proofImage.setPointerCapture(event.pointerId);
});
stage.addEventListener("pointermove", (event) => {
  if (!drag || !(event.buttons & 1)) return;
  const dx = drag.x - event.clientX, dy = drag.y - event.clientY;
  if (Math.abs(dx) + Math.abs(dy) > 4) drag.moved = true;
  if (drag.moved) {
    stage.scrollLeft = drag.left + dx;
    stage.scrollTop = drag.top + dy;
  }
});
stage.addEventListener("pointercancel", () => { drag = null; });
stage.addEventListener("click", (event) => {
  const moved = drag?.moved;
  drag = null;
  if (moved) return;
  if (event.target === stage) viewer.close();
  else if (fitted) setZoom(Math.max(1, zoom * 2), event);
  else setZoom();
});

favorite.addEventListener("click", async () => {
  if (!favoritePath || favorite.hasAttribute("aria-busy")) return;
  const path = favoritePath;
  favorite.setAttribute("aria-busy", "true");
  favorite.removeAttribute("data-saved");
  writeText(byId("favorite-label"), "正在收藏…");
  writeText(favoriteStatus, "");
  try {
    const {filename} = await post(path);
    if (path !== favoritePath) return;
    favorite.setAttribute("data-saved", "");
    writeText(byId("favorite-label"), "已收藏");
    favoriteStatus.className = "hint";
    writeText(favoriteStatus, `已保存到 favo/${filename}`);
  } catch (error) {
    if (path !== favoritePath) return;
    writeText(byId("favorite-label"), "收藏到 favo");
    favoriteStatus.className = "error";
    writeText(favoriteStatus, error instanceof TypeError ? "连接中断，请重新收藏。" : error.message);
  } finally {
    if (path === favoritePath) favorite.removeAttribute("aria-busy");
  }
});

function setProof(url, alt, savePath) {
  proofImage.alt = alt;
  if (url === proofUrl) return;
  proofUrl = url;
  favoritePath = savePath;
  favorite.hidden = true;
  favorite.removeAttribute("aria-busy");
  favorite.removeAttribute("data-saved");
  writeText(byId("favorite-label"), "收藏到 favo");
  writeText(favoriteStatus, "");
  openViewer.hidden = !url;
  if (url) {
    proofImage.src = url;
    proofImage.hidden = false;
    byId("frame-empty").hidden = true;
  } else {
    if (viewer.open) viewer.close();
    proofImage.hidden = true;
    proofImage.removeAttribute("src");
    byId("frame-empty").hidden = false;
  }
}

proofImage.addEventListener("load", () => {
  favorite.hidden = !favoritePath;
  if (viewer.open && fitted) setZoom();
});
proofImage.addEventListener("error", () => {
  if (viewer.open) viewer.close();
  openViewer.hidden = favorite.hidden = true;
  proofImage.hidden = true;
  byId("frame-empty").hidden = false;
  byId("frame-title").textContent = "暂时无法显示图像";
  byId("frame-detail").textContent = selectedImage ? "请刷新图片历史，重新选择。" : "等待下一帧预览，或刷新页面后查看成图。";
});

function renderProof(job, saved) {
  byId("job-progress").hidden = !job;
  const isFinal = job?.status === "ok" || Boolean(saved);
  const key = saved?.key || (isFinal ? `output/${job.id}.png` : "");
  const input = key.startsWith("input/");
  const jpeg = /\.jpe?g$/i.test(key);
  const name = saved ? key.split("/")[1] : isFinal ? `成图 ${job.id.slice(0, 8)}` : "";
  const preview = job && active(job) && job.preview;
  const finalUrl = saved ? root + imagePath(key) : isFinal ? root + apiPath(job.id, "image.png") : null;
  const url = finalUrl || (preview ? `${root}${apiPath(job.id, "preview.png")}?v=${job.preview}` : null);
  if (url !== proofUrl && readMetadata.dataset.path) {
    metadataRequest++;
    imageMetadata = null;
    metadataResult.hidden = metadataError.hidden = true;
    writeText(metadataStatus, "");
  }
  const savePath = isFinal ? `${imagePath(key)}/favorite` : preview ? `api/images/preview/${job.id}/favorite?v=${job.preview}` : "";
  setProof(url, url ? `${input ? "参考图" : isFinal ? "成图" : "采样预览"}：${job?.prompt || name}` : "", savePath);
  download.hidden = !isFinal;
  writeText(download, jpeg ? "下载 JPEG ↓" : "下载 PNG ↓");
  readMetadata.disabled = !isFinal || jpeg;
  writeText(readMetadata, input ? "读取当前输入图" : "读取当前成图");
  readMetadata.dataset.path = saved ? `${imagePath(key)}?metadata=1` : isFinal ? apiPath(job.id, "metadata") : "";
  readMetadata.dataset.name = name;
  if (useReference) {
    useReference.hidden = !isFinal;
    useReference.dataset.key = key;
  }
  if (isFinal) download.href = `${finalUrl}?download=1`;
  else download.removeAttribute("href");
  writeText(byId("frame-tag"), input ? `INPUT / ${jpeg ? "JPEG" : "PNG"}` : isFinal ? "FINAL / PNG" : "PREVIEW");
  for (const pick of historyList.querySelectorAll("button")) pick.setAttribute("aria-pressed", String(pick.dataset.key === key));
  if (saved) {
    writeText(byId("proof-meta"), `${new Date(saved.time).toLocaleString("zh-CN")} · ${name}`);
    writeText(byId("job-announcement"), `已选择${input ? "输入" : "输出"}图片：${name}`);
    return;
  }
  const meta = job ? [`${job.width} × ${job.height} px`, job.model] : ["实时预览", "PNG 成图"];
  if (isFinal && job.seed != null) meta.push(`种子 ${job.seed}`);
  if (preview) meta.push(`第 ${job.preview_step} 步预览`);
  writeText(byId("proof-meta"), meta.join(" · "));
  if (!job) {
    writeText(byId("frame-title"), "等待生成");
    writeText(byId("frame-detail"), "在生成页填写提示词，点击「生成」。");
    return;
  }

  const progress = job.progress || {};
  const phase = job.status === "running" ? phaseLabels[progress.phase] || statusLabels.running : statusLabels[job.status];
  writeText(byId("phase"), phase);
  writeText(byId("job-announcement"), `${job.prompt}：${phase}`);
  const information = [];
  if (active(job) && progress.phase === "denoise") {
    information.push(`${progress.step} / ${progress.total_steps} 步`);
    if (progress.step > 0 && progress.step_seconds > 0) information.push(`本步 ${progress.step_seconds.toFixed(2)} 秒`);
  }
  if (Number.isFinite(progress.fraction) && active(job)) information.push(`${Math.floor(progress.fraction * 100)}%`);
  const eta = progress.eta_seconds ?? job.estimated_seconds;
  if (active(job) && job.status !== "cancelling" && Number.isFinite(eta)) information.push(`约剩 ${seconds(eta)}`);
  const elapsed = job.elapsed_seconds ?? progress.elapsed_seconds;
  if (isFinal && Number.isFinite(elapsed)) information.push(`用时 ${seconds(elapsed)}`);
  writeText(byId("progress-meta"), information.join(" · "));
  const timings = [];
  for (const [key, label] of Object.entries({load: "加载", encode: "编码", denoise: "去噪", decode: "解码", other: "其他"})) {
    const value = job.timings?.[key];
    if (Number.isFinite(value)) timings.push(`${label} ${value.toFixed(1)} 秒`);
  }
  if (job.cache_calls) timings.push(`缓存复用 ${job.cache_reused} / ${job.cache_calls} 次`);
  if (job.cfg_truncated_steps) timings.push(`后 ${job.cfg_truncated_steps} 步仅正向`);
  const breakdown = byId("timings");
  breakdown.hidden = !timings.length;
  if (breakdown.dataset.text !== timings.join("\n")) {
    breakdown.dataset.text = timings.join("\n");
    breakdown.replaceChildren(...timings.map((text) => {
      const part = document.createElement("span");
      part.textContent = text;
      return part;
    }));
  }
  progressBar.hidden = !active(job);
  if (Number.isFinite(progress.fraction)) progressBar.value = progress.fraction;
  else progressBar.removeAttribute("value");
  cancelSelected.hidden = !cancellable(job);
  cancelSelected.disabled = pendingCancels.has(job.id);
  cancelSelected.onclick = () => cancelJob(job.id);
  byId("job-error").hidden = !job.error;
  writeText(byId("job-error"), job.error || "");
  const warnings = job.warnings || [];
  byId("warning-box").hidden = warnings.length === 0;
  const warningList = byId("warnings");
  if (warningList.dataset.text !== JSON.stringify(warnings)) {
    warningList.dataset.text = JSON.stringify(warnings);
    warningList.replaceChildren(...warnings.map((warning) => {
      const item = document.createElement("li");
      item.textContent = warning;
      return item;
    }));
  }
  if (!url) {
    writeText(byId("frame-title"), phase);
    const copy = {queued: "前面的任务结束后，工作台会自动开始这张图。",
      cancelling: "引擎将在当前操作可以中断时停止。", cancelled: "可调整参数并再次加入队列。",
      error: "查看上方引擎信息，调整设置后可再次提交。"};
    writeText(byId("frame-detail"), copy[job.status] || "引擎正在处理任务。预览启用后，采样途中会更新。");
  }
}

function renderJobs() {
  const running = jobs.filter(active);
  const waiting = jobs.filter((job) => job.status === "queued");
  const finished = jobs.filter((job) => !active(job) && job.status !== "queued").reverse();
  const current = selectedImage ? null : jobs.find((job) => job.id === selectedId) || running[0] || waiting[0] || finished[0];
  renderProof(current, selectedImage || (!current && lastOutput));
  const seed = finished.find((job) => job.status === "ok" && Number.isSafeInteger(job.seed))?.seed;
  reuseSeed.disabled = seed == null;
  reuseSeed.dataset.seed = seed ?? "";
  reuseSeed.title = seed == null ? "生成完成后可复用种子" : `复用最近生成的种子 ${seed}`;
  const summary = `${running.length} 个运行 · ${waiting.length} 个等待`;
  writeText(byId("queue-count"), summary);
  writeText(byId("queue-summary"), summary);
  writeText(byId("active-count"), String(running.length + waiting.length || ""));
  byId("queue-empty").hidden = jobs.length > 0;
  for (const [id, row] of rows) {
    if (!jobs.some((job) => job.id === id)) {
      row.remove();
      rows.delete(id);
    }
  }
  const ordered = [...running, ...waiting, ...finished];
  ordered.forEach((job, index) => {
    let row = rows.get(job.id);
    if (!row) {
      row = byId("job-row").content.firstElementChild.cloneNode(true);
      row.querySelector(".job-pick").addEventListener("click", () => {
        selectedImage = null;
        selectedId = job.id;
        renderJobs();
        byId("proof-heading").focus();
      });
      row.querySelector(".row-cancel").addEventListener("click", () => cancelJob(job.id));
      rows.set(job.id, row);
    }
    const pick = row.querySelector(".job-pick");
    const cancel = row.querySelector(".row-cancel");
    pick.setAttribute("aria-pressed", String(current?.id === job.id));
    writeText(row.querySelector(".job-name"), job.prompt);
    writeText(row.querySelector(".job-spec"), `${job.model} · ${job.width} × ${job.height} · ${job.steps} 步`);
    const badge = row.querySelector(".job-status");
    badge.dataset.state = job.status;
    writeText(badge, statusLabels[job.status]);
    cancel.setAttribute("aria-label", `取消任务：${job.prompt}`);
    cancel.hidden = !cancellable(job);
    cancel.disabled = pendingCancels.has(job.id);
    if (rowList.children[index] !== row) rowList.insertBefore(row, rowList.children[index] || null);
  });
}

const historyList = byId("history-list");
const historyStatus = byId("history-status");
const historyError = byId("history-error");
let historyKind = "output";
let historyPage = 1;
let historyRequest = 0;

function historyItem(item) {
  const date = new Date(item.time);
  const row = document.createElement("li");
  const pick = document.createElement("button");
  pick.className = "history-pick";
  pick.type = "button";
  pick.dataset.key = item.key;
  pick.title = `${date.toLocaleString("zh-CN")} · ${item.key.split("/")[1]}`;
  pick.setAttribute("aria-label", `查看 ${pick.title}`);
  const img = new Image(256, 256);
  img.alt = "";
  img.loading = "lazy";
  img.src = root + imagePath(item.key) + `?thumbnail=1&v=${item.time}`;
  const caption = document.createElement("time");
  caption.dateTime = date.toISOString();
  caption.textContent = date.toLocaleDateString("zh-CN", {month: "2-digit", day: "2-digit"}) + " " +
    date.toLocaleTimeString("zh-CN", {hour: "2-digit", minute: "2-digit", hour12: false});
  img.onerror = () => {
    pick.disabled = true;
    caption.textContent = "无法读取";
  };
  pick.addEventListener("click", () => {
    selectedImage = item;
    selectedId = null;
    renderJobs();
    byId("proof-heading").focus();
    byId("proof-heading").scrollIntoView({block: "start"});
  });
  pick.append(img, caption);
  row.append(pick);
  return row;
}

async function loadHistory(kind = historyKind, page = historyPage) {
  const version = ++historyRequest;
  const switched = kind !== historyKind;
  historyKind = kind;
  historyPage = page;
  for (const type of ["input", "output"]) byId(`history-${type}`).setAttribute("aria-pressed", String(kind === type));
  if (switched) {
    historyList.replaceChildren();
    byId("history-pages").hidden = true;
  }
  historyError.hidden = true;
  historyList.setAttribute("aria-busy", "true");
  writeText(historyStatus, "正在读取…");
  try {
    const result = await requestJSON(`api/images?kind=${kind}&page=${page}`);
    if (version !== historyRequest) return;
    historyPage = result.page;
    if (kind === "output" && result.page === 1) lastOutput = result.items[0] || null;
    if (selectedImage && (selectedImage.key.startsWith("input/") === (kind === "input")) && !result.total) selectedImage = null;
    const focused = historyList.contains(document.activeElement) ? document.activeElement.dataset.key : null;
    historyList.replaceChildren(...result.items.map(historyItem));
    writeText(historyStatus, result.total ? `共 ${result.total} 张 · 最新在前` :
      kind === "input" ? "添加参考图后会保存在这里。" : "生成的图片会保存在这里。");
    byId("history-pages").hidden = result.pages <= 1;
    byId("history-prev").disabled = result.page === 1;
    byId("history-next").disabled = result.page >= result.pages;
    writeText(byId("history-page"), `${result.page} / ${result.pages}`);
    renderJobs();
    if (focused) (Array.from(historyList.querySelectorAll("button")).find((b) => b.dataset.key === focused) || byId("history-heading")).focus();
  } catch (error) {
    if (version !== historyRequest) return;
    writeText(historyStatus, "");
    writeText(historyError, error instanceof TypeError ? "无法连接工作台，请点击刷新重试。" : error.message);
    historyError.hidden = false;
  } finally {
    if (version === historyRequest) historyList.removeAttribute("aria-busy");
  }
}

for (const kind of ["input", "output"]) byId(`history-${kind}`).addEventListener("click", () => loadHistory(kind, 1));
byId("refresh-history").addEventListener("click", () => loadHistory());
byId("history-prev").addEventListener("click", () => loadHistory(historyKind, historyPage - 1));
byId("history-next").addEventListener("click", () => loadHistory(historyKind, historyPage + 1));

function updateOptions(select, names, keepSelection = true) {
  if (!select) return;
  const options = Array.from(select.options);
  const blank = options[0]?.value === "" ? options.shift() : null;
  const available = options.filter((option) => !option.dataset.waiting);
  if (names.length === available.length && names.every((name, i) => name === available[i].value)) return false;
  const selected = select.value;
  const choices = names.map((name) => new Option(name, name));
  if (blank) choices.unshift(blank);
  select.replaceChildren(...choices);
  if (keepSelection && selected) restoreChoice(select, selected);
  return true;
}

const cacheKinds = {dit: "UNet / DiT", text_encoder: "文本编码器", mini_encoder_projection: "Mini Encoder 投影",
  vision: "视觉编码器", vae_encoder: "VAE 编码器", vae_decoder: "VAE 解码器", control: "Control 适配器",
  lora: "LoRA 旁路", time_embedding: "时间嵌入"};
const cacheRefresh = byId("refresh-cache");
const cacheContent = byId("cache-content");
const cacheError = byId("cache-error");
const cacheStatus = byId("cache-status");
let cacheRequest;
let cacheTimer;
function scheduleCache() {
  // The jobs and memory events often describe the same transition.
  clearTimeout(cacheTimer);
  cacheTimer = setTimeout(loadCache, 50);
}
function cacheSize(bytes) {
  if (bytes >= 2 ** 30) return `${(bytes / 2 ** 30).toFixed(2)} GiB`;
  if (bytes >= 2 ** 20) return `${(bytes / 2 ** 20).toFixed(1)} MiB`;
  return bytes >= 1024 ? `${(bytes / 1024).toFixed(1)} KiB` : `${bytes} B`;
}

function writeSize(element, bytes) {
  writeText(element, cacheSize(bytes));
  element.title = `${bytes.toLocaleString("zh-CN")} 字节`;
}

function cacheRow(model) {
  const row = byId("cache-row").content.firstElementChild.cloneNode(true);
  const notes = [];
  if (model.total_blocks) {
    const source = {host: "其余从内存读取", file: "其余从磁盘读取"}[model.stream_source];
    notes.push(`显存驻留 ${model.resident_blocks}/${model.total_blocks} 块` + (source ? `，${source}` : ""));
  }
  if (model.host_aux_only) notes.push("内存仅保留辅助权重");
  if (model.kind === "dit" && model.adapters.length) notes.push(`已合并 LoRA：${model.adapters.join("、")}`);
  writeText(row.querySelector("strong"), cacheKinds[model.kind] || model.kind);
  writeText(row.querySelector(".cache-name"), model.name || model.adapters.join("、"));
  writeText(row.querySelector(".hint"), notes.join(" · "));
  writeSize(row.querySelector("[data-host]"), model.host_bytes);
  writeSize(row.querySelector("[data-vram]"), model.vram_bytes);
  return row;
}

function renderCache({state, phase, models, model, device, device_index}) {
  cacheContent.hidden = models === null;
  if (!models) {
    writeText(cacheStatus, state === "releasing" ? "正在卸载模型…" : "正在准备模型，稍后自动更新。");
    return;
  }
  const time = new Date().toLocaleTimeString("zh-CN", {hour12: false});
  const snapshot = phase ? `${phaseLabels[phase] || phase}开始时的快照` : `${models.length} 个缓存组件`;
  writeText(cacheStatus, `${snapshot} · ${time} 读取`);
  const gpu = device_index == null ? "" : `GPU ${device_index}${device ? ` · ${device}` : ""}`;
  writeText(byId("cache-device"), [model, gpu].filter(Boolean).join(" · "));
  byId("cache-empty").hidden = models.length > 0;
  byId("cache-table").hidden = !models.length;
  writeText(byId("cache-empty"), phase ? "这个阶段开始时还没有缓存权重。" :
    state === "unloaded" ? "模型未加载。下次生成时会自动加载。" : "当前没有缓存的模型权重。生成时会按需加载。");
  byId("cache-list").replaceChildren(...models.map(cacheRow));
  for (const key of ["host", "vram"]) {
    writeSize(byId(`cache-${key}`), models.reduce((sum, row) => sum + row[`${key}_bytes`], 0));
  }
}

async function loadCache() {
  if (byId("cache-panel").hidden || document.hidden) return;
  clearTimeout(cacheTimer);
  cacheRequest?.abort();
  const request = cacheRequest = new AbortController();
  const timeout = setTimeout(() => request.abort(), 10000);
  cacheRefresh.setAttribute("aria-busy", "true");
  cacheRefresh.setAttribute("aria-disabled", "true");
  cacheError.hidden = true;
  writeText(cacheStatus, "正在读取模型缓存…");
  try {
    const result = await requestJSON("api/model-cache", {signal: request.signal});
    if (request === cacheRequest) renderCache(result);
  } catch (error) {
    if (request !== cacheRequest) return;
    writeText(cacheStatus, cacheContent.hidden ? "" : "正在显示上次读取的快照");
    writeText(cacheError, request.signal.aborted ? "读取超时，请刷新状态重试。" :
      error instanceof TypeError ? "无法连接工作台，请检查连接后刷新。" : error.message);
    cacheError.hidden = false;
  } finally {
    clearTimeout(timeout);
    if (request === cacheRequest) {
      cacheRequest = null;
      cacheRefresh.removeAttribute("aria-busy");
      cacheRefresh.removeAttribute("aria-disabled");
    }
  }
}
cacheRefresh.addEventListener("click", () => { if (!cacheRefresh.hasAttribute("aria-busy")) loadCache(); });
document.addEventListener("visibilitychange", loadCache);

restoreDraft();
checkUnet();
syncSliders();
updateLoras?.();
function restoreWorkspace(initial = false) {
  const view = modeLinks.find((link) => link.hash === location.hash);
  if (view || !location.hash || initial) showWorkspace(view ? view.hash.slice(1) : generationMode);
  if (initial && !location.hash) history.replaceState(null, "", `#${generationMode}`);
}
restoreWorkspace(true);
window.addEventListener("hashchange", () => {
  const previous = generationMode;
  restoreWorkspace();
  if (previous !== generationMode) saveDraft();
});
form.addEventListener("input", saveDraft);
form.addEventListener("change", saveDraft);
loadHistory();
const scanStatus = byId("scan-status");
const releaseButton = byId("release-memory");
const memoryStatus = byId("memory-status");
const memoryError = byId("memory-error");
const memoryLabels = {empty: "未加载模型", ready: "模型已加载", busy: "队列忙碌", releasing: "正在卸载…",
  released: "模型已卸载", error: "卸载失败"};
let memoryState = null;
let releasing = false;
function renderMemory() {
  const busy = releasing || memoryState === "releasing";
  releaseButton.disabled = busy || !["ready", "error"].includes(memoryState);
  if (busy) releaseButton.setAttribute("aria-busy", "true");
  else releaseButton.removeAttribute("aria-busy");
  writeText(memoryStatus, busy ? memoryLabels.releasing : memoryLabels[memoryState] || "");
}
releaseButton.addEventListener("click", async () => {
  if (releaseButton.disabled) return;
  releasing = true;
  memoryError.hidden = true;
  renderMemory();
  try {
    await post("api/release");
    // The queue stream reports the result to every browser, including a new job that may already be loading.
  } catch (error) {
    writeText(memoryError, error instanceof TypeError ? "无法确认卸载结果，请检查连接后重试。" : error.message);
    memoryError.hidden = false;
  } finally {
    releasing = false;
    renderMemory();
  }
});
const stream = new EventSource(root + "api/events" + (scanStatus || refreshLoras || refreshUnets ? "?assets=1" : ""));
stream.addEventListener("memory", (event) => {
  memoryState = JSON.parse(event.data);
  if (memoryState !== "error") memoryError.hidden = true;
  renderMemory();
  // The first event after every reconnect is authoritative, even in the same busy phase.
  scheduleCache();
});
stream.addEventListener("assets", (event) => {
  const {names, status, progress} = JSON.parse(event.data);
  if (scanStatus) {
    writeText(scanStatus, status);
    writeText(byId("scan-progress"), progress);
  }
  if (!names) return;
  catalogVersion++;
  for (const [field, labels] of Object.entries(names)) {
    if (field === "lora") continue;
    const changed = updateOptions(byId(field), labels);
    if (changed && field === "dit_file" && !refreshUnets?.hasAttribute("aria-busy")) writeText(byId("unet-status"), "");
  }
  checkUnet();
  if (names.lora) updateLoras?.(names.lora);
});
stream.addEventListener("jobs", (event) => {
  const incoming = JSON.parse(event.data);
  // Refresh on phase boundaries, never on every denoising step.
  const current = incoming.find(active);
  const previous = jobs.find(active);
  if (current?.id !== previous?.id || current?.status !== previous?.status ||
      current?.progress?.phase !== previous?.progress?.phase ||
      (!current && incoming.at(-1)?.id !== jobs.at(-1)?.id)) scheduleCache();
  if (historyKind === "output" && historyPage === 1 && incoming.some((job) =>
    job.status === "ok" && !jobs.some((old) => old.id === job.id && old.status === "ok"))) loadHistory();
  if (jobs.some((job) => job.id === selectedId) && !incoming.some((job) => job.id === selectedId)) selectedId = null;
  jobs = incoming;
  renderJobs();
});
stream.addEventListener("open", () => {
  byId("connection").dataset.state = "online";
  writeText(byId("connection"), "已连接");
  byId("reconnect").hidden = true;
});
stream.addEventListener("error", () => {
  memoryState = null;
  clearTimeout(cacheTimer);
  cacheRequest?.abort();
  cacheRequest = null;
  cacheRefresh.removeAttribute("aria-busy");
  cacheRefresh.removeAttribute("aria-disabled");
  writeText(cacheStatus, "连接中断，模型缓存状态可能已变化。重新连接后自动更新。");
  renderMemory();
  byId("connection").dataset.state = "waiting";
  writeText(byId("connection"), "连接中断");
  byId("reconnect").hidden = false;
});
