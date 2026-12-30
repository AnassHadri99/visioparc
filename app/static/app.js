"use strict";
const $ = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";
const MINE = "mon-parking";
let parkings = [], current = null, blob = null, plan = [], ticket = 0;
let frames = [], counts = [], position = 0, playing = false, timer = 0;
let before = null, shown = 0, animation = 0;

const node = (tag, props = {}) => Object.assign(document.createElement(tag), props);

const OFFLINE = "Le serveur ne répond pas. Réessayez dans un instant.";
function fail(message) { $("erreur").textContent = message; $("erreur").hidden = !message; }

// Les cadres sont reutilises d'une photo a l'autre : un changement d'etat devient visible.
function draw(places, changed = new Set()) {
  const layer = $("calque");
  const known = new Map([...layer.querySelectorAll("rect")].map((box) => [box.dataset.id, box]));
  const labels = [];
  const boxes = places.map((p) => {
    const box = known.get(p.id) || document.createElementNS(SVG, "rect");
    const attributes = { x: p.x * 1000, y: p.y * 750, width: p.w * 1000, height: p.h * 750, rx: 5 };
    Object.entries(attributes).forEach(([key, value]) => box.setAttribute(key, value));
    box.dataset.id = p.id;
    box.setAttribute("class", `${p.state || "plan"}${p.uncertain ? " doute" : ""}${changed.has(p.id) ? " bouge" : ""}`);
    if (p.state !== "occupee" || p.uncertain) {
      const label = document.createElementNS(SVG, "text");
      label.setAttribute("class", "num");
      label.setAttribute("x", p.x * 1000 + 5); label.setAttribute("y", p.y * 750 + 17);
      label.textContent = p.id;
      labels.push(label);
    }
    return box;
  });
  layer.replaceChildren(...boxes, ...labels);
}

function countTo(target) {
  cancelAnimationFrame(animation);
  const from = shown, start = performance.now();
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) { shown = target; $("libres").textContent = target; return; }
  const step = (now) => {
    const part = Math.min(1, (now - start) / 500);
    shown = Math.round(from + (target - from) * (1 - (1 - part) ** 3));
    $("libres").textContent = shown;
    if (part < 1) animation = requestAnimationFrame(step);
  };
  animation = requestAnimationFrame(step);
}

function movements(places) {
  if (!before) return new Set();
  const moved = places.filter((p) => before.get(p.id) !== undefined && before.get(p.id) !== p.state);
  const time = frames[position].time;
  const line = (state, one, many) => {
    const names = moved.filter((p) => p.state === state).map((p) => p.id);
    if (!names.length) return [];
    const item = node("li"), text = node("span");
    const label = names.length > 4 ? `${names.length} places` : names.join(", ");
    text.append(node("span", { className: state === "libre" ? "l" : "o", textContent: label }), ` ${names.length > 1 ? many : one}`);
    item.append(node("time", { textContent: time }), text);
    return [item];
  };
  $("fil").prepend(...line("libre", "vient de se libérer", "viennent de se libérer"), ...line("occupee", "vient d'être prise", "viennent d'être prises"));
  while ($("fil").children.length > 5) $("fil").lastChild.remove();
  return new Set(moved.map((p) => p.id));
}

function show(result, frame) {
  const free = result.places.filter((p) => p.state === "libre");
  const doubt = result.places.filter((p) => p.uncertain);
  const rate = Math.round((100 * result.occupied) / result.total);
  countTo(result.free);
  $("libres").classList.toggle("plein", result.free === 0);
  $("phrase").textContent = `${result.free > 1 ? "places libres" : "place libre"} sur ${result.total}`;
  $("occupees").textContent = `${result.occupied} occupée${result.occupied > 1 ? "s" : ""}`;
  $("anneau").style.strokeDashoffset = 100 - rate;
  $("taux").textContent = `${rate} %`;
  $("liste").replaceChildren(...free.map((p) => node("li", { textContent: p.id })));
  $("doutes").replaceChildren(...doubt.map((p) =>
    node("li", { textContent: `${p.id} · ${Math.round(p.confidence * 100)} %` })));
  $("bloc-doute").hidden = !doubt.length;
  $("bloc-liste").hidden = !free.length;
  $("resultat").hidden = false; $("attente").hidden = true;
  draw(result.places, frame >= 0 ? movements(result.places) : undefined);
  before = frame >= 0 ? new Map(result.places.map((p) => [p.id, p.state])) : null;
}

function clearResult() {
  ["resultat", "bloc-doute", "bloc-liste"].forEach((id) => { $(id).hidden = true; });
  $("attente").hidden = false;
}

async function analyse() {
  const mine = ++ticket;
  fail(""); $("scene").classList.add("analyse");
  const form = new FormData();
  if (blob) form.append("photo", blob, blob.name || "photo.jpg");
  const frame = fromCamera ? position : -1;
  if (current === MINE) form.append("spaces", JSON.stringify(plan)); else form.append("parking_id", current);
  try {
    const answer = await fetch("/predict", { method: "POST", body: form });
    const body = await answer.json();
    if (mine !== ticket) return;
    if (!answer.ok) { clearResult(); draw(plan); fail(body.message || "La demande a été refusée."); return; }
    show(body, frame);
    if (frame >= 0) { counts[frame] = body.free; drawCurve(body.total); }
  } catch {
    if (mine === ticket) fail(OFFLINE);
  } finally {
    if (mine === ticket) {
      $("scene").classList.remove("analyse");
      $("aide").textContent = current === MINE ? help() : "";
    }
  }
}

const help = () => plan.length
  ? `${plan.length} places. Cliquez sur un cadre pour le retirer, faites glisser pour en ajouter un.`
  : "Choisissez 5 à 24 photos de la même caméra, prises à des heures différentes.";

function display(file) {
  blob = file;
  const old = $("photo").src;
  $("photo").src = URL.createObjectURL(file);
  if (old.startsWith("blob:")) URL.revokeObjectURL(old);
  $("photo").hidden = false; $("vide").hidden = true;
  $("scene").classList.toggle("libre-format", current === MINE);
}

async function openSample(sample, button) {
  document.querySelectorAll(".vignette").forEach((v) => v.setAttribute("aria-pressed", v === button));
  const wanted = current;
  const file = await (await fetch(`/demo/${sample.file}`)).blob();
  if (wanted !== current) return;
  draw([]); display(file); await analyse();
}

function storePlan() { try { localStorage.setItem(MINE, JSON.stringify(plan)); } catch { /* navigation privee */ } }
function readPlan() { try { return JSON.parse(localStorage.getItem(MINE)) || []; } catch { return []; } }

// --- Camera en direct (rediffusion d'une vraie journee) ---
let fromCamera = false;

function drawCurve(total) {
  const x = (i) => 26 + (i * 268) / Math.max(1, frames.length - 1);
  const y = (value) => 80 - (value * 70) / total;
  const known = counts.map((value, i) => [i, value]).filter(([, value]) => value !== undefined);
  const make = (tag, attributes, text) => {
    const item = document.createElementNS(SVG, tag);
    Object.entries(attributes).forEach(([key, value]) => item.setAttribute(key, value));
    if (text !== undefined) item.textContent = text;
    return item;
  };
  const line = known.map(([i, value]) => `${x(i)},${y(value)}`).join(" ");
  $("courbe").replaceChildren(
    make("line", { class: "axe", x1: 26, x2: 294, y1: 80, y2: 80 }),
    make("text", { x: 0, y: 84 }, 0), make("text", { x: 0, y: 14 }, total),
    make("text", { x: 26, y: 97 }, frames[0].time), make("text", { x: 266, y: 97 }, frames.at(-1).time),
    make("polygon", { class: "aire", points: `${x(known[0][0])},80 ${line} ${x(known.at(-1)[0])},80` }),
    make("polyline", { class: "ligne", points: line }),
    make("circle", { cx: x(position), cy: y(counts[position] ?? 0), r: 5 }),
  );
  const [busy, least] = known.reduce((best, item) => (item[1] < best[1] ? item : best), known[0]);
  $("pointe").textContent = `Moment le plus chargé jusqu'ici : ${frames[busy].time}, ${least} libre${least > 1 ? "s" : ""}`;
  $("bloc-courbe").hidden = $("bloc-fil").hidden = false;
}

async function openFrame(index) {
  clearTimeout(timer);
  if (index !== position + 1) before = null;
  position = index; fromCamera = true;
  $("heure").value = index; $("horloge").textContent = frames[index].time;
  const wanted = current;
  const file = await (await fetch(`/demo/${frames[index].file}`)).blob();
  if (wanted !== current || index !== position || !fromCamera) return;
  display(file); await analyse();
  if (wanted === current && playing && fromCamera) {
    timer = setTimeout(() => playFrame((position + 1) % frames.length), Number($("vitesse").value));
  }
}

// Si le reseau coupe, la lecture s'arrete et la page le dit.
function playFrame(index) {
  openFrame(index).catch(() => { setPlaying(false); fail(OFFLINE); });
}

function setPlaying(value) {
  playing = value; clearTimeout(timer);
  $("lecture").textContent = value ? "Pause" : "Reprendre";
  $("scene").classList.toggle("lecture", value);
  if (value) playFrame(position);
}

function stopCamera() {
  playing = false; fromCamera = false; before = null; clearTimeout(timer);
  $("lecture").textContent = "Reprendre";
  $("scene").classList.remove("lecture");
}

function select(id) {
  stopCamera();
  current = id; ticket++; fail(""); clearResult(); draw([]); $("aide").textContent = "";
  document.querySelectorAll("#parkings button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.id === id));
  const custom = id === MINE;
  $("scene").classList.toggle("dessin", custom);
  $("fil").replaceChildren();
  $("trouver").hidden = $("essayer").hidden = $("analyser").hidden = !custom;
  $("envoyer").hidden = $("direct").hidden = false;
  $("bloc-courbe").hidden = $("bloc-fil").hidden = true;
  $("lien-conducteur").href = custom ? "/conducteur" : `/conducteur?parking=${id}`;
  $("exemples").replaceChildren();
  blob = null; plan = []; frames = []; counts = []; position = 0;
  if (custom) {
    $("direct").hidden = true;
    plan = readPlan();
    $("photo").hidden = true; $("vide").hidden = false;
    $("envoyer").hidden = !plan.length;
    $("aide").textContent = plan.length ? "Vos places sont enregistrées. Envoyez une nouvelle photo." : help();
    return;
  }
  const parking = parkings.find((p) => p.id === id);
  $("exemples").replaceChildren(...parking.samples.map((sample) => {
    const button = node("button", { type: "button", className: "vignette" });
    button.append(node("img", { src: `/demo/${sample.file}`, alt: "" }), node("span", { textContent: sample.title }));
    button.onclick = () => { stopCamera(); $("bloc-courbe").hidden = $("bloc-fil").hidden = true; openSample(sample, button).catch(() => fail(OFFLINE)); };
    return button;
  }));
  frames = parking.day;
  $("heure").max = frames.length - 1;
  setPlaying(true);
}

async function findPlaces(files) {
  const mine = ++ticket;
  fail(""); clearResult(); draw([]); display(files[0]);
  $("trouver").disabled = $("essayer").disabled = true;
  $("aide").textContent = `L'IA observe ${files.length} photos. Comptez environ une seconde par photo.`;
  const form = new FormData();
  files.forEach((file) => form.append("photos", file, file.name));
  try {
    const answer = await fetch("/layout", { method: "POST", body: form });
    const body = await answer.json();
    if (mine !== ticket) return;
    if (!answer.ok) { fail(body.message || "La demande a été refusée."); $("aide").textContent = help(); return; }
    plan = body.spaces; storePlan(); draw(plan);
    $("envoyer").hidden = false;
    $("aide").textContent = `${body.total} places trouvées. Cliquez sur un cadre en trop pour le retirer.`;
  } catch {
    if (mine === ticket) fail(OFFLINE);
  } finally { $("trouver").disabled = $("essayer").disabled = false; }
}

function enableDrawing() {
  let start = null;
  const point = (event) => {
    const area = $("calque").getBoundingClientRect();
    const clamp = (value) => Math.min(1, Math.max(0, value));
    return [clamp((event.clientX - area.left) / area.width), clamp((event.clientY - area.top) / area.height)];
  };
  const nextId = () => `P${Math.max(0, ...plan.map((p) => Number(p.id.slice(1)) || 0)) + 1}`;
  const box = (a, b) => ({
    id: nextId(),
    x: Math.min(a[0], b[0]), y: Math.min(a[1], b[1]), w: Math.abs(a[0] - b[0]), h: Math.abs(a[1] - b[1]),
  });
  $("calque").onpointerdown = (event) => {
    if (current !== MINE || !blob) return;
    start = point(event); $("calque").setPointerCapture(event.pointerId);
  };
  $("calque").onpointermove = (event) => { if (start) draw([...plan, box(start, point(event))]); };
  $("calque").onpointerup = (event) => {
    if (!start) return;
    const end = point(event), space = box(start, end); start = null;
    if (space.w > 0.015 && space.h > 0.015) plan.push(space);
    else {
      // Simple clic : on retire le plus petit cadre sous la souris.
      const under = plan.filter((p) => end[0] >= p.x && end[0] <= p.x + p.w && end[1] >= p.y && end[1] <= p.y + p.h);
      under.sort((a, b) => a.w * a.h - b.w * b.h);
      plan = plan.filter((p) => p !== under[0]);
    }
    storePlan();
    clearResult(); draw(plan); $("aide").textContent = help();
  };
}

$("envoyer").onclick = () => $("fichier").click();
$("fichier").onchange = async () => {
  const file = $("fichier").files[0];
  if (!file) return;
  $("fichier").value = "";
  document.querySelectorAll(".vignette").forEach((v) => v.setAttribute("aria-pressed", false));
  stopCamera(); $("bloc-courbe").hidden = $("bloc-fil").hidden = true;
  clearResult(); display(file); draw([]); await analyse();
};
$("analyser").onclick = analyse;
$("trouver").onclick = () => $("fichiers").click();
$("fichiers").onchange = async () => {
  const files = [...$("fichiers").files];
  $("fichiers").value = "";
  if (files.length) await findPlaces(files);
};
$("essayer").onclick = async () => {
  try {
    const day = parkings.find((p) => p.id === "grande-esplanade").day.filter((_, i) => i % 2 === 0);
    const files = await Promise.all(day.map(async ({ file }) =>
      new File([await (await fetch(`/demo/${file}`)).blob()], file.split("/").pop(), { type: "image/jpeg" })));
    if (current === MINE) await findPlaces(files);
  } catch { fail(OFFLINE); }
};
$("lecture").onclick = () => setPlaying(!playing);
$("heure").oninput = () => { setPlaying(false); playFrame(Number($("heure").value)); };

async function start() {
  enableDrawing();
  const [list, card] = await Promise.all(["/parkings", "/model-card"].map(async (url) => (await fetch(url)).json()));
  parkings = list;
  const names = { VJepa21Head: "V-JEPA 2.1", SmallCNN: "Réseau léger" };
  $("version").textContent = `${names[card.architecture] || card.architecture} · ${card.model_version}`;
  const rows = {
    Architecture: card.architecture, Configuration: card.config, Données: card.dataset_version,
    "Places apprises": card.training_images.toLocaleString("fr-FR"),
    "F1 (jours de test)": card.metrics.f1_macro.toLocaleString("fr-FR"),
    Commit: card.git_commit.slice(0, 7),
  };
  $("fiche").replaceChildren(...Object.entries(rows).flatMap(([key, value]) =>
    [node("dt", { textContent: key }), node("dd", { textContent: value })]));
  $("parkings").replaceChildren(...[...parkings, { id: MINE, name: "Mon parking" }].map((p) => {
    const button = node("button", { type: "button", className: "onglet", textContent: p.name });
    button.dataset.id = p.id; button.onclick = () => select(p.id);
    return button;
  }));
  select(parkings[0].id);
}
start().catch(() => fail("Le service démarre. Rechargez la page dans quelques secondes."));
