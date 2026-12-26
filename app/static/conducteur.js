"use strict";
const $ = (id) => document.getElementById(id);
const wanted = new URLSearchParams(location.search).get("parking") || "allee-centrale";

async function refresh() {
  try {
    const answer = await fetch(`/parkings/${encodeURIComponent(wanted)}/status`);
    if (!answer.ok) { $("message").textContent = "Aucune photo reçue pour ce parking pour le moment."; return; }
    const status = await answer.json();
    $("nom").textContent = status.name;
    $("nombre").textContent = status.free;
    $("nombre").classList.toggle("plein", status.free === 0);
    $("phrase").textContent = `${status.free > 1 ? "places libres" : "place libre"} sur ${status.total}`;
    $("grille").replaceChildren(...status.places.map((place) =>
      Object.assign(document.createElement("span"), { className: place.state, textContent: place.id })));
    $("heure").textContent = `Dernière photo analysée à ${new Date(status.analysed_at).toLocaleTimeString("fr-FR")}`;
    $("contenu").hidden = false; $("message").hidden = true;
  } catch { /* on garde le dernier etat affiche */ }
}
refresh();
setInterval(refresh, 10000);
