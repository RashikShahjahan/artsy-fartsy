"use strict";

const byId = (id) => document.getElementById(id);
const comparison = byId("comparison");
const previous = byId("previous");
const next = byId("next");
const nextUnreviewed = byId("unreviewed");
const errorMessage = byId("error");
const announcement = byId("announcement");
const dialog = byId("image-dialog");
const choices = ["a", "b", "tie"];
const choiceButtons = Object.fromEntries(choices.map((choice) => [choice, byId(`choose-${choice}`)]));
const frames = { a: byId("zoom-a"), b: byId("zoom-b") };

let pairs = [];
let currentIndex = -1;
let saving = false;
let loaded = new Set();

function findNextUnreviewed() {
  const after = pairs.findIndex((pair, index) => index > currentIndex && pair.decision === null);
  return after >= 0 ? after : pairs.findIndex((pair, index) => index !== currentIndex && pair.decision === null);
}

function showError(message = "") {
  errorMessage.textContent = message;
  errorMessage.hidden = !message;
}

function updateControls() {
  const reviewed = pairs.filter((pair) => pair.decision !== null).length;
  byId("progress-label").textContent = `${reviewed} of ${pairs.length} reviewed`;
  byId("progress").max = pairs.length || 1;
  byId("progress").value = reviewed;
  previous.disabled = saving || currentIndex <= 0;
  next.disabled = saving || currentIndex >= pairs.length - 1;
  nextUnreviewed.disabled = saving || findNextUnreviewed() < 0;
  const decision = pairs[currentIndex]?.decision;
  for (const choice of choices) {
    choiceButtons[choice].disabled = saving || loaded.size !== 2;
    choiceButtons[choice].setAttribute("aria-pressed", decision === choice);
  }
  for (const side of ["a", "b"]) {
    byId(`saved-${side}`).hidden = decision !== side;
  }
  choiceButtons.tie.textContent = decision === "tie" ? "Marked as a tie" : "Mark as a tie";
}

function showPair(index) {
  const pair = pairs[index];
  if (!pair) return;
  currentIndex = index;
  loaded = new Set();
  const imagesForPair = loaded;
  showError();
  byId("prompt").textContent = pair.prompt;
  byId("pair-number").textContent = `Pair ${index + 1} of ${pairs.length}`;
  comparison.hidden = false;
  for (const [side, frame] of Object.entries(frames)) {
    const message = document.createElement("span");
    message.textContent = "Loading drawing…";
    frame.replaceChildren(message);
    frame.disabled = true;
    const image = new Image();
    image.alt = `Drawing ${side.toUpperCase()}`;
    image.addEventListener("load", () => {
      if (imagesForPair !== loaded) return;
      frame.replaceChildren(image);
      frame.disabled = false;
      loaded.add(side);
      updateControls();
    }, { once: true });
    image.addEventListener("error", () => {
      if (imagesForPair !== loaded) return;
      message.textContent = `Drawing ${side.toUpperCase()} unavailable`;
      showError("This pair could not be loaded. You can move to another pair or reload the page to retry.");
    }, { once: true });
    image.src = `/api/pairs/${encodeURIComponent(pair.id)}/image/${side}`;
  }
  updateControls();
}

async function readResponse(response, fallback) {
  if (response.ok) return response.json();
  const data = await response.json().catch(() => ({}));
  throw new Error(data.error || fallback);
}

async function saveChoice(choice) {
  if (choiceButtons[choice].disabled) return;
  const pair = pairs[currentIndex];
  const previouslyFocused = document.activeElement;
  showError();
  saving = true;
  updateControls();
  try {
    const response = await fetch("/api/decision", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: pair.id, choice }),
    });
    const result = await readResponse(response, "Could not save the decision.");
    if (!choices.includes(result.decision)) throw new Error("The server did not confirm the decision.");
    pair.decision = result.decision;
    const upcomingIndex = findNextUnreviewed();
    const decisionLabel = pair.decision === "tie" ? "Tie" : `Drawing ${pair.decision.toUpperCase()}`;
    if (upcomingIndex >= 0) {
      showPair(upcomingIndex);
      announcement.textContent = `${decisionLabel} saved. Pair ${upcomingIndex + 1} of ${pairs.length}.`;
      byId("prompt").setAttribute("tabindex", "-1");
      byId("prompt").focus({ preventScroll: true });
    } else {
      announcement.textContent = `${decisionLabel} saved. All ${pairs.length} pairs reviewed.`;
    }
  } catch (error) {
    showError(error.message || "Could not save the decision.");
  } finally {
    saving = false;
    updateControls();
    if (document.activeElement === document.body && previouslyFocused === choiceButtons[choice]) {
      previouslyFocused.focus({ preventScroll: true });
    }
  }
}

previous.addEventListener("click", () => showPair(currentIndex - 1));
next.addEventListener("click", () => showPair(currentIndex + 1));
nextUnreviewed.addEventListener("click", () => showPair(findNextUnreviewed()));
for (const choice of choices) {
  choiceButtons[choice].addEventListener("click", () => saveChoice(choice));
}
for (const [side, frame] of Object.entries(frames)) {
  frame.addEventListener("click", () => {
    const image = frame.querySelector("img");
    if (!image) return;
    byId("dialog-title").textContent = `Drawing ${side.toUpperCase()}`;
    byId("dialog-image").src = image.src;
    byId("dialog-image").alt = image.alt;
    dialog.showModal();
  });
}

async function loadPairs() {
  try {
    const response = await fetch("/api/pairs");
    const data = await readResponse(response, "Could not load the review pairs.");
    if (data.title) {
      document.title = data.title;
      document.querySelector("h1").textContent = data.title;
    }
    pairs = data.pairs;
    if (pairs.length) {
      showPair(Math.max(0, findNextUnreviewed()));
    } else {
      byId("empty").hidden = false;
      updateControls();
    }
  } catch (error) {
    byId("progress-label").textContent = "Review unavailable";
    showError(error.message || "Could not load the review pairs.");
  }
}

loadPairs();
