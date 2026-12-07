import {openCitation, selectedCitation} from "./pdf-preview.js";

const results = document.getElementById("results");

function addText(parent, tag, text, className) {
  const element = document.createElement(tag);
  element.textContent = text;
  if (className) element.className = className;
  parent.append(element);
  return element;
}

function addSource({name, chunkId, text, pages, type, position}) {
  const article = document.createElement("article");
  article.className = "source";
  const header = document.createElement("div");
  header.className = "source-header";
  const identity = document.createElement("div");
  addText(identity, "p", [`Evidence ${position}`, type].filter(Boolean).join(" · "), "metadata");
  addText(identity, "h3", name);
  header.append(identity);
  const links = document.createElement("div");
  links.className = "row citation-links";
  for (const page of [...new Set(pages)]) {
    const button = addText(links, "button", `Page ${page}`);
    button.type = "button";
    const selected = selectedCitation !== null && selectedCitation.chunkId === chunkId &&
      selectedCitation.name === name && selectedCitation.page === page;
    button.setAttribute("aria-pressed", String(selected));
    if (selected) article.classList.add("is-selected");
    button.addEventListener("click", () => {
      results.querySelector(".source.is-selected")?.classList.remove("is-selected");
      results.querySelector('.citation-links button[aria-pressed="true"]')?.setAttribute("aria-pressed", "false");
      article.classList.add("is-selected");
      button.setAttribute("aria-pressed", "true");
      openCitation({chunkId, name, page});
    });
  }
  header.append(links);
  article.append(header);
  if (text) {
    const excerpt = text.replace(/\s+/g, " ").trim();
    if (excerpt.length <= 280) {
      addText(article, "p", excerpt, "source-excerpt");
    } else {
      addText(article, "p", `${excerpt.slice(0, 277).trimEnd()}…`, "source-excerpt");
      const fullText = document.createElement("details");
      addText(fullText, "summary", "Read full excerpt");
      addText(fullText, "p", text, "source-full");
      article.append(fullText);
    }
  }
  results.append(article);
}

export function renderResults({payload, endpoint}) {
  if (endpoint === "chat") {
    addText(results, "p", typeof payload.answer === "string" ? payload.answer : JSON.stringify(payload.answer), "answer");
    (payload.sources || []).forEach((source, index) => addSource({
      name: source.name, chunkId: source.chunk_id, text: source.text, pages: source.pages || [], position: index + 1,
    }));
    return;
  }
  const documents = payload.documents || [];
  let position = 0;
  const labels = {block: "Passage", table: "Table", drawing: "Figure", equation: "Equation"};
  if (!documents.some(({chunks}) => chunks.length)) addText(results, "p", "No matching evidence returned.");
  for (const {name, chunks} of documents) {
    for (const chunk of chunks) {
      const coordinates = chunk.coordinates || [];
      const types = [...new Set(coordinates.map(({type}) => labels[type] || type))];
      addSource({
        name, chunkId: chunk.chunk_id, text: chunk.text, pages: coordinates.map(({page}) => page),
        type: types.join(" · "), position: ++position,
      });
    }
  }
  if (payload.walk) {
    const trace = document.createElement("details");
    addText(trace, "summary", "Walk trace");
    addText(trace, "p", `Seeds: ${(payload.walk.seeds || []).join(", ") || "None"}`);
    const steps = document.createElement("ol");
    for (const step of payload.walk.items || []) {
      addText(steps, "li", `${step.item} (${Number(step.p).toFixed(3)})`);
    }
    trace.append(steps);
    results.append(trace);
  }
}
