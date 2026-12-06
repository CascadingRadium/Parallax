import {request, watchIndex} from "./api.js";
import {renderResults} from "./evidence-results.js";
import {rememberPdfs} from "./pdf-preview.js";
import "./welcome-scroll.js";

const byId = (id) => document.getElementById(id);
const queryForm = byId("query");
const uploadForm = byId("upload");
const status = byId("query-status");
const results = byId("results");
const modes = {walk: "Parallax Walker", mix: "LightRAG Mix", naive: "Dense"};
const runs = new Map();
let activeEndpoint = "retrieve";

byId("local-pdfs").addEventListener("change", (event) => rememberPdfs([...event.target.files]));
byId("refresh").addEventListener("click", watchIndex);

byId("files").addEventListener("change", async () => {
  const files = [...byId("files").files];
  const input = byId("files");
  const report = byId("upload-results");
  input.disabled = true;
  report.textContent = "";
  rememberPdfs(files);
  for (const file of files) {
    const entry = document.createElement("p");
    entry.textContent = `Uploading ${file.name}…`;
    report.append(entry);
    const body = new FormData();
    body.append("file", file);
    try {
      await request("ingest", {method: "POST", body});
      entry.textContent = `${file.name}: accepted for indexing`;
      runs.clear();
    } catch (error) {
      entry.textContent = `${file.name}: ${error.message}`;
    }
  }
  input.disabled = false;
  uploadForm.reset();
  showRun();
  watchIndex();
});

function queryValues() {
  return {
    question: byId("question").value.trim(),
    mode: new FormData(queryForm).get("mode"),
    top_k: byId("top-k").valueAsNumber,
  };
}

function showRun() {
  const input = queryValues();
  const run = runs.get(JSON.stringify([activeEndpoint, input]));
  results.replaceChildren();
  if (!run) {
    status.textContent = "";
    return;
  }
  status.textContent = `${modes[input.mode]} · ${(run.elapsed / 1000).toFixed(2)} s`;
  renderResults(run);
}

queryForm.addEventListener("input", showRun);
queryForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const input = queryValues();
  if (!input.question) {
    status.textContent = "Enter a question.";
    return;
  }
  const endpoint = event.submitter?.value || "retrieve";
  activeEndpoint = endpoint;
  const buttons = [...queryForm.querySelectorAll("button[type=submit]")];
  buttons.forEach((button) => { button.disabled = true; });
  results.replaceChildren();
  results.setAttribute("aria-busy", "true");
  status.textContent = `Running ${modes[input.mode]}…`;
  const started = performance.now();
  try {
    const payload = await request(endpoint, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(input),
    });
    runs.set(JSON.stringify([endpoint, input]), {payload, endpoint, elapsed: performance.now() - started});
    showRun();
    if (results.childElementCount) results.scrollIntoView({block: "nearest"});
  } catch (error) {
    status.textContent = `${modes[input.mode]}: ${error.message}`;
  } finally {
    results.setAttribute("aria-busy", "false");
    buttons.forEach((button) => { button.disabled = false; });
  }
});

watchIndex();
