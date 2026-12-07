const byId = (id) => document.getElementById(id);
const pdfs = new Map();
export let selectedCitation = null;

export function openCitation(citation) {
  selectedCitation = citation;
  showPdf(citation.name, citation.page);
  const preview = byId("pdf-header").closest("section");
  const bounds = preview.getBoundingClientRect();
  if (bounds.bottom <= 0 || bounds.top >= window.innerHeight) preview.scrollIntoView({block: "start"});
}

function showPdf(filename, page) {
  const viewer = byId("pdf");
  const link = byId("open-page");
  const activePage = byId("active-page");
  activePage.textContent = `Page ${page}`;
  activePage.hidden = selectedCitation === null;
  byId("pdf-header").classList.toggle("has-citation", selectedCitation !== null);
  const source = pdfs.get(filename);
  if (!source) {
    viewer.hidden = true;
    link.hidden = true;
    byId("pdf-status").textContent = `Open a local copy of ${filename} to view page ${page}.`;
    return;
  }
  const url = `${source}#page=${page}`;
  viewer.src = url;
  viewer.hidden = false;
  link.href = url;
  link.hidden = false;
  byId("pdf-status").textContent = `${filename} · page ${page}`;
}

export function rememberPdfs(files) {
  for (const file of files) {
    if (pdfs.has(file.name)) URL.revokeObjectURL(pdfs.get(file.name));
    pdfs.set(file.name, URL.createObjectURL(file));
  }
  if (selectedCitation && pdfs.has(selectedCitation.name)) {
    showPdf(selectedCitation.name, selectedCitation.page);
  } else if (files.length) {
    selectedCitation = null;
    showPdf(files[0].name, 1);
  }
}
