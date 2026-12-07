const byId = (id) => document.getElementById(id);
let polling;

export async function request(endpoint, options) {
  const response = await fetch(`/api/${endpoint}`, options);
  const payload = await response.json();
  if (!response.ok) {
    const detail = typeof payload.detail === "string" ? payload.detail : JSON.stringify(payload.detail);
    throw new Error(detail || `HTTP ${response.status}`);
  }
  return payload;
}

async function refreshStatus() {
  try {
    await request("health", {signal: AbortSignal.timeout(12000)});
    byId("health").textContent = "API ready";
    byId("health").dataset.state = "ready";
  } catch (error) {
    byId("health").textContent = "API unavailable";
    byId("health").dataset.state = "unavailable";
  }
  try {
    const {searchable, ingesting, failed} = await request("metrics", {signal: AbortSignal.timeout(12000)});
    byId("index-status").textContent = `Server index: ${searchable} searchable · ${ingesting} indexing · ${failed} failed`;
    return ingesting;
  } catch (error) {
    byId("index-status").textContent = `Could not read index status: ${error.message}`;
    return null;
  }
}

export async function watchIndex() {
  clearTimeout(polling);
  if (await refreshStatus()) polling = setTimeout(watchIndex, 2500);
}
