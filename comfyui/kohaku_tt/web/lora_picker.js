import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { accelerationDefaults, appendAdapter, baseStatus, loraCatalog } from "./lora_picker_logic.js";

const CATALOG_ROUTE = "/kohaku-tt/loras";
const widget = (node, name) => node.widgets?.find((item) => item.name === name);
const dirty = (node) => { node.setDirtyCanvas?.(true, true); node.graph?.setDirtyCanvas?.(true, true); };

function updateStatus(node) {
  const state = node._kohakuTTLoraPicker;
  if (!state) return;
  const currentServer = widget(node, "server")?.value;
  const catalog = currentServer === state.server ? state.catalog : null;
  state.status.name = baseStatus(catalog, widget(node, "dit_checkpoint")?.value);
  dirty(node);
}

function clearCatalog(node) {
  const state = node._kohakuTTLoraPicker;
  if (!state) return;
  state.controller?.abort();
  state.controller = null;
  state.request++;
  state.catalog = null;
  state.server = null;
  state.choice.value = "";
  state.choice.options.values = [];
  state.refresh.name = "Refresh LoRAs";
  updateStatus(node);
}

function watch(node, name) {
  const item = widget(node, name);
  if (!item || item._kohakuTTLoraWatched) return;
  const original = item.callback;
  item.callback = function (...args) {
    const result = original?.apply(this, args);
    if (name === "server") clearCatalog(node);
    else updateStatus(node);
    return result;
  };
  item._kohakuTTLoraWatched = true;
}

function install(node) {
  if (!widget(node, "lora_stack") || !widget(node, "server") || !widget(node, "dit_checkpoint")) return;
  let state = node._kohakuTTLoraPicker;
  if (!state) {
    state = { request: 0, controller: null, catalog: null, server: null };
    node._kohakuTTLoraPicker = state;
    state.refresh = node.addWidget("button", "Refresh LoRAs", null, () => void refresh(node),
      { tooltip: "Read the selected local server's ordinary LoRA catalog" });
    state.choice = node.addWidget("combo", "Available LoRA", "", () => {}, { values: [] });
    state.add = node.addWidget("button", "Add LoRA to stack", null, () => add(node),
      { tooltip: "Append the selected adapter at strength 1.0; edit the stack to change it" });
    state.status = node.addWidget("button", "LoRA base: unavailable", null, () => {},
      { tooltip: "Whether LoRA can be tried; structural preflight does not establish training compatibility" });
    for (const item of [state.refresh, state.choice, state.add, state.status]) item.serialize = false;
  }
  watch(node, "server");
  watch(node, "dit_checkpoint");
  updateStatus(node);
}

function add(node) {
  const state = node._kohakuTTLoraPicker;
  const stack = widget(node, "lora_stack");
  if (!state || !stack || state.server !== widget(node, "server")?.value ||
      !state.catalog?.adapters.includes(state.choice.value)) return;
  const result = appendAdapter(stack.value, state.choice.value);
  if (result.error) {
    state.add.name = result.error;
  } else {
    // Only an explicit add to an empty stack applies defaults. Restoration,
    // refresh, and mixed stacks must not silently overwrite saved choices.
    const defaults = !stack.value.trim() && (state.catalog.presets[state.choice.value] ??
      accelerationDefaults(state.catalog.labels[state.choice.value]));
    stack.value = result.value;
    stack.callback?.(stack.value);
    if (defaults) for (const [name, value] of Object.entries(defaults)) {
      const target = widget(node, name);
      if (target) { target.value = value; target.callback?.(value); }
    }
    state.add.name = "Add LoRA to stack";
  }
  dirty(node);
}

async function refresh(node) {
  const state = node._kohakuTTLoraPicker;
  const server = widget(node, "server")?.value;
  if (!state || typeof server !== "string" || !server.trim()) return;
  clearCatalog(node);
  const request = ++state.request;
  const controller = new AbortController();
  state.controller = controller;
  state.refresh.name = "Loading LoRAs…";
  dirty(node);
  const timer = setTimeout(() => controller.abort(), 7000);
  try {
    const query = new URLSearchParams({ server });
    const response = await api.fetchApi(`${CATALOG_ROUTE}?${query}`, {
      method: "GET", headers: { Accept: "application/json" }, redirect: "error", signal: controller.signal,
    });
    if (!response.ok) throw new Error("LoRA catalog unavailable");
    const catalog = loraCatalog(await response.json());
    if (request !== state.request) return;
    if (widget(node, "server")?.value !== server || !catalog) {
      clearCatalog(node);
      return;
    }
    state.catalog = catalog;
    state.server = server;
    state.choice.options.values = catalog.adapters;
    state.choice.options.getOptionLabel = (id) => catalog.labels[id] ?? id;
    state.choice.value = catalog.adapters[0] ?? "";
    state.refresh.name = catalog.adapters.length ? "Refresh LoRAs" : "No LoRAs available";
    updateStatus(node);
  } catch (_) {
    if (request === state.request) {
      clearCatalog(node);
      state.refresh.name = "LoRA catalog unavailable (retry)";
    }
  } finally {
    clearTimeout(timer);
    if (request === state.request) state.controller = null;
    dirty(node);
  }
}

app.registerExtension({
  name: "kohaku-tt.lora-picker",
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "KohakuTTGenerate") return;
    const created = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const result = created?.apply(this, arguments);
      install(this);
      return result;
    };
    const configured = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const result = configured?.apply(this, arguments);
      install(this);
      clearCatalog(this);
      return result;
    };
    const removed = nodeType.prototype.onRemoved;
    nodeType.prototype.onRemoved = function () {
      clearCatalog(this);
      return removed?.apply(this, arguments);
    };
  },
});
