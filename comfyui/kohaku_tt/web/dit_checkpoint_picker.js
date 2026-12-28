import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import {
  installCheckpointCombo,
  updateCheckpointCombo,
} from "./dit_checkpoint_picker_logic.js";

const NODE_CHECKPOINTS = {
  "KohakuTTGenerate": ["dit_checkpoint"],
};
const CATALOG_ROUTE = "/kohaku-tt/dit-checkpoints";

function widget(node, name) {
  return node.widgets?.find((item) => item.name === name);
}

function markDirty(node) {
  node.setDirtyCanvas?.(true, true);
  node.graph?.setDirtyCanvas?.(true, true);
}

function installPicker(node, checkpointNames) {
  const checkpoints = checkpointNames
    .map((name) => installCheckpointCombo(node, name))
    .filter(Boolean);
  if (!checkpoints.length) return;

  if (node._kohakuTTCheckpointPicker) return;
  const state = { request: 0, controller: null, button: null, checkpointNames };
  node._kohakuTTCheckpointPicker = state;

  const button = node.addWidget(
    "button",
    "Refresh checkpoints",
    null,
    () => void refreshCheckpoints(node),
    { tooltip: "Read the selected local playground server's DiT checkpoint catalog" },
  );
  button.serialize = false;
  state.button = button;
}

async function refreshCheckpoints(node) {
  const state = node._kohakuTTCheckpointPicker;
  const checkpoints = state?.checkpointNames
    .map((name) => widget(node, name))
    .filter(Boolean);
  const server = widget(node, "server")?.value;
  if (!state || !checkpoints.length || typeof server !== "string" || !server.trim()) return;

  state.controller?.abort();
  const controller = new AbortController();
  state.controller = controller;
  const request = ++state.request;
  const button = state.button;
  if (button) button.name = "Loading checkpoints…";
  markDirty(node);
  const timer = setTimeout(() => controller.abort(), 7000);

  try {
    const query = new URLSearchParams({ server });
    const response = await api.fetchApi(`${CATALOG_ROUTE}?${query}`, {
      method: "GET",
      headers: { Accept: "application/json" },
      redirect: "error",
      signal: controller.signal,
    });
    if (!response.ok) throw new Error(`Catalog request failed (${response.status})`);
    const catalog = await response.json();
    if (request !== state.request) return;
    if (widget(node, "server")?.value !== server) {
      if (button) button.name = "Refresh checkpoints";
      return;
    }
    for (const checkpoint of checkpoints) updateCheckpointCombo(checkpoint, catalog);
    if (button) {
      button.name = "Refresh checkpoints";
      button.options.tooltip = `Loaded checkpoints from ${server}`;
    }
  } catch (error) {
    if (request === state.request) {
      if (button) {
        button.name = "Retry checkpoint refresh";
        button.options.tooltip = controller.signal.aborted
          ? "Catalog refresh timed out"
          : String(error?.message ?? error);
      }
      console.warn("Kohaku-TT: checkpoint catalog refresh failed", error);
    }
  } finally {
    clearTimeout(timer);
    if (request === state.request) {
      state.controller = null;
      markDirty(node);
    }
  }
}

app.registerExtension({
  name: "kohaku-tt.dit-checkpoint-picker",
  beforeRegisterNodeDef(nodeType, nodeData) {
    const checkpointNames = NODE_CHECKPOINTS[nodeData.name];
    if (!checkpointNames) return;

    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const result = onNodeCreated?.apply(this, arguments);
      installPicker(this, checkpointNames);
      return result;
    };

    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const result = onConfigure?.apply(this, arguments);
      installPicker(this, checkpointNames);
      for (const name of checkpointNames) updateCheckpointCombo(widget(this, name), null);
      return result;
    };
  },
});
