const CHECKPOINT_ID = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/;

export function normalizeSavedCheckpoint(value) {
  if (typeof value !== "string" || !value.trim()) return "";
  return CHECKPOINT_ID.test(value) ? value : "";
}

function cleanLabel(label, fallback) {
  if (typeof label !== "string") return fallback;
  return label.replace(/[\u0000-\u001f\u007f]/g, " ").trim().slice(0, 180) || fallback;
}

export function checkpointOptionLabels(catalog, currentValue) {
  const values = Object.create(null);
  values[""] = "Use server startup default (blank)";

  const entries = Array.isArray(catalog?.options)
    ? catalog.options
    : Array.isArray(catalog?.checkpoints)
      ? catalog.checkpoints.map((id) => ({ id, label: id }))
      : [];

  for (const option of entries) {
    if (!option || typeof option.id !== "string" || !CHECKPOINT_ID.test(option.id)) continue;
    if (Object.hasOwn(values, option.id)) continue;
    const label = cleanLabel(option.label, option.id);
    values[option.id] = label;
  }

  const selected = normalizeSavedCheckpoint(currentValue);
  if (selected && !Object.hasOwn(values, selected)) {
    values[selected] = `${selected} (saved; not listed by this server)`;
  }
  return values;
}

export function installCheckpointCombo(node, name = "dit_checkpoint") {
  const widgets = node?.widgets;
  const original = widgets?.find((widget) => widget.name === name);
  if (!original) return null;
  if (original._kohakuTTCheckpointCombo) return original;

  const index = widgets.indexOf(original);
  const selected = normalizeSavedCheckpoint(original.value);
  const labels = checkpointOptionLabels(null, selected);
  const options = {
    values: Object.keys(labels),
    getOptionLabel: (id) => {
      const key = id == null ? "" : String(id);
      return labels[key] ?? key;
    },
  };
  const combo = node.addWidget("combo", original.name, selected, original.callback, options);
  combo.name = original.name;
  combo.value = selected;
  combo.options.values = options.values;
  combo.options.getOptionLabel = options.getOptionLabel;
  if (original.serialize === false) combo.serialize = false;
  combo._kohakuTTCheckpointCombo = true;

  const appendedIndex = widgets.indexOf(combo);
  widgets.splice(appendedIndex, 1);
  widgets.splice(index, 1, combo);
  return combo;
}

export function updateCheckpointCombo(widget, catalog) {
  if (!widget) return "";
  const selected = normalizeSavedCheckpoint(widget.value);
  widget.value = selected;
  const labels = checkpointOptionLabels(catalog, selected);
  widget.options.values = Object.keys(labels);
  widget.options.getOptionLabel = (id) => {
    const key = id == null ? "" : String(id);
    return labels[key] ?? key;
  };
  return selected;
}
