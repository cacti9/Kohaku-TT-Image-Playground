const ID = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/;

// Match the server/proxy display-label policy; these are never adapter IDs.
export function safeRelativeLabel(label) {
  return typeof label === "string" && label.length > 0 && [...label].length <= 180 &&
    label === label.trim() && !/[\\:\u0000-\u001f\u007f]/.test(label) &&
    label.split("/").every((part) => part !== "" && part !== "." && part !== "..");
}

export function loraCatalog(raw) {
  if (!raw || !Array.isArray(raw.adapters) || !Array.isArray(raw.bases)) return null;
  const adapters = [...new Set(raw.adapters.filter((id) => typeof id === "string" && ID.test(id)))];
  const bases = new Set(raw.bases.filter((id) => typeof id === "string" && ID.test(id)));
  const labels = Object.create(null);
  const presets = Object.create(null);
  for (const id of adapters) labels[id] = id;
  if (Array.isArray(raw.options)) for (const option of raw.options) {
    if (!option || !Object.hasOwn(labels, option.id) || typeof option.label !== "string") continue;
    if (!safeRelativeLabel(option.label)) continue;
    labels[option.id] = option.label;
    if (Number.isInteger(option.acceleration_steps) && option.acceleration_steps >= 1 && option.acceleration_steps <= 100)
      presets[option.id] = { guidance_scale: 1, steps: option.acceleration_steps };
  }
  return { adapters, bases, labels, presets };
}

// Acceleration defaults require explicit administrator metadata, never filename guesses.
export function accelerationDefaults(label, option = {}) {
  const steps = option.acceleration_steps;
  return Number.isInteger(steps) && steps >= 1 && steps <= 100
    ? {guidance_scale: 1, steps} : null;
}

export function baseStatus(catalog, checkpoint) {
  if (!catalog) return "LoRA base: unavailable";
  return catalog.bases.has(checkpoint || "default") ? "LoRA base: can try (preflight required)" : "LoRA base: not eligible";
}

export function appendAdapter(text, id) {
  if (typeof text !== "string" || typeof id !== "string" || !ID.test(id)) return { error: "Select an adapter" };
  const lines = text.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
  const ids = [];
  for (const line of lines) {
    const parts = line.split("=");
    const strength = parts[1]?.trim();
    if (parts.length !== 2 || !ID.test(parts[0].trim()) || !strength ||
        !Number.isFinite(Number(strength)) || Math.abs(Number(strength)) > 4 ||
        ids.includes(parts[0].trim())) return { error: "Fix the existing stack first" };
    ids.push(parts[0].trim());
  }
  if (ids.includes(id)) return { error: "Adapter already in stack" };
  if (ids.length >= 4) return { error: "Stack already has four adapters" };
  return { value: `${text}${text && !text.endsWith("\n") ? "\n" : ""}${id}=1.0` };
}
