"""Static and CPU-only regression tests for the ComfyUI DiT dropdown."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "kohaku_tt" / "web"
LOGIC = WEB / "dit_checkpoint_picker_logic.js"
EXTENSION = WEB / "dit_checkpoint_picker.js"


def test_extension_uses_same_origin_proxy_and_preserves_saved_widget_slot():
    source = EXTENSION.read_text()
    package = (ROOT / "kohaku_tt" / "__init__.py").read_text()
    assert 'const CATALOG_ROUTE = "/kohaku-tt/dit-checkpoints"' in source
    assert "api.fetchApi(`${CATALOG_ROUTE}?${query}`" in source
    assert 'redirect: "error"' in source
    assert '"KohakuTTGenerate"' in source
    assert 'widget(node, "server")' in source
    assert "button.serialize = false" in source
    assert 'WEB_DIRECTORY = "./web"' in package
    assert "register_routes(_PromptServer.instance.routes)" in package
    assert "https://" not in source and "http://" not in source
    assert "XMLHttpRequest" not in source


def test_js_helpers_preserve_legacy_serialization_and_use_ids_as_values():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is needed for the frontend helper regression test")

    script = f"""
import assert from 'node:assert/strict';
import {{ readFile }} from 'node:fs/promises';
const helperSource = await readFile({str(LOGIC)!r}, 'utf8');
const helperUrl = 'data:text/javascript;base64,' +
  Buffer.from(helperSource).toString('base64');
const {{ checkpointOptionLabels, installCheckpointCombo,
  normalizeSavedCheckpoint, updateCheckpointCombo }} = await import(helperUrl);

const before = [
  {{ type: 'text', name: 'server', value: 'http://127.0.0.1:8003' }},
  {{ type: 'text', name: 'prompt', value: 'keep this prompt' }},
  {{ type: 'text', name: 'dit_checkpoint', value: 'old-alias' }},
];
const node = {{
  widgets: [...before],
  addWidget(type, name, value, callback, options) {{
    const widget = {{ type, name, value, callback, options }};
    this.widgets.push(widget);
    return widget;
  }},
}};
const originalValues = node.widgets.map((widget) => widget.value);
const checkpoint = installCheckpointCombo(node);
assert.equal(node.widgets.length, before.length);
assert.deepEqual(node.widgets.map((widget) => widget.name),
  ['server', 'prompt', 'dit_checkpoint']);
assert.deepEqual(node.widgets.map((widget) => widget.value), originalValues);
assert.equal(checkpoint.type, 'combo');
assert.equal(checkpoint.name, 'dit_checkpoint');
assert.equal(checkpoint.value, 'old-alias');
assert.equal(checkpoint.options.getOptionLabel('old-alias'),
  'old-alias (saved; not listed by this server)');

const catalog = {{
  options: [
    {{ id: 'default', label: 'Startup default' }},
    {{ id: 'file-deadbeef', label: 'Example checkpoint V3' }},
  ],
  checkpoints: ['default', 'base'],
}};
updateCheckpointCombo(checkpoint, catalog);
assert.equal(checkpoint.value, 'old-alias');
assert.ok(checkpoint.options.values.includes('file-deadbeef'));
assert.ok(!checkpoint.options.values.includes('Example checkpoint V3'));
assert.equal(checkpoint.options.getOptionLabel('file-deadbeef'),
  'Example checkpoint V3');
assert.equal(checkpoint.options.getOptionLabel('old-alias'),
  'old-alias (saved; not listed by this server)');
assert.ok(checkpoint.options.values.includes(''));
assert.equal(checkpoint.options.getOptionLabel(''),
  'Use server startup default (blank)');
assert.equal(checkpoint.options.getOptionLabel(null),
  'Use server startup default (blank)');

const selectedId = checkpoint.options.values.find((id) =>
  checkpoint.options.getOptionLabel(id) === 'Example checkpoint V3');
assert.equal(selectedId, 'file-deadbeef');
checkpoint.value = selectedId;
updateCheckpointCombo(checkpoint, catalog);
const valuesAfterRefresh = node.widgets
  .filter((widget) => widget.serialize !== false).map((widget) => widget.value);
assert.deepEqual(valuesAfterRefresh,
  ['http://127.0.0.1:8003', 'keep this prompt', 'file-deadbeef']);
assert.equal(normalizeSavedCheckpoint('/models/example-checkpoint.safetensors'), '');
assert.equal(normalizeSavedCheckpoint(''), '');
assert.equal(checkpointOptionLabels(
  {{ checkpoints: ['default', 'legacy'] }}, 'legacy').legacy, 'legacy');
const unsafe = checkpointOptionLabels({{ options: [{{
  id: '/models/example-checkpoint.safetensors', label: 'Example checkpoint'
}}] }}, '');
assert.ok(!Object.hasOwn(unsafe, '/models/example-checkpoint.safetensors'));

node.widgets.push({{
  type: 'button', name: 'Refresh checkpoints', value: null, serialize: false }});
assert.deepEqual(node.widgets.filter((widget) => widget.serialize !== false)
  .map((widget) => widget.value), valuesAfterRefresh);
"""
    result = subprocess.run(
        [node, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    syntax = subprocess.run(
        [node, "--check", "--input-type=module"],
        input=EXTENSION.read_text(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert syntax.returncode == 0, syntax.stdout + syntax.stderr
