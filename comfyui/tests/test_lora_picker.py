"""JS picker contract: opaque IDs, bounded stacks, server-declared hints only."""

import shutil
import subprocess
from pathlib import Path

import pytest


def test_portable_lora_picker_contract():
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    logic = Path(__file__).parents[1] / "kohaku_tt/web/lora_picker_logic.js"
    script = """
import assert from 'node:assert/strict';
const {loraCatalog, accelerationDefaults, appendAdapter, baseStatus} =
  await import(process.argv[1]);
const catalog = loraCatalog({adapters:['one','two','../bad'], bases:['base'], options:[
  {id:'one',label:'adapter.safetensors',acceleration_steps:4},
  {id:'two',label:'/private/path',acceleration_steps:8}]});
assert.deepEqual(catalog.adapters,['one','two']);
assert.deepEqual(catalog.presets.one,{guidance_scale:1,steps:4});
assert.equal(catalog.labels.two,'two');
assert.equal(catalog.presets.two,undefined);
assert.equal(accelerationDefaults('arbitrary-4step.safetensors'),null);
// Even acceleration-like filenames are never interpreted by the client.
assert.equal(accelerationDefaults('turbo-8steps.safetensors'),null);
const generic = loraCatalog({
  adapters:['file-a','file-b','file-c'], bases:['base','alternate'], options:[
  {id:'file-a',label:'turbo-8steps.safetensors',acceleration_steps:8},
  {id:'file-b',label:'ordinary-4steps.safetensors'},
  {id:'file-c',label:'turbo-4steps-8steps.safetensors'}]});
assert.deepEqual(generic.presets['file-a'],{guidance_scale:1,steps:8});
assert.equal(generic.presets['file-b'],undefined);
assert.equal(generic.presets['file-c'],undefined);
assert.equal(appendAdapter('file-a=0.5','file-b').value,'file-a=0.5\\nfile-b=1.0');
assert.match(baseStatus(generic,'alternate'),/preflight required/);
assert.deepEqual(accelerationDefaults('',{acceleration_steps:8}),
  {guidance_scale:1,steps:8});
assert.equal(accelerationDefaults('',{acceleration_steps:101}),null);
assert.equal(appendAdapter('', 'one').value,'one=1.0');
assert.ok(appendAdapter('one=1','one').error);
assert.ok(appendAdapter('one=NaN','two').error);
assert.ok(appendAdapter('a=1\nb=1\nc=1\nd=1','two').error);
assert.match(baseStatus(catalog,'base'),/preflight required/);
assert.match(baseStatus(catalog,'missing'),/not eligible/);
"""
    # Data URLs work without changing the extension's browser-module packaging.
    import base64

    url = "data:text/javascript;base64," + base64.b64encode(logic.read_bytes()).decode()
    result = subprocess.run(
        [
            node,
            "--input-type=module",
            "-e",
            script.replace("'a=1\nb=1\nc=1\nd=1'", "'a=1\\nb=1\\nc=1\\nd=1'"),
            url,
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
