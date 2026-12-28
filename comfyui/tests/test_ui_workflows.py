"""Offline UI-format examples: stdlib only; no node imports, server, images or devices.

Extract INPUT_TYPES from the actual source without importing torch/PIL/ComfyUI.
A tiny widget host checks our real JS extensions, not a browser/LiteGraph runtime.
Run: python -m unittest discover -s comfyui/tests -p test_ui_workflows.py -v
"""

import ast
import json
import shutil
import subprocess
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NODES = ROOT / "kohaku_tt/kohaku_tt_nodes.py"
WEB = ROOT / "kohaku_tt/web"
WORKFLOWS = ROOT / "workflows"
FILES = ("basic_generation.json", "turbo_lora.json", "snapref_filenames.json")


def literal_constants(path):
    """Only literal assignments; never execute a module or its imports."""
    values = {}
    for statement in ast.parse(path.read_text()).body:
        if not isinstance(statement, ast.Assign):
            continue
        try:
            value = ast.literal_eval(statement.value)
        except (ValueError, TypeError):
            continue
        for target in statement.targets:
            if isinstance(target, ast.Name):
                values[target.id] = value
            elif isinstance(target, ast.Tuple):
                values.update((item.id, part) for item, part in zip(target.elts, value))
    return values


def schemas():
    scope = literal_constants(NODES)
    scope["client"] = types.SimpleNamespace(
        **literal_constants(ROOT / "kohaku_tt/kohaku_tt_client.py")
    )
    scope["_input_image_names"] = lambda: ["none"]  # Do not enumerate local inputs.
    result = {}
    for cls in ast.parse(NODES.read_text()).body:
        if not isinstance(cls, ast.ClassDef):
            continue
        method = next(
            item
            for item in cls.body
            if isinstance(item, ast.FunctionDef) and item.name == "INPUT_TYPES"
        )
        method.decorator_list = []
        module = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
        exec(compile(module, str(NODES), "exec"), scope)
        result[cls.name] = scope["INPUT_TYPES"](None)
    return result


def widget_spec(schema):
    """INT seed control follows seed; sockets are not widgets."""
    result = []
    for section in ("required", "optional"):
        for name, spec in schema.get(section, {}).items():
            kind = spec[0]
            if not isinstance(kind, list) and kind not in (
                "STRING",
                "INT",
                "FLOAT",
                "BOOLEAN",
            ):
                continue
            result.append((name, spec))
            if kind == "INT" and name in ("seed", "noise_seed"):
                result.append(
                    (
                        "control_after_generate",
                        (["fixed", "increment", "decrement", "randomize"], {}),
                    )
                )
    return result


class UIWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schemas = schemas()
        cls.graphs = {
            name: json.loads((WORKFLOWS / name).read_text()) for name in FILES
        }

    def test_ui_format_and_bidirectional_links(self):
        for filename, graph in self.graphs.items():
            with self.subTest(filename=filename):
                self.assertEqual(graph["version"], 0.4)
                self.assertEqual(
                    graph["extra"], {}
                )  # No saved images, catalogs or machine metadata.
                nodes = {node["id"]: node for node in graph["nodes"]}
                self.assertEqual(len(nodes), len(graph["nodes"]))
                self.assertEqual(graph["last_node_id"], max(nodes))
                links = {link[0]: link for link in graph["links"]}
                self.assertEqual(len(links), len(graph["links"]))
                self.assertEqual(graph["last_link_id"], max(links))
                self.assertTrue(
                    {n["type"] for n in nodes.values()}
                    <= {"KohakuTTGenerate", "KohakuTTSnapRef", "PreviewImage", "Note"}
                )
                for link_id, source, output, target, input_, kind in links.values():
                    src = nodes[source]["outputs"][output]
                    dst = nodes[target]["inputs"][input_]
                    self.assertIn(link_id, src["links"])
                    self.assertEqual(dst["link"], link_id)
                    self.assertEqual(src["type"], kind)
                    self.assertEqual(dst["type"], kind)
                    self.assertLess(nodes[source]["order"], nodes[target]["order"])
                for node in nodes.values():
                    self.assertNotIn("class_type", node)  # UI, not API prompt format.
                    for slot, input_ in enumerate(node["inputs"]):
                        if input_["link"] is not None:
                            self.assertEqual(
                                links[input_["link"]][3:5], [node["id"], slot]
                            )
                    for slot, output in enumerate(node["outputs"]):
                        for link_id in output["links"] or []:
                            self.assertEqual(links[link_id][1:3], [node["id"], slot])

    def test_custom_socket_contract_matches_actual_node_source(self):
        scope = literal_constants(NODES)
        contracts = {}
        for cls in ast.parse(NODES.read_text()).body:
            if isinstance(cls, ast.ClassDef):
                contracts[cls.name] = {}
                for item in cls.body:
                    if isinstance(item, ast.Assign):
                        for target in item.targets:
                            if isinstance(target, ast.Name) and target.id in (
                                "RETURN_NAMES",
                                "RETURN_TYPES",
                            ):
                                contracts[cls.name][target.id] = eval(
                                    compile(
                                        ast.Expression(item.value), str(NODES), "eval"
                                    ),
                                    scope,
                                )
        for graph in self.graphs.values():
            for node in graph["nodes"]:
                if node["type"] not in self.schemas:
                    continue
                contract = contracts[node["type"]]
                self.assertEqual(
                    [o["name"] for o in node["outputs"]], list(contract["RETURN_NAMES"])
                )
                self.assertEqual(
                    [o["type"] for o in node["outputs"]], list(contract["RETURN_TYPES"])
                )
                sockets = []
                for section in ("required", "optional"):
                    for name, spec in (
                        self.schemas[node["type"]].get(section, {}).items()
                    ):
                        if isinstance(spec[0], str) and spec[0] not in (
                            "STRING",
                            "INT",
                            "FLOAT",
                            "BOOLEAN",
                        ):
                            sockets.append((name, spec[0]))
                self.assertEqual(
                    [(i["name"], i["type"]) for i in node["inputs"]], sockets
                )

    def test_widget_order_values_and_portable_empty_selections(self):
        expected = {
            "KohakuTTGenerate": [
                "server",
                "prompt",
                "width",
                "height",
                "steps",
                "guidance_scale",
                "seed",
                "control_after_generate",
                "batch",
                "negative_prompt",
                "timeout_s",
                "dit_checkpoint",
                "device",
                "lora_stack",
            ],
            "KohakuTTSnapRef": [
                "adapter",
                "reference_1",
                "strength",
                "fidelity",
                "weight_1",
                "reference_2",
                "weight_2",
                "reference_3",
                "weight_3",
                "reference_4",
                "weight_4",
            ],
        }
        for graph in self.graphs.values():
            for node in graph["nodes"]:
                if node["type"] not in self.schemas:
                    continue
                spec = widget_spec(self.schemas[node["type"]])
                self.assertEqual([name for name, _ in spec], expected[node["type"]])
                self.assertEqual(len(node["widgets_values"]), len(spec))
                values = dict(zip(expected[node["type"]], node["widgets_values"]))
                for (_name, (kind, options)), value in zip(
                    spec, node["widgets_values"]
                ):
                    if isinstance(kind, list):
                        self.assertIn(value, kind)
                    elif kind == "STRING":
                        self.assertIsInstance(value, str)
                    else:
                        self.assertIsInstance(
                            value, int if kind == "INT" else (float, int)
                        )
                        self.assertGreaterEqual(
                            value, options.get("min", float("-inf"))
                        )
                        self.assertLessEqual(value, options.get("max", float("inf")))
                for name in ("dit_checkpoint", "lora_stack", "adapter"):
                    if name in values:
                        self.assertEqual(values[name], "")
                for name in (
                    "reference_1",
                    "reference_2",
                    "reference_3",
                    "reference_4",
                ):
                    if name in values:
                        self.assertEqual(values[name], "none")
                if node["type"] == "KohakuTTGenerate":
                    self.assertEqual(
                        values["server"],
                        self.schemas[node["type"]]["required"]["server"][1]["default"],
                    )
                    self.assertEqual(values["device"], "auto")
                    self.assertEqual(values["control_after_generate"], "fixed")
                    for name, (_, options) in spec:
                        if name not in ("prompt", "control_after_generate"):
                            self.assertEqual(values[name], options["default"])

    def test_incomplete_adapter_templates_are_explicitly_muted(self):
        for filename, graph in self.graphs.items():
            render = next(n for n in graph["nodes"] if n["type"] == "KohakuTTGenerate")
            preview = next(n for n in graph["nodes"] if n["type"] == "PreviewImage")
            note = next(n for n in graph["nodes"] if n["type"] == "Note")[
                "widgets_values"
            ][0]
            mode = 0 if filename == "basic_generation.json" else 2
            self.assertEqual(render["mode"], mode)
            self.assertEqual(preview["mode"], mode)
            if mode == 2:
                self.assertIn("MUTED", note)
                self.assertIn("baseline", note)
            connected = render["inputs"][0]["link"] is not None
            self.assertEqual(connected, filename == "snapref_filenames.json")

    @unittest.skipUnless(
        shutil.which("node"), "Node.js unavailable; JS host check skipped"
    )
    def test_actual_picker_extensions_keep_serialized_widget_slots(self):
        # Run real onNodeCreated/onConfigure hooks with all workflow widget values.
        # Any catalog HTTP attempt is a failure. This is NOT a browser/import test.
        script = r"""
import assert from 'node:assert/strict';
import fs from 'node:fs';
const {web, specs, graphs} = JSON.parse(fs.readFileSync(0, 'utf8'));
const extensions = [];
globalThis.__workflowApp = {registerExtension: e => extensions.push(e)};
globalThis.__workflowApi = {fetchApi: () => {throw Error('Network forbidden')}};
const url = text => 'data:text/javascript;base64,' +
  Buffer.from(text).toString('base64');
for (const file of ['dit_checkpoint_picker.js', 'lora_picker.js']) {
  let source = fs.readFileSync(web + '/' + file, 'utf8')
    .replace('import { app } from "../../scripts/app.js";',
      'const app = globalThis.__workflowApp;')
    .replace('import { api } from "../../scripts/api.js";',
      'const api = globalThis.__workflowApi;');
  for (const logic of ['dit_checkpoint_picker_logic.js', 'lora_picker_logic.js']) {
    source = source.replace('"./' + logic + '"',
      JSON.stringify(url(fs.readFileSync(web + '/' + logic, 'utf8'))));
  }
  await import(url(source));
}
for (const graph of Object.values(graphs)) {
  const saved = graph.nodes.find(n => n.type === 'KohakuTTGenerate');
  function Host() {
    this.widgets = specs.map((name, index) =>
      ({name, value: saved.widgets_values[index]}));
  }
  Host.prototype.addWidget = function(type, name, value, callback, options) {
    const widget = {type, name, value, callback, options};
    this.widgets.push(widget);
    return widget;
  };
  for (const extension of extensions)
    extension.beforeRegisterNodeDef(Host, {name:'KohakuTTGenerate'});
  const host = new Host();
  host.onNodeCreated();
  host.onConfigure();
  const serializable = host.widgets.filter(w => w.serialize !== false);
  assert.deepEqual(serializable.map(w => w.name), specs);
  assert.deepEqual(serializable.map(w => w.value), saved.widgets_values);
  assert.equal(host.widgets.length, specs.length + 5);
  assert.equal(host.widgets.find(w => w.name === 'dit_checkpoint').type, 'combo');
}
"""
        result = subprocess.run(
            [shutil.which("node"), "--input-type=module", "-e", script],
            input=json.dumps(
                {
                    "web": str(WEB),
                    "graphs": self.graphs,
                    "specs": [
                        n for n, _ in widget_spec(self.schemas["KohakuTTGenerate"])
                    ],
                }
            ),
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
