"""Parse the example without installing or starting llama-swap."""
from pathlib import Path
import shlex
import unittest

try:
    import yaml
except ImportError:
    yaml = None


@unittest.skipIf(yaml is None, "Install PyYAML for the gateway example check")
class GatewayTests(unittest.TestCase):
    def test_example_keeps_one_exclusive_foreground_recipe(self):
        path = Path(__file__).resolve().parents[1] / "examples/llama-swap.yaml"
        example = yaml.safe_load(path.read_text())
        model_id, = example["models"]
        entry = example["models"][model_id]
        self.assertEqual(model_id, "inkling-2-mini")
        self.assertEqual(entry["useModelName"], model_id)
        self.assertEqual(entry["proxy"], "http://127.0.0.1:${PORT}")
        self.assertEqual(entry["capabilities"], {"in": ["text", "image"], "out": ["text"],
                                                 "tools": True, "context": 262144})
        command = shlex.split(entry["cmd"])
        self.assertIn("PORT=${PORT}", command)
        self.assertIn("INKLING_RUNTIME=v3", command)
        self.assertEqual(Path(command[-1]).name, "serve.sh")
        stop = shlex.split(entry["cmdStop"])
        self.assertEqual(stop, ["python3", str(Path(command[-1]).with_name("lifecycle.py")),
                                "stop-foreground", "${PORT}", "${PID}"])
        router = example["routing"]["router"]
        self.assertEqual(router["use"], "group")
        group, = router["settings"]["groups"].values()
        self.assertEqual(group, {"swap": True, "exclusive": True, "members": [model_id]})
