import importlib.util
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location(
    "patch_grouped", Path(__file__).resolve().parents[1] / "image/patch_grouped.py"
)
grouped = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(grouped)

# Keep the planner arithmetic and replace the SM100 kernel lookup with sentinels.
SOURCE = b'''from typing import NamedTuple

class ExpertPlan(NamedTuple):
    tile: int
    max_ctas: int
    kernels: tuple[int, int]

    @property
    def rows(self) -> int:
        return self.tile * self.max_ctas

def expert_plan(tokens, topk, num_experts, tile):
    rows = tokens * topk
    max_ctas = min(num_experts, rows) + (rows - min(num_experts, rows)) // tile
    if not use_sm100_kernels():
        # No TRT-LLM-gen kernels (Hopper): only `route`'s layout.
        return ExpertPlan(tile, max_ctas, (0, 0))
    return ExpertPlan(tile, max_ctas, (1, 2))
'''
FIXTURE_PREIMAGE_SHA256 = "fade74eb63b0f4f332edfc447a253d0e8f8aff6012cfeedc99cd8d968823a6d3"
FIXTURE_RESULT_SHA256 = "a5e627c5c4a271bbc6e04c36f82d937fe014917b6a3df5f5da36a85ad16208af"


class GroupedPatchTests(unittest.TestCase):
    def setUp(self):
        package = Path("/installed/vllm")
        self.target = package / "models/inkling2/nvidia/ops/trtllm_bmm.py"
        spec = SimpleNamespace(
            origin=str(package / "__init__.py"), submodule_search_locations=[str(package)]
        )
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.lookup = stack.enter_context(patch.object(grouped, "find_spec", return_value=spec))
        self.read = stack.enter_context(patch.object(Path, "read_bytes", autospec=True, return_value=SOURCE))
        self.write = stack.enter_context(patch.object(Path, "write_bytes", autospec=True))
        stack.enter_context(patch.object(grouped, "PREIMAGE_SHA256", FIXTURE_PREIMAGE_SHA256))
        stack.enter_context(patch.object(grouped, "RESULT_SHA256", FIXTURE_RESULT_SHA256))

    def test_patch_and_planner_sizing(self):
        with patch("builtins.print"):
            grouped.main()
        self.lookup.assert_called_once_with("vllm")
        self.read.assert_called_once_with(self.target)
        self.write.assert_called_once()
        target, result = self.write.call_args.args
        self.assertEqual(target, self.target)

        namespace = {"use_sm100_kernels": lambda: False}
        exec(compile(result, str(target), "exec"), namespace)
        plan = namespace["expert_plan"]
        cases = (
            (3, 64, 16),
            (32, 128, 128),
            (64, 128, 192),
            (2080, 128, 192),
            (2112, 128, 256),
            (48, 64, 256),
        )
        for tokens, tile, ctas in cases:
            with self.subTest(tokens=tokens, tile=tile):
                expert_plan = plan(tokens, 4, 128, tile)
                self.assertEqual(expert_plan, (tile, ctas, (0, 0)))
                self.assertEqual(expert_plan.rows, tile * ctas)

        namespace["use_sm100_kernels"] = lambda: True
        self.assertEqual(plan(64, 4, 128, 128), (128, 129, (1, 2)))

    def test_every_default_step_has_space_for_the_original_routing_bound(self):
        sizes = ((8, 8), (128, 16), (384, 32), (768, 64), (1024, 128))
        namespace = {"use_sm100_kernels": lambda: False}
        exec(grouped.transform(SOURCE), namespace)
        plans = set()
        for tokens in range(1, 1025):
            tile = next(tile for limit, tile in sizes if tokens <= limit)
            plan = namespace["expert_plan"](tokens, 8, 128, tile)
            occupied = min(128, tokens * 8)
            self.assertGreaterEqual(plan.max_ctas, occupied + (tokens * 8 - occupied) // tile)
            plans.add((plan.tile, plan.max_ctas))
        self.assertEqual(len(plans), 9)
        self.assertEqual(max(tile * blocks for tile, blocks in plans), 24576)

    def test_preimage_drift_refuses_to_write(self):
        self.read.return_value = b"# unexpected change\n" + SOURCE
        with self.assertRaisesRegex(SystemExit, "preimage SHA256 mismatch"):
            grouped.main()
        self.write.assert_not_called()

    def test_result_drift_refuses_to_write(self):
        with patch.object(grouped, "GROUPED", b"    return None\n"):
            with self.assertRaisesRegex(SystemExit, "result SHA256 mismatch"):
                grouped.main()
        self.write.assert_not_called()
