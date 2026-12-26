from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path

PREIMAGE_SHA256 = "637b119dae0872cbc8c2c2abc6272765ee229efedb00a44695b342c0ed9c53ec"
RESULT_SHA256 = "6abd1175bd1c0ccb3b235b1e111d39cc1b5ac596316c97822ced9868a3470758"
TARGET = Path("models/inkling2/nvidia/ops/trtllm_bmm.py")

ORIGINAL = b"""    if not use_sm100_kernels():
        # No TRT-LLM-gen kernels (Hopper): only `route`'s layout.
        return ExpertPlan(tile, max_ctas, (0, 0))
"""

# vllm-project/vllm PR 69288 groups Triton launches. Our 192 cap limits padding for tile 128.
GROUPED = b"""    if not use_sm100_kernels():
        # No TRT-LLM-gen kernels (Hopper, SM12x): only `route`'s layout. The
        # Triton kernels take MAX_CTAS as a constexpr, so round this upper
        # bound up to a power of two to share compiled kernels across sizes.
        if tile == 128 and 128 < max_ctas <= 192:
            return ExpertPlan(tile, 192, (0, 0))
        return ExpertPlan(tile, 1 << (max_ctas - 1).bit_length(), (0, 0))
"""


def transform(source: bytes) -> bytes:
    actual = sha256(source).hexdigest()
    if actual != PREIMAGE_SHA256:
        raise ValueError(f"preimage SHA256 mismatch: expected {PREIMAGE_SHA256}, got {actual}")
    if source.count(ORIGINAL) != 1:
        raise ValueError("patch anchor must occur exactly once")
    result = source.replace(ORIGINAL, GROUPED, 1)
    actual = sha256(result).hexdigest()
    if actual != RESULT_SHA256:
        raise ValueError(f"result SHA256 mismatch: expected {RESULT_SHA256}, got {actual}")
    return result


def main() -> None:
    spec = find_spec("vllm")
    if spec is None or spec.origin is None or spec.submodule_search_locations is None:
        raise SystemExit("Cannot locate the installed vllm package")
    target = Path(spec.origin).parent / TARGET
    try:
        result = transform(target.read_bytes())
        target.write_bytes(result)
    except (OSError, ValueError) as error:
        raise SystemExit(f"{target}: {error}") from None
    print(f"patched {target} (SHA256 {RESULT_SHA256})")


if __name__ == "__main__":
    main()
