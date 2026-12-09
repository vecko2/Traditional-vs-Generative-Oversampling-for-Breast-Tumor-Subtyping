"""Adapt the pinned NVLabs grid-sample R1 helper to PyTorch 2.5's ATen schema."""

from pathlib import Path
import sys


def patch_grid_sample(repository):
    path = repository / "torch_utils" / "ops" / "grid_sample_gradfix.py"
    source = path.read_text()
    old_guard = "['1.7.', '1.8.', '1.9']"
    old_call = (
        "op = torch._C._jit_get_operation('aten::grid_sampler_2d_backward')\n"
        "        grad_input, grad_grid = op(grad_output, input, grid, 0, 0, False)"
    )
    if source.count(old_guard) != 1 or source.count(old_call) != 1:
        raise ValueError("The NVLabs source does not match the pinned compatibility patch")
    new_call = (
        "op = torch.ops.aten.grid_sampler_2d_backward.default\n"
        "        grad_input, grad_grid = op(grad_output, input, grid, 0, 0, False, [True, True])"
    )
    path.write_text(source.replace(old_guard, "['2.5.']").replace(old_call, new_call))


if __name__ == "__main__":
    patch_grid_sample(Path(sys.argv[1]))
