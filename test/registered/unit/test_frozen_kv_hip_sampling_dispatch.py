"""Exercise the real Frozen-KV verification decision without a model or GPU."""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

SOURCE = (
    Path(__file__).resolve().parents[3] / "python/sglang/srt/speculative/eagle_utils.py"
)


def load_verify_decision():
    tree = ast.parse(SOURCE.read_text())
    policy = next(
        node
        for node in tree.body
        if getattr(node, "name", None) == "_verify_uses_greedy"
    )
    caller = next(
        node for node in tree.body if getattr(node, "name", None) == "_tree_accept"
    )
    assigned = next(
        node
        for node in caller.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "greedy" for t in node.targets)
    )
    scope = {}
    exec(
        compile(ast.Module(body=[policy], type_ignores=[]), str(SOURCE), "exec"), scope
    )
    return scope["_verify_uses_greedy"], compile(
        ast.Expression(assigned.value), str(SOURCE), "eval"
    )


class TestFrozenKvHipSamplingDispatch(unittest.TestCase):
    def test_verification_route(self):
        policy, decision = load_verify_decision()
        # platform, algorithm, all-greedy, kernel present, rejection sampling, expected greedy
        cases = [
            ("hip", "FROZEN_KV_MTP", False, True, False, False),
            ("hip", "FROZEN_KV_MTP", False, False, False, True),
            ("hip", "FROZEN_KV_MTP", True, True, False, True),
            ("hip", "FROZEN_KV_MTP", False, True, True, False),
            ("hip", "EAGLE", False, True, False, True),
            ("hip", "EAGLE", False, True, True, False),
            ("hip", "DFLASH", False, True, False, True),
            ("cpu", "FROZEN_KV_MTP", False, True, False, True),
            ("xpu", "FROZEN_KV_MTP", False, True, False, True),
            ("cuda", "FROZEN_KV_MTP", False, True, False, False),
        ]
        for platform, algorithm, greedy, has_kernel, reject, expected in cases:
            with self.subTest(
                platform=platform,
                algorithm=algorithm,
                greedy=greedy,
                has_kernel=has_kernel,
                reject=reject,
            ):
                namespace = {
                    "_verify_uses_greedy": policy,
                    "_is_hip": platform == "hip",
                    "_is_cpu": platform == "cpu",
                    "_is_xpu": platform == "xpu",
                    "get_spec": lambda: SimpleNamespace(
                        speculative_algorithm=algorithm
                    ),
                    "sampling_info": SimpleNamespace(
                        facts=SimpleNamespace(all_greedy=greedy)
                    ),
                    "use_rejection_sampling": reject,
                    "tree_speculative_sampling_target_only": (
                        object() if has_kernel else None
                    ),
                }
                self.assertIs(eval(decision, namespace), expected)


if __name__ == "__main__":
    unittest.main()
