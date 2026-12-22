"""Check the published recipe and scheduler boundaries without loading model weights."""
import ast
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]


class RecipeTest(unittest.TestCase):
    def test_current_recipe_keeps_teachers_and_physical_mapping(self):
        recipe = json.loads((ROOT / "configs/train_50k_noeval.json").read_text())
        self.assertEqual((recipe["steps"], recipe["eval_steps"], recipe["batch_size"]), (50000, 0, 8))
        self.assertEqual(recipe["scheduler"]["num_decay_steps"], recipe["steps"])
        self.assertEqual(recipe["rename_map"]["observation.images.wrist_right"],
                         "observation.images.camera_wrist_right")
        teachers = recipe["policy"]["align_params"]
        self.assertIn("lingbot-vla-v2-teachers", teachers["depth"]["morgbd_path"])
        self.assertNotIn("v0.5", teachers["depth"]["morgbd_path"])
        self.assertFalse(Path(recipe["dataset"]["root"]).is_absolute())

    def test_scheduler_warmup_and_terminal_rate(self):
        tree = ast.parse((ROOT / "scripts/train_entry.py").read_text())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef))
        factor = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "factor")
        namespace = {"math": math}
        exec(compile(ast.Module(body=[factor], type_ignores=[]), "scheduler", "exec"), namespace)
        recipe = json.loads((ROOT / "configs/train_50k_noeval.json").read_text())["scheduler"]
        settings = SimpleNamespace(**{key: value for key, value in recipe.items() if key != "type"})
        f = lambda step: namespace["factor"](settings, step)
        self.assertGreater(f(0), 0)
        self.assertLess(f(0), f(settings.num_warmup_steps - 1))
        self.assertAlmostEqual(f(settings.num_warmup_steps), 1)
        self.assertAlmostEqual(f(settings.num_decay_steps), settings.decay_lr / settings.peak_lr)
        self.assertEqual(f(settings.num_decay_steps + 100), f(settings.num_decay_steps))


if __name__ == "__main__":
    unittest.main()
