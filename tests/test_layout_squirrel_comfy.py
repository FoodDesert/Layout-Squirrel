import asyncio
import importlib.util
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace


@unittest.skipUnless(os.environ.get("LAYOUT_SQUIRREL_COMFYUI"), "ComfyUI checkout unavailable")
class ToolingNodesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Run with ComfyUI's Python environment. This loads the real node API without
        # starting an HTTP listener, loading a checkpoint, or making Partner calls.
        sys.path.insert(0, os.environ["LAYOUT_SQUIRREL_COMFYUI"])
        import utils.install_util
        import torch

        sys.argv.append("--cpu")
        try:
            import server
            from comfy.model_sampling import EPS, ModelSamplingDiscrete
        finally:
            sys.argv.pop()
        cls.loop = asyncio.new_event_loop()
        server.PromptServer(cls.loop)
        plugin = Path(__file__).resolve().parents[1] / "custom_nodes/comfyui-tooling-nodes"
        spec = importlib.util.spec_from_file_location("layout_tooling_under_test", plugin / "__init__.py")
        cls.package = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cls.package
        spec.loader.exec_module(cls.package)
        cls.torch = torch
        class SDXLSampling(ModelSamplingDiscrete, EPS):
            pass

        cls.sampling = SDXLSampling()

    @classmethod
    def tearDownClass(cls):
        cls.loop.close()

    def setUp(self):
        self.latent = self.torch.zeros(1, 4, 2, 2)
        self.rgb = self.torch.zeros(1, 2, 2, 3)
        self.rgb[..., 0] = 1
        self.mask = self.torch.tensor([[1.0, 0.0], [0.0, 0.0]])

    def assert_masked_delta(self, delta):
        self.assertTrue(delta[..., 0, 0].abs().max().item() > 0)
        self.assertEqual(self.torch.count_nonzero(delta[..., 0, 1:]).item(), 0)
        self.assertEqual(self.torch.count_nonzero(delta[..., 1, :]).item(), 0)

    def test_registered_nodes_and_masked_latent_hint(self):
        extension = self.loop.run_until_complete(self.package.comfy_entrypoint())
        nodes = self.loop.run_until_complete(extension.get_node_list())
        ids = {node.define_schema().node_id for node in nodes}
        self.assertIn("ETN_LayoutSquirrelColorGuidance", ids)
        self.assertIn("ETN_LayoutSquirrelLatentColorHint", ids)

        node = self.package.nodes.LayoutSquirrelLatentColorHint
        (result,) = node.execute({"samples": self.latent}, self.rgb, self.mask, 0.05)
        self.assert_masked_delta(result["samples"])
        self.assertEqual(self.torch.count_nonzero(self.latent).item(), 0)
        (disabled,) = node.execute({"samples": self.latent}, self.rgb, self.mask, 0.0)
        self.assertTrue(self.torch.equal(disabled["samples"], self.latent))

    def test_per_step_guidance_preserves_existing_wrapper_and_mask(self):
        calls = []
        def previous(_apply, args):
            calls.append(args["timestep"])
            return self.torch.zeros_like(args["input"])

        def clone():
            return SimpleNamespace(set_model_unet_function_wrapper=wrappers.append)

        wrappers = []
        model = SimpleNamespace(
            model_options={"model_function_wrapper": previous},
            model=SimpleNamespace(model_sampling=self.sampling),
            clone=clone,
        )
        node = self.package.nodes.LayoutSquirrelColorGuidance
        (disabled,) = node.execute(model, self.rgb, self.mask, 0.0)
        self.assertIs(disabled, model)
        node.execute(model, self.rgb, self.mask, 0.05)
        output = wrappers[0](None, {"input": self.latent, "timestep": self.torch.tensor([1.0]), "c": {}})
        self.assertEqual(len(calls), 1)
        self.assert_masked_delta(output)
