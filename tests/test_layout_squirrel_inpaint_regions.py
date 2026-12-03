from __future__ import annotations

import ast
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def source(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


class LayoutSquirrelInpaintRegionsTests(unittest.TestCase):
    def test_touched_files_compile(self):
        for path in [
            "ai_diffusion/settings.py",
            "ai_diffusion/backend/api.py",
            "ai_diffusion/backend/comfy_workflow.py",
            "ai_diffusion/backend/workflow.py",
            "ai_diffusion/ui/layout_regions.py",
            "ai_diffusion/model/region.py",
            "ai_diffusion/model/model.py",
            "ai_diffusion/api.py",
        ]:
            compile(source(path), path, "exec")

    def test_setting_is_declared(self):
        text = source("ai_diffusion/settings.py")
        self.assertIn("llm_layout_inpaint_regions: bool", text)
        self.assertIn('"Layout Squirrel Inpaint Regions"', text)
        self.assertIn("Use the union of Layout Squirrel regions as the inpaint mask", text)

    def test_ui_exposes_and_persists_inpaint_checkbox_only(self):
        text = source("ai_diffusion/ui/layout_regions.py")
        self.assertIn("QCheckBox", text)
        self.assertIn("self.inpaint_regions = QCheckBox", text)
        self.assertIn("Use visible layers as background", text)
        self.assertIn("visible non-control layers as the background", text)
        self.assertIn("Turn off for a new full-image regional generation", text)
        self.assertIn("settings.llm_layout_inpaint_regions", text)
        self.assertIn("self.inpaint_regions.toggled.connect(self._save_defaults)", text)
        self.assertIn("self.inpaint_regions.isChecked()", text)
        self.assertIn('self.color_hint_mode.addItem(_("Guidance"), "guidance")', text)

    def test_generation_routes_layout_regions_to_inpaint_mask(self):
        text = source("ai_diffusion/model/model.py")
        tree = ast.parse(text)
        names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        attrs = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
        self.assertIn("get_layout_squirrel_inpaint_mask", names)
        self.assertIn("llm_layout_inpaint_regions", attrs)
        self.assertIn("layout_inpaint_regions", names)
        self.assertIn("mask", names)
        self.assertIn("inpaint_mode", names)
        self.assertIn("InpaintMode", names)
        self.assertIn(
            "regions=[] if layout_inpaint_regions else job_regions",
            text,
        )
        self.assertIn(
            "preprocess_bounds = mask.bounds if layout_inpaint_regions else selection_bounds",
            text,
        )
        self.assertIn(
            "self._get_current_image(image_bounds, include_preview=layout_inpaint_regions)",
            text,
        )
        self.assertIn("image_bounds = Bounds(0, 0, *extent) if layout_inpaint_regions else bounds", text)
        self.assertIn("inpaint.target_bounds = bounds", text)
        self.assertIn("input.images.latent_hint_image = latent_hint", text)
        self.assertIn("input.images.latent_hint_mode = mode", text)
        self.assertIn('settings.llm_layout_color_hint_mode in ("latent", "guidance")', text)
        self.assertIn("active_style = self._ensure_supported_active_style(client)", text)
        self.assertIn("def _ensure_supported_active_style", text)
        self.assertIn("is_style_supported(style, client)", text)
        self.assertIn("filter_supported_styles(Styles.list().filtered(), client)", text)
        self.assertIn("layout_squirrel_input_image.png", text)
        self.assertIn('job_params.metadata["layout_squirrel_inpaint_regions"] = True', text)
        self.assertIn("def _apply_layout_squirrel_inpaint_alpha", text)
        self.assertIn("CompositionMode_DestinationIn", text)
        self.assertIn('params.metadata.get("layout_squirrel_backend_masked", False)', text)
        self.assertIn("guide boundary visible in every color mode", text)
        self.assertIn("layout_squirrel_alpha_mask.png", text)
        self.assertIn("def _write_layout_squirrel_result_debug", text)
        self.assertIn("layout_squirrel_debug_outputs", text)
        self.assertIn("last_raw_", text)
        self.assertIn("last_applied_", text)
        self.assertIn("inpaint.fill = FillMode.none", text)
        self.assertIn('"latent_hint_used"', text)
        self.assertIn('job.params.metadata.get("layout_squirrel_inpaint_regions")', text)
        self.assertIn("ApplyBehavior.layer", text)
        self.assertIn("else settings.apply_behavior", text)
        self.assertIn("layout_squirrel_inpaint = job.params.metadata.get", text)
        self.assertIn('self._layer.name.startswith("[Preview] ")', text)
        self.assertIn('"[Generated] " + self._layer.name[len("[Preview] ") :]', text)
        self.assertIn("self._layer.is_locked = False", text)
        self.assertIn("inpaint.grow = 0", text)
        self.assertIn("inpaint.feather = 0", text)
        self.assertIn("inpaint.blend = 0", text)
        self.assertIn("The visible Layout Squirrel shapes are the edit boundary", text)
        self.assertNotIn("def _raise_layout_squirrel_layers", text)

    def test_combined_mask_helper_uses_layout_regions_only(self):
        text = source("ai_diffusion/model/region.py")
        tree = ast.parse(text)
        helper = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
            and node.name == "get_layout_squirrel_inpaint_mask"
        )
        helper_text = ast.get_source_segment(text, helper) or ""
        self.assertIn("_uses_full_strength_mask", helper_text)
        self.assertIn("Bounds.union", helper_text)
        self.assertIn("Image.mask_add", helper_text)
        self.assertIn("to_mask(bounds)", helper_text)
        self.assertIn("selection_padding", helper_text)

    def test_region_prompt_can_skip_global_prompt_merge(self):
        text = source("ai_diffusion/model/region.py")
        self.assertIn("merge_root_prompt_into_regions=True", text)
        self.assertIn("if merge_root_prompt_into_regions", text)
        self.assertIn("else weighted_prompt", text)

    def test_latent_color_hint_tapers_toward_region_edges(self):
        text = source("ai_diffusion/model/region.py")
        self.assertIn("def _latent_cell_edge_falloff", text)
        self.assertIn("math.hypot", text)
        self.assertIn("falloff.get((lx, ly), 0.0)", text)
        self.assertIn("def _average_alpha_in_latent_cell", text)

    def test_standard_inpaint_consumes_latent_hint(self):
        workflow = source("ai_diffusion/backend/workflow.py")
        self.assertIn("latent_hint: Image | None = None", workflow)
        self.assertIn("latent_hint_mode: str = \"latent\"", workflow)
        self.assertIn("def apply_layout_squirrel_color_hint", workflow)
        self.assertIn("w.layout_squirrel_latent_color_hint", workflow)
        self.assertIn("w.layout_squirrel_color_guidance", workflow)
        self.assertIn('if mode == "guidance":', workflow)
        self.assertIn("ensure(i.images).latent_hint_image", workflow)
        self.assertIn("ensure(i.images).latent_hint_mode", workflow)
        tree = ast.parse(workflow)
        helper = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
            and node.name == "inpaint"
        )
        helper_text = ast.get_source_segment(workflow, helper) or ""
        self.assertIn("apply_layout_squirrel_color_hint", helper_text)

    def test_backend_api_carries_latent_hint_mode(self):
        text = source("ai_diffusion/backend/api.py")
        self.assertIn("latent_hint_image: Image | None = None", text)
        self.assertIn('latent_hint_mode: str = "latent"', text)

    def test_base_prompt_has_neutral_default(self):
        settings_text = source("ai_diffusion/settings.py")
        ui_text = source("ai_diffusion/ui/layout_regions.py")
        self.assertIn('"scenic background"', settings_text)
        self.assertIn('if prompt == "":', ui_text)
        self.assertNotIn('elif prompt in', ui_text)


if __name__ == "__main__":
    unittest.main()
