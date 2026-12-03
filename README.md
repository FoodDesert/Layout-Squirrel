# Layout Squirrel

Layout Squirrel is a Krita plugin prototype for composing scenes with multiple subjects. It turns an optional layout description and a list of region prompts into editable vector shapes, with each prompt linked to its own region.

![Layout Squirrel architecture](docs/architecture.png)

## What I built

- A Comfy Partner LLM workflow that plans positions, shapes, layering, and palettes while preserving the supplied region tags.
- Editable Krita guides and per-region prompt, weight, feather, and color controls.
- Experimental color hints and a mode that uses the union of the guide shapes as an inpaint mask, with the visible canvas as the background.

This extends [Acly's Krita AI Diffusion](https://github.com/Acly/krita-ai-diffusion), which supplies the Krita integration, regional conditioning, and generation backend. The fork point is [4ec500c](https://github.com/Acly/krita-ai-diffusion/commit/4ec500c0526b80f416951f4d4acfbfeb8e1bc240), whose source reports 1.50.0. This prototype retains an internal 1.51.0 version string for compatibility with its resource manifest. See [third-party notices](THIRD_PARTY_NOTICES.md) for source and license details.

## Install the review build

Use the artifact from the pull request's **Verify and package Layout Squirrel** workflow, or run **python scripts/build_release.py** from a Git checkout to build **dist/layout-squirrel-review.zip**. Unzip the outer archive first.

1. Use Krita 5.x with Python plugins enabled. Import **layout-squirrel-krita.zip** via **Tools > Scripts > Import Python Plugin From File**, then enable **AI Image Diffusion** and restart Krita. The prototype shares the upstream plugin ID. Use a separate Krita profile or back up your existing plugin and settings before replacing it.
2. Use a separate ComfyUI installation with the dependencies required by Krita AI Diffusion and an SDXL workload. The resource manifest records ComfyUI revision **025e679**; the review build has not been end-to-end verified on that revision. Stop ComfyUI, back up its existing **comfyui-tooling-nodes** folder outside **custom_nodes**, and install the bundled replacement at **ComfyUI/custom_nodes/comfyui-tooling-nodes**. Install its requirements using ComfyUI's Python environment. Restart ComfyUI and reconnect from the Krita plugin. A duplicate tooling package or an upstream update can make the Layout Squirrel nodes unavailable.
3. Verify ComfyUI exposes **OpenAIChatNode**, **ETN_LayoutSquirrelLatentColorHint**, and **ETN_LayoutSquirrelColorGuidance**. Sign in to ComfyUI Partner/API access for the layout planner. The layout description and region tags are sent to the selected Partner model. Use an RGB/Alpha document and a compatible SDXL checkpoint for the color experiments.

## Try a two-region layout

Enter a global prompt such as **forest clearing**, a layout description such as **fox on the left, deer on the right**, and region tags such as **"fox, orange fur", "deer, blue fur"**. Click **Generate Layout**. Move or resize the resulting guides, then use **Generate** in the main docker.

With **Use visible layers as background** enabled, the guides can define the edit area when there is no explicit selection and the active layer permits guide-based inpainting. Start with an applied paint layer and compare the generated patch with the original outside the shapes. Turn the option off for fresh full-canvas generation.

**Latent** biases the initial latent. **Guidance** applies a masked color bias during sampling. **Pixel** uses a color guide as an img2img input for fresh generation. These are experimental SDXL color methods. Overlapping shapes, small masks, model priors, or low denoise can cause placement errors, unwanted colors, or visible seams. Prompts and visible guide colors are controls, with no guarantee that the output follows them exactly.

## Verification status

Run `python -m unittest discover -s tests -v` for layout parsing, workflow source checks, and release archive validation. All 16 checks passed locally, including two optional CPU tests against ComfyUI 0.21.1 at revision `26515ac`. Those tests loaded the bundled nodes through ComfyUI's API, exercised mask isolation with synthetic tensors, and checked that Guidance retains an existing model wrapper. To rerun them, set `LAYOUT_SQUIRREL_COMFYUI` to a ComfyUI checkout and run the suite with that checkout's Python environment. The [mask pipeline notes](docs/layout_squirrel_mask_pipeline.md) describe the inpainting path. The older checkout's standalone LAB guidance prototype uses a different custom node and coefficients. This release uses the later tooling-node guidance implementation. The disabled crop-and-stitch experiment is outside this build.

For the portfolio demo, use **Latent** mode and start with fresh generation. **Guidance** is unfinished: the sampler wrapper currently treats an already-denoised output as epsilon, so color direction and strength are unreliable. Full-canvas region inpainting also needs verification of two-pass sizing for small or off-center regions and of how existing previews are applied. The CPU checks confirm node wiring and mask isolation with synthetic inputs. Visual quality, signed guidance magnitudes, and interactive layer behavior remain future work.

Live Krita installation, Partner authentication and layout calls, checkpoint generation, and the visual inpaint boundary require interactive verification. Enable local diagnostics only when needed by setting **LAYOUT_SQUIRREL_DEBUG=1** before launching Krita or ComfyUI. Diagnostic files can include prompts and canvas images.
