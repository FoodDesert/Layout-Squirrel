# Layout Squirrel Mask Pipeline

This describes the current prototype path for Layout Squirrel region inpainting.
It is a debugging map, not a guarantee that every component is working well.

```mermaid
flowchart TD
    A[Krita vector shape\nellipse/rect on Layout Squirrel layer]
    B[Region prompt mask\nused for regional text conditioning]
    C[Inpaint/edit mask\nwhere the sampler is allowed to change pixels]
    D[Latent color hint field\nadds a color-direction nudge to initial latents]
    E[Compositing mask\nalpha applied to returned patch]

    F[Current canvas image\nbackground or preview layer]
    G[VAE encode current image\nor create starting latent]
    H[Apply latent color hint\nlatent += color_delta * hint_strength]
    I[Sampler / denoising loop\ntext + region masks + inpaint mask]
    J[VAE decode generated latent]
    K[Return alpha-masked patch]
    L[Krita layer stack\npatch over preserved background]

    A --> B
    A --> C
    A --> D
    A --> E
    F --> G
    C --> G
    D --> H
    G --> H
    B --> I
    C --> I
    H --> I
    I --> J
    E --> K
    J --> K
    F --> L
    K --> L
```

## What Each Mask Does

- **Region prompt mask:** Controls where the region prompt should influence attention. It should help `"squirrel, pink fur"` apply in the selected area, but it is a bias, not a hard object constraint.
- **Inpaint/edit mask:** Controls where latent/pixel changes are allowed. Outside it, the original image should remain. Its grow/feather settings affect how sharply the edit area transitions.
- **Latent color hint field:** Controls where a color vector is added to the starting latent. This is intended to nudge color, not replace content. The current prototype tries to taper this field toward the edge.
- **Compositing mask:** Controls the alpha of the patch returned to Krita. Even if this is soft, a visible boundary can remain if the generated content inside the patch has different lighting, texture, or color.

## Strength And Sampling

Krita AI Diffusion's **Strength** behaves like img2img denoise strength.

- At `Strength = 1.0`, sampling starts from the beginning of the denoising schedule.
- At lower strength, the workflow starts later in the denoising schedule and preserves more of the current image.
- The latent color hint is currently applied before the sampler, not repeatedly at every denoising step.

This means a lower strength can preserve an unwanted existing subject under the mask, even if the regional prompt asks for something else.

## Current Concern

The color hint is intended to be strongest near the center and weak near the edge. If the generated image still shows a strong colored boundary, possible causes are:

- The color hint field is still effectively too hard or too strong near the edge.
- The inpaint/edit mask and compositing mask are exposing a generated patch with different lighting/texture.
- The regional prompt mask, edit mask, and color hint field have different extents or falloff behavior.
- The source image content under the mask is too strong at lower denoise strengths.
