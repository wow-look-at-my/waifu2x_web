# waifu2x_web

Client-side waifu2x 2x and 4x image upscaler running fully in the browser using WebGL2.

## Architecture

- **Model**: the waifu2x 2x network: conv layers, then a transposed conv that doubles the size (4x runs two 2x passes consecutively in worker memory)
- **Inference**: Custom WebGL2 shaders using `TEXTURE_2D_ARRAY`, MRT (up to multiple attachments), and Winograd `F(2x2, 3x3)` for 3x3 hidden conv layers, running in a Web Worker via OffscreenCanvas
- **Tiling**: The image is split into equal tiles of at most 192x192 source pixels (128x128 when `MAX_TEXTURE_SIZE < 4096`). Each tile carries a 7px border that the network consumes, so the seams do not show
- **Models**: Binary `.bin` files in `models/` (converted from nagadomi/waifu2x JSON weights)

## Project structure

```
src/           TypeScript source
  app.ts       UI: paste, drop and file input, side-by-side preview + magnifier, result actions
  client.ts    Main-thread side of the worker: requests by id, cancel by restart
  protocol.ts  Message and timing types shared with the worker
  worker.ts    Web Worker entry point: runs requests in order, encodes the PNG
  waifu2x.ts   WebGL2 engine, model loading, Winograd/MRT inference (runs in worker)
  alpha.ts     Colour bleed into transparent pixels before an upscale
shaders/       GLSL ES 3.00 shaders (WebGL2), bundled into worker.js as text
  fullscreen.vert.glsl   Vertex-less fullscreen triangle vertex shader
  conv_first.frag.glsl   Layer 0 3x3 conv (4-MRT, supports RGB and AAA alpha mode)
  conv.frag.glsl         General valid convolution fallback (sampler2DArray, 4-MRT)
  winograd_in.frag.glsl  Winograd F(2x2, 3x3) input transform (V = B^T d B)
  winograd_gemm.frag.glsl Winograd F(2x2, 3x3) register-blocked batched GEMM (4x2 or 4x1 MRT)
  winograd_out.frag.glsl Winograd F(2x2, 3x3) output transform + bias + LeakyReLU
  deconv.frag.glsl       Cropped 4x4 stride-2 transposed convolution with direct alpha output
models/        Pre-trained binary model weights
css/           Styles
tests/         Browser tests of build/ (node:test + playwright-core)
scripts/       screenshots.ts, behind `just screenshots`
build.mjs      esbuild build script
justfile       Build, check and test recipes
```

## Build and test

```bash
npm install
just build    # production build to build/
just dev      # dev build with sourcemaps
just check    # tsc --noEmit over src/ and tests/
just test     # build, then run tests/*.test.ts in headless Chromium
just screenshots out/    # paste, upscale, and save a screenshot of each step
```

`UPDATE_FIXTURES=1 just test` writes the current results over the reference images in `tests/fixtures/`.

## Key details

- TypeScript compiled and bundled with esbuild (entry points: app.js + worker.js)
- All WebGL2 processing runs off the main thread in a Web Worker with OffscreenCanvas
- CSP meta tag restricts all network to same-origin (GitHub Pages). A test cannot `fetch` a blob URL for the same reason
- Feature maps stored in multiple ping-pong `TEXTURE_2D_ARRAY` buffers (RGBA32F with RGBA16F fallback on half-float-only GPUs) and reused via a high-water-mark GPU buffer pool
- Weights stored as RGBA32F (or RGBA16F fallback) textures. Winograd weights are pre-transformed once on load
- Valid convolution (no padding) shrinks spatial dims by 2 per layer
- Tile pixels are mirrored past the image edges
- `readPixels` writes each tile straight into the result buffer. Transparent tiles composite upscaled alpha directly into the output framebuffer's alpha channel via `colorMask` so RGB+A come back in one `readPixels`
- Non-blocking per-layer GPU timing uses `EXT_disjoint_timer_query_webgl2` with zero `gl.finish()` stalls
- An upscale is one synchronous loop in the worker, so Cancel ends the worker and starts another
- The tests run on SwiftShader, which needs seconds for each tile. Keep the fixtures small
