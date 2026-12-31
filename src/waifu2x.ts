// waifu2x.ts: WebGL2 inference engine using TEXTURE_2D_ARRAY, MRT, and Winograd F(2x2, 3x3).

import { bleedColour } from './alpha';
import type { TimingData } from './protocol';
import vertSrc from '../shaders/fullscreen.vert.glsl';
import convFirstSrc from '../shaders/conv_first.frag.glsl';
import convDirectSrc from '../shaders/conv.frag.glsl';
import winogradInSrc from '../shaders/winograd_in.frag.glsl';
import winogradGemmSrc from '../shaders/winograd_gemm.frag.glsl';
import winogradOutSrc from '../shaders/winograd_out.frag.glsl';
import deconvSrc from '../shaders/deconv.frag.glsl';

interface ExtDisjointTimerQueryWebGL2 {
    TIME_ELAPSED_EXT: number;
    GPU_DISJOINT_EXT: number;
}

interface LayerShape {
    nI: number;
    nO: number;
    kH: number;
    kW: number;
    isDeconv: boolean;
}

type LayerKind = 'first' | 'winograd' | 'direct' | 'deconv';

interface Layer extends LayerShape {
    kind: LayerKind;
    numIG: number;
    numOG: number;
    paddedOG: number;
    weightTex: WebGLTexture;
    biasTex: WebGLTexture | null;
    deconvBias: [number, number, number] | null;
}

interface Program {
    handle: WebGLProgram;
    uniforms: Record<string, WebGLUniformLocation | null>;
}

interface PingBuffer {
    tex: WebGLTexture;
    fbos4: WebGLFramebuffer[];
    fbosChunk: WebGLFramebuffer[];
}

interface GpuPool {
    capTileW: number;
    capTileH: number;
    capOutW: number;
    capOutH: number;
    pingCap: [{ w: number; h: number; d: number }, { w: number; h: number; d: number }];
    vCapW: number;
    vCapH: number;
    mCapW: number;
    mCapH: number;
    inputTex: WebGLTexture;
    ping: [PingBuffer, PingBuffer];
    vTex: WebGLTexture | null;
    vFbos: WebGLFramebuffer[];
    mTex: WebGLTexture | null;
    mFbo: WebGLFramebuffer | null;
    outTex: WebGLTexture;
    outFbo: WebGLFramebuffer;
}

interface Plan {
    tileW: number;
    tileH: number;
    strideX: number;
    strideY: number;
    pool: GpuPool;
    layerDims: Array<{ inW: number; inH: number; outW: number; outH: number }>;
    cropX: number;
    cropY: number;
}

interface PendingQuery {
    layerIndex: number;
    isDeconv: boolean;
    query: WebGLQuery;
}

export interface Upscaled {
    pixels: Uint8ClampedArray<ArrayBuffer>;
    width: number;
    height: number;
    timing: TimingData;
}

// Source pixels that the network consumes on each side of a tile.
const BORDER = 7;

export class Waifu2x {
    private gl: WebGL2RenderingContext;
    private timerExt: ExtDisjointTimerQueryWebGL2 | null;
    private mrt8: boolean;
    private ogChunk: number;
    private featureFormat: number;
    private weightFormat: number;
    private maxTile: number;

    private convFirst: Program;
    private convDirect: Program;
    private winIn: Program;
    private winGemm: Program;
    private winOut: Program;
    private deconv: Program;
    private emptyVAO: WebGLVertexArrayObject;

    private models = new Map<string, Layer[]>();
    private pool: GpuPool | null = null;
    private pendingQueries: PendingQuery[] = [];

    constructor() {
        const canvas = new OffscreenCanvas(1, 1);
        const gl = canvas.getContext('webgl2', {
            antialias: false,
            alpha: false,
            depth: false,
            stencil: false,
            powerPreference: 'high-performance',
        });
        if (!gl) throw new Error('WebGL2 is not supported in this browser');

        const hasFloat = !!gl.getExtension('EXT_color_buffer_float');
        const hasHalfFloat = !!gl.getExtension('EXT_color_buffer_half_float');
        if (!hasFloat && !hasHalfFloat) {
            throw new Error('Floating-point render target extension is not available');
        }

        this.gl = gl;
        this.timerExt = gl.getExtension('EXT_disjoint_timer_query_webgl2') as ExtDisjointTimerQueryWebGL2 | null;

        const maxDrawBuffers = gl.getParameter(gl.MAX_DRAW_BUFFERS) as number;
        const maxColorAttachments = gl.getParameter(gl.MAX_COLOR_ATTACHMENTS) as number;
        this.mrt8 = Math.min(maxDrawBuffers, maxColorAttachments) >= 8;
        this.ogChunk = this.mrt8 ? 8 : 4;

        // Prefer RGBA32F for bit-accurate Winograd precision when available; fall back to RGBA16F on half-float GPUs.
        this.featureFormat = hasFloat ? gl.RGBA32F : gl.RGBA16F;
        this.weightFormat = hasFloat ? gl.RGBA32F : gl.RGBA16F;

        const maxTexSize = gl.getParameter(gl.MAX_TEXTURE_SIZE) as number;
        this.maxTile = maxTexSize >= 4096 ? 192 : 128;

        const mrtHeader = `#version 300 es\n${this.mrt8 ? '#define MRT8\n' : ''}`;

        this.convFirst = this.createProgram(vertSrc, convFirstSrc,
            ['u_input', 'u_weights', 'u_biases', 'u_ogBase', 'u_alphaMode'],
            { u_input: 0, u_weights: 1, u_biases: 2 });
        this.convDirect = this.createProgram(vertSrc, convDirectSrc,
            ['u_input', 'u_weights', 'u_biases', 'u_numInputGroups', 'u_ogBase', 'u_kernelSize'],
            { u_input: 0, u_weights: 1, u_biases: 2 });
        this.winIn = this.createProgram(vertSrc, mrtHeader + winogradInSrc,
            ['u_input', 'u_numInputGroups', 'u_pass'],
            { u_input: 0 });
        this.winGemm = this.createProgram(vertSrc, mrtHeader + winogradGemmSrc,
            ['u_V', 'u_U', 'u_numInputGroups', 'u_paddedOG', 'u_bW4', 'u_bH', 'u_ogBase'],
            { u_V: 0, u_U: 1 });
        this.winOut = this.createProgram(vertSrc, mrtHeader + winogradOutSrc,
            ['u_M', 'u_biases', 'u_bW4', 'u_bH', 'u_ogBase'],
            { u_M: 0, u_biases: 2 });
        this.deconv = this.createProgram(vertSrc, deconvSrc,
            ['u_input', 'u_weights', 'u_bias', 'u_numInputGroups', 'u_cropOffset', 'u_alphaOut'],
            { u_input: 0, u_weights: 1 });

        this.emptyVAO = gl.createVertexArray()!;
    }

    async loadModel(url: string, onProgress?: (ratio: number) => void): Promise<void> {
        if (this.models.has(url)) return;

        const resp = await fetch(url);
        if (!resp.ok) throw new Error(`Model download failed: HTTP ${resp.status} for ${url}`);

        let buffer: ArrayBuffer;
        if (!resp.body) {
            buffer = await resp.arrayBuffer();
            if (onProgress) onProgress(1);
        } else {
            // Content-Length counts compressed bytes, so the ratio can pass one.
            const total = parseInt(resp.headers.get('content-length') || '0', 10);
            const reader = resp.body.getReader();
            const chunks: Uint8Array[] = [];
            let loaded = 0;

            for (;;) {
                const { done, value } = await reader.read();
                if (done) break;
                chunks.push(value);
                loaded += value.length;
                if (onProgress && total) onProgress(Math.min(1, loaded / total));
            }

            const buf = new Uint8Array(loaded);
            let pos = 0;
            for (const chunk of chunks) {
                buf.set(chunk, pos);
                pos += chunk.length;
            }
            buffer = buf.buffer;
        }

        this.models.set(url, this.parseModel(buffer, url));
    }

    process(
        image: ImageBitmap,
        modelUrl: string,
        scale: 2 | 4 = 2,
        onProgress?: (ratio: number) => void,
    ): Upscaled {
        const totalStart = performance.now();
        const model = this.models.get(modelUrl);
        if (!model) throw new Error(`Model is not loaded: ${modelUrl}`);

        this.discardPendingQueries();

        const srcW = image.width;
        const srcH = image.height;
        const srcCanvas = new OffscreenCanvas(srcW, srcH);
        const srcCtx = srcCanvas.getContext('2d', { willReadFrequently: true });
        if (!srcCtx) throw new Error(`Cannot decode ${srcW} x ${srcH} image on canvas`);
        srcCtx.drawImage(image, 0, 0);
        let pixels: Uint8ClampedArray<ArrayBuffer> = srcCtx.getImageData(0, 0, srcW, srcH).data as Uint8ClampedArray<ArrayBuffer>;
        let w = srcW;
        let h = srcH;

        const convCount = model.filter(l => !l.isDeconv).length;
        const timing: TimingData = {
            totalMs: 0,
            prepareMs: performance.now() - totalStart,
            tileCount: 0,
            tileExtractMs: 0,
            uploadMs: 0,
            convLayerMs: new Array(convCount).fill(0),
            deconvMs: 0,
            gpuMs: 0,
            readbackMs: 0,
            encodeMs: 0,
            hasGpuTimers: false,
        };

        const passes = scale === 4 ? 2 : 1;
        const tiles1 = this.countTiles(w, h);
        const tiles2 = passes === 2 ? this.countTiles(w * 2, h * 2) : 0;
        const totalWork = tiles1 + tiles2;
        let completedWork = 0;

        for (let pass = 0; pass < passes; pass++) {
            const passRes = this.processPass(
                pixels, w, h, model, timing,
                passTilesDone => {
                    if (onProgress) onProgress((completedWork + passTilesDone) / totalWork);
                },
            );
            completedWork += pass === 0 ? tiles1 : tiles2;
            pixels = passRes.pixels;
            w = passRes.width;
            h = passRes.height;
        }

        timing.totalMs = performance.now() - totalStart;
        return { pixels, width: w, height: h, timing };
    }

    // Resolves queued EXT_disjoint_timer_query_webgl2 timers without stalling tile execution.
    async collectGpuTimings(timing: TimingData): Promise<void> {
        const ext = this.timerExt;
        const queries = this.pendingQueries;
        this.pendingQueries = [];
        if (!ext || queries.length === 0) return;

        const gl = this.gl;
        try {
            if (gl.isContextLost()) return;
            const last = queries[queries.length - 1].query;
            const deadline = performance.now() + 50;
            while (!gl.getQueryParameter(last, gl.QUERY_RESULT_AVAILABLE) && performance.now() < deadline) {
                await new Promise(r => setTimeout(r, 1));
                if (gl.isContextLost()) return;
            }
            if (!gl.getQueryParameter(last, gl.QUERY_RESULT_AVAILABLE)) return;
            if (gl.getParameter(ext.GPU_DISJOINT_EXT)) return;

            let gpuDrawTotal = 0;
            for (const q of queries) {
                if (!gl.getQueryParameter(q.query, gl.QUERY_RESULT_AVAILABLE)) return;
                const ms = (gl.getQueryParameter(q.query, gl.QUERY_RESULT) as number) / 1e6;
                if (q.isDeconv) timing.deconvMs += ms;
                else timing.convLayerMs[q.layerIndex] += ms;
                gpuDrawTotal += ms;
            }
            timing.hasGpuTimers = true;
            timing.readbackMs = Math.max(0, timing.gpuMs - gpuDrawTotal);
        } finally {
            if (!gl.isContextLost()) {
                for (const q of queries) gl.deleteQuery(q.query);
            }
        }
    }

    private discardPendingQueries(): void {
        const gl = this.gl;
        if (!gl.isContextLost()) {
            for (const q of this.pendingQueries) gl.deleteQuery(q.query);
        }
        this.pendingQueries = [];
    }

    private countTiles(w: number, h: number): number {
        const maxStride = this.maxTile - 2 * BORDER;
        return Math.ceil(w / maxStride) * Math.ceil(h / maxStride);
    }

    private processPass(
        src: Uint8ClampedArray<ArrayBuffer>,
        srcW: number,
        srcH: number,
        model: Layer[],
        timing: TimingData,
        onTileDone?: (doneInPass: number) => void,
    ): { pixels: Uint8ClampedArray<ArrayBuffer>; width: number; height: number } {
        const prepStart = performance.now();
        const gl = this.gl;
        const outW = srcW * 2;
        const outH = srcH * 2;
        const src32 = new Uint32Array(src.buffer, src.byteOffset, srcW * srcH);

        let hasAlpha = false;
        for (let i = 3; i < src.length; i += 4) {
            if (src[i] !== 255) {
                hasAlpha = true;
                break;
            }
        }
        if (hasAlpha) bleedColour(src, srcW, srcH, BORDER);

        // Equal tiles that cover the image waste less work than fixed ones.
        const maxStride = this.maxTile - 2 * BORDER;
        const tilesX = Math.ceil(srcW / maxStride);
        const tilesY = Math.ceil(srcH / maxStride);
        const strideX = Math.ceil(srcW / tilesX);
        const strideY = Math.ceil(srcH / tilesY);
        const tileW = strideX + 2 * BORDER;
        const tileH = strideY + 2 * BORDER;
        const totalTiles = tilesX * tilesY;
        timing.tileCount += totalTiles;

        const mirrorX = mirrorTable(tilesX * strideX + 2 * BORDER, srcW);
        const mirrorY = mirrorTable(tilesY * strideY + 2 * BORDER, srcH);

        const plan = this.ensurePlan(model, tileW, tileH, strideX, strideY);

        let pixels: Uint8ClampedArray<ArrayBuffer>;
        try {
            pixels = new Uint8ClampedArray(outW * outH * 4);
        } catch {
            throw new Error(`Image is too large: no memory for a ${outW} x ${outH} result`);
        }
        const out = new Uint8Array(pixels.buffer);

        const tile = new Uint8Array(tileW * tileH * 4);
        const tile32 = new Uint32Array(tile.buffer);

        timing.prepareMs += performance.now() - prepStart;

        gl.bindVertexArray(this.emptyVAO);
        gl.pixelStorei(gl.PACK_ROW_LENGTH, outW);

        let processed = 0;
        for (let ty = 0; ty < tilesY; ty++) {
            for (let tx = 0; tx < tilesX; tx++) {
                const outX = tx * strideX * 2;
                const outY = ty * strideY * 2;
                const drawW = Math.min(strideX * 2, outW - outX);
                const drawH = Math.min(strideY * 2, outH - outY);

                let t0 = performance.now();
                const xBase = tx * strideX;
                const xStart = Math.max(0, BORDER - xBase);
                const xEnd = Math.min(tileW, srcW + BORDER - xBase);
                const hasInterior = xEnd > xStart;

                for (let y = 0; y < tileH; y++) {
                    const srcRow = mirrorY[ty * strideY + y] * srcW;
                    const dstRow = y * tileW;
                    for (let x = 0; x < xStart; x++) {
                        tile32[dstRow + x] = src32[srcRow + mirrorX[xBase + x]];
                    }
                    if (hasInterior) {
                        const s = srcRow + xBase + xStart - BORDER;
                        tile32.set(src32.subarray(s, s + (xEnd - xStart)), dstRow + xStart);
                    }
                    for (let x = xEnd; x < tileW; x++) {
                        tile32[dstRow + x] = src32[srcRow + mirrorX[xBase + x]];
                    }
                }

                let minA = 255;
                let maxA = 0;
                if (hasAlpha) {
                    for (let i = 3; i < tile.length; i += 4) {
                        const a = tile[i];
                        if (a < minA) minA = a;
                        if (a > maxA) maxA = a;
                        if (minA < 255 && maxA > 0) break;
                    }
                }
                timing.tileExtractMs += performance.now() - t0;

                // A fully transparent tile stays zero in the result.
                if (!hasAlpha || maxA > 0) {
                    t0 = performance.now();
                    gl.activeTexture(gl.TEXTURE0);
                    gl.bindTexture(gl.TEXTURE_2D, plan.pool.inputTex);
                    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, plan.tileW, plan.tileH,
                        gl.RGBA, gl.UNSIGNED_BYTE, tile);
                    timing.uploadMs += performance.now() - t0;

                    t0 = performance.now();
                    this.runNetwork(model, plan, drawW, drawH, false);

                    // Upscale alpha directly into the alpha channel of the same output FBO.
                    if (hasAlpha && minA < 255) {
                        this.runNetwork(model, plan, drawW, drawH, true);
                    }

                    gl.readPixels(0, 0, drawW, drawH, gl.RGBA, gl.UNSIGNED_BYTE,
                        out, (outY * outW + outX) * 4);
                    const gpuWall = performance.now() - t0;
                    timing.gpuMs += gpuWall;
                    timing.readbackMs += gpuWall;
                }

                // A lost context reads back zeros and raises no error.
                if (gl.isContextLost())
                    throw new Error('The WebGL context was lost during the upscale. Reload the page.');

                processed++;
                if (onTileDone) onTileDone(processed);
            }
        }

        gl.pixelStorei(gl.PACK_ROW_LENGTH, 0);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.bindVertexArray(null);

        return { pixels, width: outW, height: outH };
    }

    // Runs all network layers for one tile. In alphaPass, reads inputTex.aaa and writes
    // only the alpha channel of plan.pool.outFbo so RGB and A come back in a single readPixels.
    private runNetwork(
        model: Layer[],
        plan: Plan,
        drawW: number,
        drawH: number,
        alphaPass: boolean,
    ): void {
        const gl = this.gl;
        const ext = this.timerExt;
        const pool = plan.pool;
        let pingIdx = 0;

        for (let li = 0; li < model.length; li++) {
            const layer = model[li];
            const dims = plan.layerDims[li];

            let query: WebGLQuery | null = null;
            if (ext) {
                query = gl.createQuery();
                if (query) gl.beginQuery(ext.TIME_ELAPSED_EXT, query);
            }

            if (layer.kind === 'first') {
                const dst = pool.ping[0];
                const prog = this.convFirst;
                const u = prog.uniforms;

                gl.useProgram(prog.handle);
                gl.viewport(0, 0, dims.outW, dims.outH);
                gl.activeTexture(gl.TEXTURE0);
                gl.bindTexture(gl.TEXTURE_2D, pool.inputTex);
                gl.activeTexture(gl.TEXTURE1);
                gl.bindTexture(gl.TEXTURE_2D, layer.weightTex);
                gl.activeTexture(gl.TEXTURE2);
                gl.bindTexture(gl.TEXTURE_2D, layer.biasTex!);
                gl.uniform1i(u.u_alphaMode, alphaPass ? 1 : 0);

                for (let f = 0, og = 0; og < layer.numOG; f++, og += 4) {
                    gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fbos4[f]);
                    gl.uniform1i(u.u_ogBase, og);
                    gl.drawArrays(gl.TRIANGLES, 0, 3);
                }
                pingIdx = 0;
            } else if (layer.kind === 'winograd') {
                const src = pool.ping[pingIdx];
                const dstIdx = 1 - pingIdx;
                const dst = pool.ping[dstIdx];
                const bW = (dims.outW + 1) >> 1;
                const bH = (dims.outH + 1) >> 1;
                const bW4 = (bW + 3) >> 2;

                // 1. Input transform: src -> vTex (2 draws with MRT8, 4 with MRT4).
                {
                    const prog = this.winIn;
                    const u = prog.uniforms;
                    gl.useProgram(prog.handle);
                    gl.viewport(0, 0, bW, bH * layer.numIG);
                    gl.activeTexture(gl.TEXTURE0);
                    gl.bindTexture(gl.TEXTURE_2D_ARRAY, src.tex);
                    gl.uniform1i(u.u_numInputGroups, layer.numIG);

                    for (let p = 0; p < pool.vFbos.length; p++) {
                        gl.bindFramebuffer(gl.FRAMEBUFFER, pool.vFbos[p]);
                        gl.uniform1i(u.u_pass, p);
                        gl.drawArrays(gl.TRIANGLES, 0, 3);
                    }
                }

                // 2 & 3. Chunked GEMM -> L2-resident mTex, then output transform -> dst.
                const gemmProg = this.winGemm;
                const gu = gemmProg.uniforms;
                const outProg = this.winOut;
                const ou = outProg.uniforms;

                const gemmW = 4 * bW4;
                const ogChunk = this.ogChunk;

                for (let f = 0, ogBase = 0; ogBase < layer.numOG; f++, ogBase += ogChunk) {
                    gl.useProgram(gemmProg.handle);
                    gl.bindFramebuffer(gl.FRAMEBUFFER, pool.mFbo!);
                    gl.viewport(0, 0, gemmW, 16 * bH);
                    gl.activeTexture(gl.TEXTURE0);
                    gl.bindTexture(gl.TEXTURE_2D_ARRAY, pool.vTex!);
                    gl.activeTexture(gl.TEXTURE1);
                    gl.bindTexture(gl.TEXTURE_2D, layer.weightTex);
                    gl.uniform1i(gu.u_numInputGroups, layer.numIG);
                    gl.uniform1i(gu.u_paddedOG, layer.paddedOG);
                    gl.uniform1i(gu.u_bW4, bW4);
                    gl.uniform1i(gu.u_bH, bH);
                    gl.uniform1i(gu.u_ogBase, ogBase);
                    gl.drawArrays(gl.TRIANGLES, 0, 3);

                    gl.useProgram(outProg.handle);
                    gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fbosChunk[f]);
                    gl.viewport(0, 0, dims.outW, dims.outH);
                    gl.activeTexture(gl.TEXTURE0);
                    gl.bindTexture(gl.TEXTURE_2D_ARRAY, pool.mTex!);
                    gl.activeTexture(gl.TEXTURE2);
                    gl.bindTexture(gl.TEXTURE_2D, layer.biasTex!);
                    gl.uniform1i(ou.u_bW4, bW4);
                    gl.uniform1i(ou.u_bH, bH);
                    gl.uniform1i(ou.u_ogBase, ogBase);
                    gl.drawArrays(gl.TRIANGLES, 0, 3);
                }
                pingIdx = dstIdx;
            } else if (layer.kind === 'direct') {
                const src = pool.ping[pingIdx];
                const dstIdx = 1 - pingIdx;
                const dst = pool.ping[dstIdx];
                const prog = this.convDirect;
                const u = prog.uniforms;

                gl.useProgram(prog.handle);
                gl.viewport(0, 0, dims.outW, dims.outH);
                gl.activeTexture(gl.TEXTURE0);
                gl.bindTexture(gl.TEXTURE_2D_ARRAY, src.tex);
                gl.activeTexture(gl.TEXTURE1);
                gl.bindTexture(gl.TEXTURE_2D, layer.weightTex);
                gl.activeTexture(gl.TEXTURE2);
                gl.bindTexture(gl.TEXTURE_2D, layer.biasTex!);
                gl.uniform1i(u.u_numInputGroups, layer.numIG);
                gl.uniform2i(u.u_kernelSize, layer.kW, layer.kH);

                for (let f = 0, og = 0; og < layer.numOG; f++, og += 4) {
                    gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fbos4[f]);
                    gl.uniform1i(u.u_ogBase, og);
                    gl.drawArrays(gl.TRIANGLES, 0, 3);
                }
                pingIdx = dstIdx;
            } else {
                // Deconv layer: writes cropped tile output straight into pool.outFbo.
                const src = pool.ping[pingIdx];
                const prog = this.deconv;
                const u = prog.uniforms;
                const bias = layer.deconvBias!;

                gl.useProgram(prog.handle);
                gl.bindFramebuffer(gl.FRAMEBUFFER, pool.outFbo);
                gl.viewport(0, 0, drawW, drawH);
                gl.activeTexture(gl.TEXTURE0);
                gl.bindTexture(gl.TEXTURE_2D_ARRAY, src.tex);
                gl.activeTexture(gl.TEXTURE1);
                gl.bindTexture(gl.TEXTURE_2D, layer.weightTex);
                gl.uniform3f(u.u_bias, bias[0], bias[1], bias[2]);
                gl.uniform1i(u.u_numInputGroups, layer.numIG);
                gl.uniform2i(u.u_cropOffset, plan.cropX, plan.cropY);
                gl.uniform1i(u.u_alphaOut, alphaPass ? 1 : 0);

                if (alphaPass) gl.colorMask(false, false, false, true);
                gl.drawArrays(gl.TRIANGLES, 0, 3);
                if (alphaPass) gl.colorMask(true, true, true, true);
            }

            if (ext && query) {
                gl.endQuery(ext.TIME_ELAPSED_EXT);
                this.pendingQueries.push({ layerIndex: li, isDeconv: layer.isDeconv, query });
            }
        }
    }

    private ensurePlan(model: Layer[], tileW: number, tileH: number, strideX: number, strideY: number): Plan {
        const layerDims: Plan['layerDims'] = [];
        const pingMaxW: [number, number] = [1, 1];
        const pingMaxH: [number, number] = [1, 1];
        const pingMaxD: [number, number] = [4, 4];

        let hasWinograd = false;
        let maxBW4 = 1;
        let maxBH = 1;
        let maxVHeight = 1;

        let curW = tileW;
        let curH = tileH;
        let pingIdx = 0;
        let cropX = 0;
        let cropY = 0;

        for (let li = 0; li < model.length; li++) {
            const layer = model[li];
            if (layer.isDeconv) {
                const fullW = (curW - 1) * 2 + layer.kW;
                const fullH = (curH - 1) * 2 + layer.kH;
                const outTileW = strideX * 2;
                const outTileH = strideY * 2;
                cropX = (fullW - outTileW) >> 1;
                cropY = (fullH - outTileH) >> 1;
                layerDims.push({ inW: curW, inH: curH, outW: outTileW, outH: outTileH });
                curW = outTileW;
                curH = outTileH;
            } else {
                const outW = curW - (layer.kW - 1);
                const outH = curH - (layer.kH - 1);
                layerDims.push({ inW: curW, inH: curH, outW, outH });

                const dstIdx = layer.kind === 'first' ? 0 : 1 - pingIdx;
                pingMaxW[dstIdx] = Math.max(pingMaxW[dstIdx], outW);
                pingMaxH[dstIdx] = Math.max(pingMaxH[dstIdx], outH);
                pingMaxD[dstIdx] = Math.max(pingMaxD[dstIdx], layer.numOG);

                if (layer.kind === 'winograd') {
                    hasWinograd = true;
                    const bW = (outW + 1) >> 1;
                    const bH = (outH + 1) >> 1;
                    maxBW4 = Math.max(maxBW4, (bW + 3) >> 2);
                    maxBH = Math.max(maxBH, bH);
                    maxVHeight = Math.max(maxVHeight, bH * layer.numIG);
                }

                pingIdx = dstIdx;
                curW = outW;
                curH = outH;
            }
        }

        const outW = strideX * 2;
        const outH = strideY * 2;
        const needVW = hasWinograd ? maxBW4 * 4 : 0;
        const needVH = hasWinograd ? maxVHeight : 0;
        const needMW = hasWinograd ? 4 * maxBW4 : 0;
        const needMH = hasWinograd ? 16 * maxBH : 0;

        // Reuse existing GPU buffers whenever they are already large enough (high-water-mark pool).
        const cur = this.pool;
        if (cur
            && cur.capTileW >= tileW && cur.capTileH >= tileH
            && cur.capOutW >= outW && cur.capOutH >= outH
            && cur.pingCap[0].w >= pingMaxW[0] && cur.pingCap[0].h >= pingMaxH[0] && cur.pingCap[0].d >= pingMaxD[0]
            && cur.pingCap[1].w >= pingMaxW[1] && cur.pingCap[1].h >= pingMaxH[1] && cur.pingCap[1].d >= pingMaxD[1]
            && (!hasWinograd || (cur.vTex !== null && cur.vCapW >= needVW && cur.vCapH >= needVH
                && cur.mCapW >= needMW && cur.mCapH >= needMH))) {
            return { tileW, tileH, strideX, strideY, pool: cur, layerDims, cropX, cropY };
        }

        const capTileW = Math.max(cur?.capTileW ?? 0, tileW);
        const capTileH = Math.max(cur?.capTileH ?? 0, tileH);
        const capOutW = Math.max(cur?.capOutW ?? 0, outW);
        const capOutH = Math.max(cur?.capOutH ?? 0, outH);
        const pingCap: [{ w: number; h: number; d: number }, { w: number; h: number; d: number }] = [
            {
                w: Math.max(cur?.pingCap[0].w ?? 0, pingMaxW[0]),
                h: Math.max(cur?.pingCap[0].h ?? 0, pingMaxH[0]),
                d: Math.max(cur?.pingCap[0].d ?? 0, pingMaxD[0]),
            },
            {
                w: Math.max(cur?.pingCap[1].w ?? 0, pingMaxW[1]),
                h: Math.max(cur?.pingCap[1].h ?? 0, pingMaxH[1]),
                d: Math.max(cur?.pingCap[1].d ?? 0, pingMaxD[1]),
            },
        ];
        const vCapW = Math.max(cur?.vCapW ?? 0, needVW);
        const vCapH = Math.max(cur?.vCapH ?? 0, needVH);
        const mCapW = Math.max(cur?.mCapW ?? 0, needMW);
        const mCapH = Math.max(cur?.mCapH ?? 0, needMH);

        if (cur) {
            this.destroyPool(cur);
            this.pool = null;
        }

        const gl = this.gl;
        const inputTex = this.createTexture2D(gl.RGBA8, capTileW, capTileH, gl.RGBA, gl.UNSIGNED_BYTE, null);
        const ping: [PingBuffer, PingBuffer] = [
            this.createPingBuffer(pingCap[0].w, pingCap[0].h, pingCap[0].d),
            this.createPingBuffer(pingCap[1].w, pingCap[1].h, pingCap[1].d),
        ];

        let vTex: WebGLTexture | null = null;
        const vFbos: WebGLFramebuffer[] = [];
        let mTex: WebGLTexture | null = null;
        let mFbo: WebGLFramebuffer | null = null;

        if (vCapW > 0 && vCapH > 0) {
            const mrtCount = this.mrt8 ? 8 : 4;
            vTex = this.createTexture2DArray(this.featureFormat, vCapW, vCapH, 16, gl.RGBA, gl.FLOAT, null);
            const numPasses = 16 / mrtCount;
            for (let p = 0; p < numPasses; p++) {
                vFbos.push(this.createArrayLayerFbo(vTex, p * mrtCount, mrtCount));
            }
            mTex = this.createTexture2DArray(this.featureFormat, mCapW, mCapH, mrtCount, gl.RGBA, gl.FLOAT, null);
            mFbo = this.createArrayLayerFbo(mTex, 0, mrtCount);
        }

        const outTex = this.createTexture2D(gl.RGBA8, capOutW, capOutH, gl.RGBA, gl.UNSIGNED_BYTE, null);
        const outFbo = gl.createFramebuffer()!;
        gl.bindFramebuffer(gl.FRAMEBUFFER, outFbo);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, outTex, 0);
        this.assertFramebufferComplete(capOutW, capOutH);
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);

        const pool: GpuPool = {
            capTileW, capTileH, capOutW, capOutH, pingCap,
            vCapW, vCapH, mCapW, mCapH,
            inputTex, ping, vTex, vFbos, mTex, mFbo, outTex, outFbo,
        };
        this.pool = pool;
        return { tileW, tileH, strideX, strideY, pool, layerDims, cropX, cropY };
    }

    private createPingBuffer(w: number, h: number, depth: number): PingBuffer {
        const gl = this.gl;
        const paddedDepth = Math.ceil(depth / this.ogChunk) * this.ogChunk;
        const tex = this.createTexture2DArray(this.featureFormat, w, h, paddedDepth, gl.RGBA, gl.FLOAT, null);

        const fbos4: WebGLFramebuffer[] = [];
        for (let og = 0; og < depth; og += 4) {
            fbos4.push(this.createArrayLayerFbo(tex, og, Math.min(4, paddedDepth - og)));
        }

        let fbosChunk: WebGLFramebuffer[];
        if (this.ogChunk === 4) {
            fbosChunk = fbos4;
        } else {
            fbosChunk = [];
            for (let og = 0; og < depth; og += this.ogChunk) {
                fbosChunk.push(this.createArrayLayerFbo(tex, og, Math.min(this.ogChunk, paddedDepth - og)));
            }
        }
        return { tex, fbos4, fbosChunk };
    }

    private createArrayLayerFbo(tex: WebGLTexture, baseLayer: number, count: number): WebGLFramebuffer {
        const gl = this.gl;
        const fbo = gl.createFramebuffer()!;
        gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
        const buffers: number[] = [];
        for (let i = 0; i < count; i++) {
            const att = gl.COLOR_ATTACHMENT0 + i;
            gl.framebufferTextureLayer(gl.FRAMEBUFFER, att, tex, 0, baseLayer + i);
            buffers.push(att);
        }
        gl.drawBuffers(buffers);
        this.assertFramebufferComplete(baseLayer, count);
        return fbo;
    }

    private assertFramebufferComplete(a: number, b: number): void {
        const gl = this.gl;
        const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
        if (status !== gl.FRAMEBUFFER_COMPLETE) {
            throw new Error(`This GPU cannot render to framebuffer (${a}, ${b}, status ${status})`);
        }
    }

    private destroyPool(pool: GpuPool): void {
        const gl = this.gl;
        gl.deleteTexture(pool.inputTex);
        for (const p of pool.ping) {
            const seen = new Set<WebGLFramebuffer>([...p.fbos4, ...p.fbosChunk]);
            for (const fbo of seen) gl.deleteFramebuffer(fbo);
            gl.deleteTexture(p.tex);
        }
        for (const fbo of pool.vFbos) gl.deleteFramebuffer(fbo);
        if (pool.vTex) gl.deleteTexture(pool.vTex);
        if (pool.mFbo) gl.deleteFramebuffer(pool.mFbo);
        if (pool.mTex) gl.deleteTexture(pool.mTex);
        gl.deleteFramebuffer(pool.outFbo);
        gl.deleteTexture(pool.outTex);
    }

    private createTexture2D(
        internalFormat: number, w: number, h: number,
        format: number, type: number, data: ArrayBufferView | null,
    ): WebGLTexture {
        const gl = this.gl;
        const tex = gl.createTexture()!;
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texImage2D(gl.TEXTURE_2D, 0, internalFormat, w, h, 0, format, type, data);
        return tex;
    }

    private createTexture2DArray(
        internalFormat: number, w: number, h: number, depth: number,
        format: number, type: number, data: ArrayBufferView | null,
    ): WebGLTexture {
        const gl = this.gl;
        const tex = gl.createTexture()!;
        gl.bindTexture(gl.TEXTURE_2D_ARRAY, tex);
        gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texImage3D(gl.TEXTURE_2D_ARRAY, 0, internalFormat, w, h, depth, 0, format, type, data);
        return tex;
    }

    private parseModel(buffer: ArrayBuffer, url: string): Layer[] {
        const view = new DataView(buffer);
        const corrupt = () => new Error(`Model file is corrupt or incomplete: ${url}`);
        if (buffer.byteLength < 4) throw corrupt();

        // The layer count is a u16. Padding after it keeps every float aligned.
        const numLayers = view.getUint16(0, true);
        let offset = 4;
        if (numLayers === 0 || buffer.byteLength < offset + numLayers * 8) throw corrupt();

        const shapes: LayerShape[] = [];
        let floats = 0;
        for (let i = 0; i < numLayers; i++) {
            const nI = view.getUint16(offset, true);
            const nO = view.getUint16(offset + 2, true);
            const kH = view.getUint8(offset + 4);
            const kW = view.getUint8(offset + 5);
            const isDeconv = view.getUint8(offset + 6) === 1;
            offset += 8;
            if (nI === 0 || nO === 0 || kH === 0 || kW === 0) throw corrupt();
            shapes.push({ nI, nO, kH, kW, isDeconv });
            floats += nI * nO * kH * kW + nO;
        }
        if (buffer.byteLength !== offset + floats * 4) throw corrupt();

        const weights = shapes.map(s => {
            const count = s.nI * s.nO * s.kH * s.kW;
            const w = new Float32Array(buffer, offset, count);
            offset += count * 4;
            return w;
        });

        // Do not keep Float32Array views into buffer after upload so the raw file can be GC'd.
        return shapes.map((shape, i) => {
            const biases = new Float32Array(buffer, offset, shape.nO);
            offset += shape.nO * 4;

            const numIG = Math.ceil(shape.nI / 4);
            const numOG = Math.ceil(shape.nO / 4);

            let kind: LayerKind;
            let weightTex: WebGLTexture;
            if (shape.isDeconv) {
                kind = 'deconv';
                weightTex = this.buildDeconvWeightTex(shape, weights[i]);
            } else if (i === 0 && shape.nI === 3 && shape.kH === 3 && shape.kW === 3) {
                kind = 'first';
                weightTex = this.buildFirstConvWeightTex(shape, weights[i]);
            } else if (shape.kH === 3 && shape.kW === 3 && shape.nI >= 16 && shape.nI <= 128) {
                kind = 'winograd';
                weightTex = this.buildWinogradWeightTex(shape, weights[i]);
            } else {
                kind = 'direct';
                weightTex = this.buildDirectConvWeightTex(shape, weights[i]);
            }

            return {
                ...shape,
                kind,
                numIG,
                numOG,
                paddedOG: Math.ceil(numOG / this.ogChunk) * this.ogChunk,
                weightTex,
                biasTex: shape.isDeconv ? null : this.buildBiasTex(biases),
                deconvBias: shape.isDeconv ? [biases[0], biases[1], biases[2]] : null,
            };
        });
    }

    // Layer 0 (3x3, nI=3): width = 27 ((ky*3+kx)*3 + ic), height = padded numOG, RGBA = 4 output channels.
    private buildFirstConvWeightTex({ nI, nO, kH, kW }: LayerShape, weights: Float32Array): WebGLTexture {
        const numOG = Math.ceil(nO / 4);
        const texH = Math.ceil(numOG / 4) * 4;
        const texW = kH * kW * nI;
        const data = new Float32Array(texW * texH * 4);

        for (let og = 0; og < numOG; og++) {
            for (let ky = 0; ky < kH; ky++) {
                for (let kx = 0; kx < kW; kx++) {
                    for (let ic = 0; ic < nI; ic++) {
                        const texX = (ky * kW + kx) * nI + ic;
                        const texIdx = (og * texW + texX) * 4;
                        for (let oci = 0; oci < 4; oci++) {
                            const oc = og * 4 + oci;
                            if (oc >= nO) continue;
                            data[texIdx + oci] = weights[((oc * nI + ic) * kH + ky) * kW + kx];
                        }
                    }
                }
            }
        }
        const gl = this.gl;
        return this.createTexture2D(this.weightFormat, texW, texH, gl.RGBA, gl.FLOAT, data);
    }

    // Winograd F(2x2, 3x3) transformed weights U = G * g * G^T.
    // 2D texture of shape (numIG * 4, paddedOG * 16), row = uv * paddedOG + og, RGBA = 4 output channels for one ic.
    private buildWinogradWeightTex({ nI, nO, kH, kW }: LayerShape, weights: Float32Array): WebGLTexture {
        const numIG = Math.ceil(nI / 4);
        const numOG = Math.ceil(nO / 4);
        const paddedOG = Math.ceil(numOG / this.ogChunk) * this.ogChunk;
        const texW = numIG * 4;
        const sliceStride = texW * paddedOG;
        const data = new Float32Array(sliceStride * 16 * 4);
        const t = new Float32Array(12);

        for (let oc = 0; oc < nO; oc++) {
            const og = oc >> 2;
            const oci = oc & 3;
            for (let ic = 0; ic < nI; ic++) {
                const wBase = (oc * nI + ic) * kH * kW;
                const g00 = weights[wBase],     g01 = weights[wBase + 1], g02 = weights[wBase + 2];
                const g10 = weights[wBase + 3], g11 = weights[wBase + 4], g12 = weights[wBase + 5];
                const g20 = weights[wBase + 6], g21 = weights[wBase + 7], g22 = weights[wBase + 8];

                // T = G * g (4 rows x 3 cols)
                t[0] = g00; t[1] = g01; t[2] = g02;
                t[3] = 0.5 * (g00 + g10 + g20);
                t[4] = 0.5 * (g01 + g11 + g21);
                t[5] = 0.5 * (g02 + g12 + g22);
                t[6] = 0.5 * (g00 - g10 + g20);
                t[7] = 0.5 * (g01 - g11 + g21);
                t[8] = 0.5 * (g02 - g12 + g22);
                t[9] = g20; t[10] = g21; t[11] = g22;

                // U = T * G^T (4 rows x 4 cols)
                const basePos = og * texW + ic;
                for (let v = 0; v < 4; v++) {
                    const r0 = t[v * 3], r1 = t[v * 3 + 1], r2 = t[v * 3 + 2];
                    const uvBase = v * 4;
                    data[((uvBase * sliceStride) + basePos) * 4 + oci] = r0;
                    data[(((uvBase + 1) * sliceStride) + basePos) * 4 + oci] = 0.5 * (r0 + r1 + r2);
                    data[(((uvBase + 2) * sliceStride) + basePos) * 4 + oci] = 0.5 * (r0 - r1 + r2);
                    data[(((uvBase + 3) * sliceStride) + basePos) * 4 + oci] = r2;
                }
            }
        }

        const gl = this.gl;
        return this.createTexture2D(this.weightFormat, texW, paddedOG * 16, gl.RGBA, gl.FLOAT, data);
    }

    // General direct conv fallback: width = numIG * kH * kW * 4, height = padded numOG, RGBA = 4 output channels.
    private buildDirectConvWeightTex({ nI, nO, kH, kW }: LayerShape, weights: Float32Array): WebGLTexture {
        const numIG = Math.ceil(nI / 4);
        const numOG = Math.ceil(nO / 4);
        const texH = Math.ceil(numOG / 4) * 4;
        const kStride = kH * kW * 4;
        const texW = numIG * kStride;
        const data = new Float32Array(texW * texH * 4);

        for (let og = 0; og < numOG; og++) {
            for (let ig = 0; ig < numIG; ig++) {
                for (let ky = 0; ky < kH; ky++) {
                    for (let kx = 0; kx < kW; kx++) {
                        for (let ici = 0; ici < 4; ici++) {
                            const ic = ig * 4 + ici;
                            if (ic >= nI) continue;
                            const texX = ig * kStride + (ky * kW + kx) * 4 + ici;
                            const texIdx = (og * texW + texX) * 4;
                            for (let oci = 0; oci < 4; oci++) {
                                const oc = og * 4 + oci;
                                if (oc >= nO) continue;
                                data[texIdx + oci] = weights[((oc * nI + ic) * kH + ky) * kW + kx];
                            }
                        }
                    }
                }
            }
        }
        const gl = this.gl;
        return this.createTexture2D(this.weightFormat, texW, texH, gl.RGBA, gl.FLOAT, data);
    }

    // Deconv weights grouped by output parity phase = (py*2 + px) and spatial tap = (dy*2 + dx)
    // so the 4 taps of each input group sit contiguously along X.
    private buildDeconvWeightTex({ nI, nO, kH, kW }: LayerShape, weights: Float32Array): WebGLTexture {
        const numIG = Math.ceil(nI / 4);
        const texW = numIG * 4;
        const texH = nO * 4;
        const data = new Float32Array(texW * texH * 4);

        for (let oc = 0; oc < nO; oc++) {
            for (let ig = 0; ig < numIG; ig++) {
                for (let ky = 0; ky < kH; ky++) {
                    const py = ky & 1;
                    const dy = ky >> 1;
                    for (let kx = 0; kx < kW; kx++) {
                        const px = kx & 1;
                        const dx = kx >> 1;
                        const phase = (py << 1) | px;
                        const tap = (dy << 1) | dx;
                        const texX = ig * 4 + tap;
                        const texY = oc * 4 + phase;
                        const texIdx = (texY * texW + texX) * 4;
                        for (let ici = 0; ici < 4; ici++) {
                            const ic = ig * 4 + ici;
                            if (ic >= nI) continue;
                            data[texIdx + ici] = weights[((ic * nO + oc) * kH + ky) * kW + kx];
                        }
                    }
                }
            }
        }

        const gl = this.gl;
        return this.createTexture2D(this.weightFormat, texW, texH, gl.RGBA, gl.FLOAT, data);
    }

    private buildBiasTex(biases: Float32Array): WebGLTexture {
        const numOG = Math.ceil(biases.length / 4);
        const paddedOG = Math.ceil(numOG / this.ogChunk) * this.ogChunk;
        const data = new Float32Array(paddedOG * 4);
        data.set(biases);
        const gl = this.gl;
        return this.createTexture2D(gl.RGBA32F, paddedOG, 1, gl.RGBA, gl.FLOAT, data);
    }

    private createProgram(
        vert: string,
        frag: string,
        uniformNames: string[],
        samplerUnits: Record<string, number>,
    ): Program {
        const gl = this.gl;
        const compile = (type: number, source: string, label: string) => {
            const shader = gl.createShader(type)!;
            gl.shaderSource(shader, source);
            gl.compileShader(shader);
            if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS))
                throw new Error(`${label} shader: ${gl.getShaderInfoLog(shader)}`);
            return shader;
        };
        const vs = compile(gl.VERTEX_SHADER, vert, 'Vertex');
        const fs = compile(gl.FRAGMENT_SHADER, frag, 'Fragment');

        const handle = gl.createProgram()!;
        gl.attachShader(handle, vs);
        gl.attachShader(handle, fs);
        gl.linkProgram(handle);
        if (!gl.getProgramParameter(handle, gl.LINK_STATUS))
            throw new Error('Link: ' + gl.getProgramInfoLog(handle));
        gl.deleteShader(vs);
        gl.deleteShader(fs);

        const uniforms: Program['uniforms'] = {};
        for (const name of uniformNames) uniforms[name] = gl.getUniformLocation(handle, name);

        gl.useProgram(handle);
        for (const [name, unit] of Object.entries(samplerUnits)) {
            if (uniforms[name]) gl.uniform1i(uniforms[name], unit);
        }
        return { handle, uniforms };
    }
}

// Source index for each padded position. The image is mirrored past its edges.
function mirrorTable(length: number, size: number): Int32Array {
    const table = new Int32Array(length);
    for (let i = 0; i < length; i++) {
        let x = i - BORDER;
        while (size > 1 && (x < 0 || x >= size)) {
            if (x < 0) x = -x - 1;
            if (x >= size) x = 2 * size - x - 1;
        }
        table[i] = size > 1 ? x : 0;
    }
    return table;
}
