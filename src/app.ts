// app.ts holds offer.

import { CancelledError, EngineClient } from './client';
import type { ProcessResult, ProgressStage, TimingData } from './protocol';

const MODELS: Record<string, string> = {
    'none': 'models/scale2x.bin',
    '1': 'models/noise1-scale2x.bin',
    '2': 'models/noise2-scale2x.bin',
    '3': 'models/noise3-scale2x.bin',
};

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

const dropZone = $<HTMLDivElement>('drop-zone');
const fileInput = $<HTMLInputElement>('file-input');
const noiseSelect = $<HTMLSelectElement>('noise-level');
const processBtn = $<HTMLButtonElement>('process-btn');
const upscale4xBtn = $<HTMLButtonElement>('upscale-4x-btn');
const cancelBtn = $<HTMLButtonElement>('cancel-btn');
const downloadBtn = $<HTMLButtonElement>('download-btn');
const copyBtn = $<HTMLButtonElement>('copy-btn');
const progressBar = $<HTMLDivElement>('progress-fill');
const progressSection = $<HTMLDivElement>('progress-section');
const statusText = $<HTMLDivElement>('status-text');
const previewSection = $<HTMLDivElement>('preview-section');
const beforeLabel = $<HTMLDivElement>('before-label');
const afterLabel = $<HTMLDivElement>('after-label');
const beforeImg = $<HTMLImageElement>('before-img');
const afterImg = $<HTMLImageElement>('after-img');
const magnifier = $<HTMLDivElement>('magnifier');
const magOriginal = $<HTMLDivElement>('mag-original');
const magUpscaled = $<HTMLDivElement>('mag-upscaled');
const magUpscaledTag = $<HTMLSpanElement>('mag-upscaled-tag');
const modelProgress = $<HTMLDivElement>('model-progress-fill');
const initSection = $<HTMLDivElement>('init-section');
const controlsSection = $<HTMLDivElement>('controls-section');
const dimInfo = $<HTMLSpanElement>('dim-info');
const timingSection = $<HTMLDivElement>('timing-section');

const baseUrl = new URL('.', location.href).href;
const engine = new EngineClient('js/worker.js');
const canCopy = typeof ClipboardItem !== 'undefined' && !!navigator.clipboard?.write;

interface Source {
    img: HTMLImageElement;
    url: string;
    name: string;
}

let source: Source | null = null;
let result: { blob: Blob; url: string; name: string; scale: 2 | 4 } | null = null;
let ready = false;
let loadingModel = false;
let busy = false;
let jobSeq = 0;
let decodeSeq = 0;
let modelSeq = 0;
let copyResetTimer: number | undefined;

const modelUrl = () => new URL(MODELS[noiseSelect.value], baseUrl).href;

function refresh() {
    const canProcess = !!source && ready && !busy && !loadingModel;
    processBtn.disabled = !canProcess;
    upscale4xBtn.disabled = !canProcess;
    cancelBtn.hidden = !busy;
    noiseSelect.disabled = busy;
    progressSection.hidden = !busy;
}

function onProgress(stage: ProgressStage, ratio: number) {
    const pct = `${Math.round(ratio * 100)}%`;
    if (stage === 'model') {
        if (busy) {
            progressBar.style.width = pct;
            statusText.textContent = `Loading model... ${pct}`;
        } else {
            modelProgress.style.width = pct;
        }
    } else {
        progressBar.style.width = pct;
        statusText.textContent = `Upscaling... ${pct}`;
    }
}

async function loadModel(): Promise<boolean> {
    const seq = ++modelSeq;
    loadingModel = true;
    initSection.hidden = false;
    modelProgress.style.width = '0%';
    statusText.textContent = 'Loading model...';
    refresh();
    try {
        await engine.loadModel(modelUrl(), onProgress);
        if (seq !== modelSeq) return false;
        ready = true;
        return true;
    } catch (e) {
        if (seq === modelSeq && !(e instanceof CancelledError)) {
            ready = false;
            statusText.textContent = `Error: ${(e as Error).message}`;
        }
        return false;
    } finally {
        if (seq === modelSeq) {
            loadingModel = false;
            initSection.hidden = true;
            refresh();
        }
    }
}

async function boot() {
    if (!await loadModel()) return;
    controlsSection.hidden = false;
    statusText.textContent = source
        ? `Loaded ${source.name}. Ready to upscale.`
        : 'Ready. Drop, paste or select an image.';
    refresh();
}

function clearResult() {
    if (result) URL.revokeObjectURL(result.url);
    result = null;
    afterImg.removeAttribute('src');
    magUpscaled.style.backgroundImage = 'none';
    previewSection.hidden = true;
    magnifier.classList.add('is-hidden');
    downloadBtn.hidden = true;
    copyBtn.hidden = true;
    timingSection.hidden = true;
    if (source) {
        const w = source.img.naturalWidth;
        const h = source.img.naturalHeight;
        dimInfo.textContent = `${w} x ${h} -> ${w * 2} x ${h * 2}`;
    }
}

function showResult(res: ProcessResult, sourceName: string, scale: 2 | 4) {
    const suffix = scale === 4 ? '_waifu2x_4x.png' : '_waifu2x.png';
    result = {
        blob: res.blob,
        url: URL.createObjectURL(res.blob),
        name: `${sourceName.replace(/\.[^.]+$/, '')}${suffix}`,
        scale,
    };
    afterImg.src = result.url;
    magUpscaled.style.backgroundImage = `url("${result.url}")`;
    magUpscaledTag.textContent = `Upscaled ${scale}x`;
    if (source) {
        const w = source.img.naturalWidth;
        const h = source.img.naturalHeight;
        dimInfo.textContent = `${w} x ${h} -> ${res.width} x ${res.height}`;
        beforeLabel.textContent = `Original (${w} × ${h})`;
    }
    afterLabel.textContent = `Upscaled ${scale}x (${res.width} × ${res.height})`;
    previewSection.hidden = false;
    downloadBtn.hidden = false;
    copyBtn.hidden = !canCopy;
    timingSection.textContent = formatTiming(res.timing);
    timingSection.hidden = false;
    statusText.textContent = `Done in ${(res.timing.totalMs / 1000).toFixed(1)}s.`;
}

function cancel() {
    if (!busy) return;
    jobSeq++;
    busy = false;
    engine.restart();
    refresh();
}

function setSource(file: File, verb: string) {
    const seq = ++decodeSeq;
    const url = URL.createObjectURL(file);
    const name = file.name || 'image.png';
    const img = new Image();
    img.onload = () => {
        if (seq !== decodeSeq) {
            URL.revokeObjectURL(url);
            return;
        }
        cancel();
        if (source) URL.revokeObjectURL(source.url);
        source = { img, url, name };
        clearResult();
        beforeImg.src = url;
        magOriginal.style.backgroundImage = `url("${url}")`;
        const w = img.naturalWidth;
        const h = img.naturalHeight;
        beforeLabel.textContent = `Original (${w} × ${h})`;
        dimInfo.textContent = `${w} x ${h} -> ${w * 2} x ${h * 2}`;
        statusText.textContent = ready ? `${verb} ${name}. Ready to upscale.` : `${verb} ${name}.`;
        refresh();
    };
    img.onerror = () => {
        URL.revokeObjectURL(url);
        if (seq === decodeSeq) statusText.textContent = `Could not read ${name} as an image.`;
    };
    img.src = url;
}

// Takes the first image of a paste or a drop. Reports why when there is none.
function offer(transfer: DataTransfer | null, verb: string, emptyMessage: string): boolean {
    const files = [...(transfer?.files ?? [])];
    const file = files.find(f => f.type.startsWith('image/'));
    if (!file) {
        statusText.textContent = files.length ? `${files[0].name} is not an image.` : emptyMessage;
        return false;
    }
    setSource(file, verb);
    return true;
}

// The worker runs 4x as two consecutive 2x passes in memory without intermediate PNG encode/decode.
async function upscale(scale: 2 | 4) {
    if (!source || !ready || busy || loadingModel) return;
    const current = source;
    const job = ++jobSeq;

    busy = true;
    clearResult();
    progressBar.style.width = '0%';
    statusText.textContent = `Upscaling ${scale}x...`;
    refresh();

    try {
        const bitmap = await createImageBitmap(current.img);
        if (job !== jobSeq) {
            bitmap.close();
            throw new CancelledError();
        }
        const done = await engine.process(bitmap, modelUrl(), scale, onProgress);
        if (job !== jobSeq) throw new CancelledError();
        showResult(done, current.name, scale);
    } catch (e) {
        // The code that cancelled the job has already set the status.
        if (!(e instanceof CancelledError)) statusText.textContent = `Error: ${(e as Error).message}`;
    }

    // A new job can start before the rejection of a cancelled one arrives here.
    if (job !== jobSeq) return;
    busy = false;
    refresh();
}

document.addEventListener('paste', e => {
    if (offer(e.clipboardData, 'Pasted', 'The clipboard holds no image.')) e.preventDefault();
});

dropZone.addEventListener('click', () => fileInput.click());
dropZone.addEventListener('keydown', e => {
    if (e.key !== 'Enter' && e.key !== ' ') return;
    e.preventDefault();
    fileInput.click();
});
fileInput.addEventListener('change', () => {
    const file = fileInput.files?.[0];
    // An empty value lets the same file be selected again.
    fileInput.value = '';
    if (file) setSource(file, 'Loaded');
});

window.addEventListener('dragover', e => {
    e.preventDefault();
    dropZone.classList.add('dragover');
});
window.addEventListener('dragleave', e => {
    if (!e.relatedTarget) dropZone.classList.remove('dragover');
});
window.addEventListener('drop', e => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    offer(e.dataTransfer, 'Loaded', 'Drop an image file.');
});

noiseSelect.addEventListener('change', async () => {
    if (await loadModel()) {
        statusText.textContent = source
            ? `Model loaded. Ready to upscale ${source.name}.`
            : 'Model loaded.';
    }
});
processBtn.addEventListener('click', () => upscale(2));
upscale4xBtn.addEventListener('click', () => upscale(4));
cancelBtn.addEventListener('click', () => {
    cancel();
    statusText.textContent = 'Cancelled.';
});

downloadBtn.addEventListener('click', () => {
    if (!result) return;
    const a = document.createElement('a');
    a.href = result.url;
    a.download = result.name;
    a.click();
});

copyBtn.addEventListener('click', async () => {
    if (!result) return;
    try {
        await navigator.clipboard.write([new ClipboardItem({ 'image/png': result.blob })]);
        statusText.textContent = 'Copied the result to the clipboard.';
        copyBtn.textContent = 'Copied!';
        clearTimeout(copyResetTimer);
        copyResetTimer = window.setTimeout(() => { copyBtn.textContent = 'Copy to clipboard'; }, 1500);
    } catch (e) {
        statusText.textContent = `Copy failed: ${(e as Error).message}`;
    }
});

// Side-by-side magnifier: both panes render at the same physical scale relative to the
// original image so 1 original pixel aligns 1:1 with the corresponding 2x2 or 4x4 upscaled block.
const MAG_HALF = 200;
const MAG_W = MAG_HALF * 2;
const MAG_H = MAG_HALF;
const MAG_ZOOMS = [4, 8, 12, 16];
let magZoomIdx = 1; // 8x relative to original (4x on 2x result, 2x on 4x result)
let lastMagEvent: MouseEvent | null = null;

function setMagPane(pane: HTMLDivElement, bgW: number, bgH: number, rx: number, ry: number) {
    const bgX = -(rx * bgW - MAG_HALF / 2);
    const bgY = -(ry * bgH - MAG_H / 2);
    pane.style.backgroundSize = `${bgW}px ${bgH}px`;
    pane.style.backgroundPosition = `${bgX}px ${bgY}px`;
}

function updateMagnifier(img: HTMLImageElement, clientX: number, clientY: number) {
    if (!source || !result) return;
    const rect = img.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const rx = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    const ry = Math.max(0, Math.min(1, (clientY - rect.top) / rect.height));
    const zoom = MAG_ZOOMS[magZoomIdx];
    const bgW = source.img.naturalWidth * zoom;
    const bgH = source.img.naturalHeight * zoom;

    setMagPane(magOriginal, bgW, bgH, rx, ry);
    setMagPane(magUpscaled, bgW, bgH, rx, ry);

    let left = clientX + 20;
    if (left + MAG_W > window.innerWidth - 4) left = clientX - MAG_W - 20;
    left = Math.max(4, left);
    const top = Math.max(4, Math.min(clientY - MAG_H / 2, window.innerHeight - MAG_H - 4));

    magnifier.style.left = `${left}px`;
    magnifier.style.top = `${top}px`;
    magnifier.classList.remove('is-hidden');
}

function onMagMove(e: MouseEvent) {
    lastMagEvent = e;
    updateMagnifier(e.currentTarget as HTMLImageElement, e.clientX, e.clientY);
}

function onMagWheel(e: WheelEvent) {
    if (!source || !result) return;
    e.preventDefault();
    const delta = e.deltaY < 0 ? 1 : -1;
    magZoomIdx = Math.max(0, Math.min(MAG_ZOOMS.length - 1, magZoomIdx + delta));
    updateMagnifier(e.currentTarget as HTMLImageElement, e.clientX, e.clientY);
}

function onMagLeave() {
    lastMagEvent = null;
    magnifier.classList.add('is-hidden');
}

beforeImg.addEventListener('mousemove', onMagMove);
beforeImg.addEventListener('wheel', onMagWheel, { passive: false });
beforeImg.addEventListener('mouseleave', onMagLeave);
afterImg.addEventListener('mousemove', onMagMove);
afterImg.addEventListener('wheel', onMagWheel, { passive: false });
afterImg.addEventListener('mouseleave', onMagLeave);
window.addEventListener('scroll', () => {
    if (lastMagEvent) onMagLeave();
}, { passive: true });
window.addEventListener('blur', onMagLeave);

function formatTiming(t: TimingData): string {
    const total = t.totalMs;
    const pct = (ms: number) => (total > 0 ? (ms / total * 100).toFixed(0) : '0').padStart(3) + '%';
    const fmt = (label: string, ms: number) => {
        const val = ms.toFixed(1) + ' ms';
        return label.padEnd(16) + val.padStart(10) + '  ' + pct(ms);
    };
    const lines = [
        `Timing breakdown (${t.tileCount} tile${t.tileCount !== 1 ? 's' : ''})`,
        fmt('Prepare:', t.prepareMs),
        fmt('Tile extract:', t.tileExtractMs),
        fmt('Upload:', t.uploadMs),
    ];
    if (t.hasGpuTimers) {
        for (let i = 0; i < t.convLayerMs.length; i++) {
            lines.push(fmt(`Conv L${i}:`, t.convLayerMs[i]));
        }
        lines.push(fmt('Deconv:', t.deconvMs));
        lines.push(fmt('Readback:', t.readbackMs));
    } else {
        lines.push(fmt('GPU + Readback:', t.gpuMs));
    }
    lines.push(fmt('Encode PNG:', t.encodeMs));
    lines.push(fmt('Total:', t.totalMs));
    return lines.join('\n');
}

boot();
