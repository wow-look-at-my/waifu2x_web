// alpha.ts holds bleedColour.

const DX = new Int8Array([-1, 0, 1, -1, 1, -1, 0, 1]);
const DY = new Int8Array([-1, -1, -1, 0, 0, 1, 1, 1]);

// Gives each fully transparent pixel near a visible one the mean colour of its
// visible neighbours. Without this, the network pulls black into the edges.
export function bleedColour(data: Uint8ClampedArray, w: number, h: number, rounds: number): void {
    const n = w * h;
    if (n === 0 || rounds <= 0) return;

    const EMPTY = 0, FILLED = 1, QUEUED = 2;
    const state = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
        if (data[(i << 2) + 3] !== 0) state[i] = FILLED;
    }

    let frontier = new Int32Array(n);
    let next = new Int32Array(n);
    let frontierLen = 0;

    for (let y = 0, p = 0; y < h; y++) {
        for (let x = 0; x < w; x++, p++) {
            if (state[p] !== FILLED) continue;
            for (let k = 0; k < 8; k++) {
                const nx = x + DX[k];
                const ny = y + DY[k];
                if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
                const q = ny * w + nx;
                if (state[q] === EMPTY) {
                    state[q] = QUEUED;
                    frontier[frontierLen++] = q;
                }
            }
        }
    }

    if (frontierLen === 0) return;

    let colours = new Uint8Array(frontierLen * 3);

    for (let round = 0; round < rounds && frontierLen > 0; round++) {
        if (colours.length < frontierLen * 3) {
            colours = new Uint8Array(frontierLen * 3);
        }

        for (let i = 0; i < frontierLen; i++) {
            const p = frontier[i];
            const x = p % w;
            const y = (p - x) / w;
            let r = 0, g = 0, b = 0, count = 0;
            for (let k = 0; k < 8; k++) {
                const nx = x + DX[k];
                const ny = y + DY[k];
                if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
                const q = ny * w + nx;
                if (state[q] !== FILLED) continue;
                const qi = q << 2;
                r += data[qi];
                g += data[qi + 1];
                b += data[qi + 2];
                count++;
            }
            const ci = i * 3;
            colours[ci] = (r / count) | 0;
            colours[ci + 1] = (g / count) | 0;
            colours[ci + 2] = (b / count) | 0;
        }

        // State changes only after every mean is taken, so one round reads one ring.
        for (let i = 0; i < frontierLen; i++) {
            const p = frontier[i];
            const pi = p << 2;
            const ci = i * 3;
            data[pi] = colours[ci];
            data[pi + 1] = colours[ci + 1];
            data[pi + 2] = colours[ci + 2];
            state[p] = FILLED;
        }

        if (round + 1 >= rounds) break;

        let nextLen = 0;
        for (let i = 0; i < frontierLen; i++) {
            const p = frontier[i];
            const x = p % w;
            const y = (p - x) / w;
            for (let k = 0; k < 8; k++) {
                const nx = x + DX[k];
                const ny = y + DY[k];
                if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
                const q = ny * w + nx;
                if (state[q] === EMPTY) {
                    state[q] = QUEUED;
                    next[nextLen++] = q;
                }
            }
        }

        const tmp = frontier;
        frontier = next;
        next = tmp;
        frontierLen = nextLen;
    }
}
