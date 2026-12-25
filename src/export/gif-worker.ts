import { applyPalette, GIFEncoder, quantize } from 'gifenc';
import { dither } from './dither';

export type GifRequest = { time: number; width: number; height: number; pixels: ArrayBuffer } | { end: number };
/** The file, or null after each picture. */
export type GifAnswer = ArrayBuffer | null;

const gif = GIFEncoder();
/** Each picture waits for the next one, which says how long it lasts. */
let last: { time: number; write: (delay: number) => void } | null = null;
/** Hundredths of a second written so far: rounding the total, and not each one, keeps it exact. */
let written = 0;

function writeLast(until: number) {
    if (!last) return;
    const delay = Math.max(2, Math.round(until * 100) - written);
    written += delay;
    last.write(delay * 10);
    last = null;
}

self.onmessage = ({ data }: MessageEvent<GifRequest>) => {
    const answer = (value: GifAnswer, transfer: Transferable[] = []) => self.postMessage(value, { transfer });
    if ('end' in data) {
        writeLast(data.end);
        gif.finish();
        const { buffer } = gif.bytes();
        return answer(buffer, [buffer]);
    }
    const { time, width, height } = data;
    writeLast(time);
    const pixels = new Uint8ClampedArray(data.pixels);
    const palette = quantize(pixels, 256, { format: 'rgb565' });
    dither(pixels, width);
    const picture = applyPalette(pixels, palette, 'rgb565');
    last = { time, write: (delay) => gif.writeFrame(picture, width, height, { palette, delay }) };
    answer(null);
};
