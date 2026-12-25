import { imageUrl } from '@/data/images';
import { getSettings } from '@/data/settings';
import { Engine, type Size } from '@/engine/engine';
import type { Project } from '@/format/project';
import { hasMemory, stepsPerFrame, type MovieFormat } from './formats';
import { createMovie } from './movie';

export interface Clip {
    format: MovieFormat;
    size: Size;
    /** Frames per second. */
    rate: number;
    /** In seconds. */
    duration: number;
}

type Progress = (share: number) => void;

function makeCanvas({ width, height }: Size) {
    return Object.assign(document.createElement('canvas'), { width, height });
}

const picture = (canvas: HTMLCanvasElement) =>
    new Promise<Blob>((resolve, reject) => canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error('This picture is too big for this browser'))), 'image/png'));

/** Lets the page breathe. Unlike a timer, it does not slow down in a hidden tab. */
const breathe = () =>
    new Promise<void>((resolve) => {
        const { port1, port2 } = new MessageChannel();
        port1.onmessage = () => {
            port1.close();
            resolve();
        };
        port2.postMessage(null);
    });

/** A copy of the shader, apart from the one in the page, that draws the moments that it is asked for. */
async function studio<T>(project: Project, source: Engine, size: Size, signal: AbortSignal, work: (copy: Copy) => Promise<T>): Promise<T> {
    let lost: string | null = null;
    const canvas = document.createElement('canvas');
    const engine = await Engine.create(canvas, project.language, { onLost: (reason) => (lost = reason) }, { textureUrl: imageUrl, samples: getSettings().antialiasing, size });
    const glance = makeCanvas({ width: 1, height: 1 }).getContext('2d', { willReadFrequently: true })!;
    const check = () => {
        signal.throwIfAborted();
        if (lost) throw new Error(lost);
    };
    try {
        engine.follow(source);
        const [problem] = await engine.setProject(project);
        check();
        if (problem) throw new Error(problem.message);
        const remembers = hasMemory(project);
        return await work({
            canvas,
            engine,
            check,
            async goTo(frame, rate, onStep) {
                // Without memory, nothing before this matters
                for (let i = remembers ? 0 : frame; i < frame; i++) {
                    check();
                    engine.drawAt(i / rate, 1 / rate, i);
                    // Reading a pixel waits for the graphics card, or it would get everything at once
                    if (i % 8 === 0) {
                        glance.drawImage(canvas, 0, 0, 1, 1);
                        glance.getImageData(0, 0, 1, 1);
                        onStep?.(i);
                        await breathe();
                    }
                }
            },
            steps: (rate) => (remembers ? stepsPerFrame(rate) : 1)
        });
    } finally {
        engine.dispose();
    }
}

interface Copy {
    canvas: HTMLCanvasElement;
    engine: Engine;
    /** Throws if it was cancelled, or lost. */
    check: () => void;
    /** Gets ready to draw a frame, going through all the ones before if they matter. */
    goTo: (frame: number, rate: number, onStep?: (frame: number) => void) => Promise<void>;
    /** How many times to move for each frame of the file. */
    steps: (rate: number) => number;
}

/** What the canvas shows right now, exactly. */
export function takePicture(source: Engine): Promise<Blob> {
    const canvas = makeCanvas(source.size);
    source.snapshot(canvas);
    return picture(canvas);
}

/** This same moment, drawn again with another size. */
export function drawPicture(project: Project, source: Engine, size: Size, signal: AbortSignal, onProgress: Progress): Promise<Blob> {
    const rate = 60;
    const last = Math.round(source.moment * rate);
    return studio(project, source, size, signal, async ({ engine, goTo }) => {
        await goTo(last, rate, (frame) => onProgress(frame / last));
        engine.drawAt(last / rate, 1 / rate, last);
        const canvas = makeCanvas(size);
        engine.snapshot(canvas);
        return picture(canvas);
    });
}

/** Draws every frame at its exact moment, however long each one takes. */
export function drawClip(project: Project, source: Engine, { format, size, rate, duration }: Clip, from: number, signal: AbortSignal, onProgress: Progress): Promise<Blob> {
    return studio(project, source, size, signal, async ({ canvas, engine, check, goTo, steps }) => {
        const each = steps(rate);
        const pace = rate * each;
        const first = Math.round(from * rate) * each;
        const count = Math.max(1, Math.round(duration * rate));
        const all = first + count * each;
        await goTo(first, pace, (frame) => onProgress(frame / all));

        // A GIF reads the pixels, and only a 2D canvas gives them
        const flat = format === 'gif' ? makeCanvas(size) : canvas;
        const movie = await createMovie(format, flat, rate);
        try {
            for (let i = 0; i < count; i++) {
                check();
                for (let step = 0; step < each; step++) {
                    const frame = first + i * each + step;
                    engine.drawAt(frame / pace, 1 / pace, frame);
                    if (step > 0) continue;
                    if (flat !== canvas) engine.snapshot(flat);
                    await movie.add(i / rate, 1 / rate);
                }
                onProgress((first + (i + 1) * each) / all);
                await breathe();
            }
            check();
            return await movie.finish(count / rate);
        } catch (error) {
            movie.cancel();
            throw error;
        }
    });
}

/** Records what the canvas shows while it runs, until `stop` or the end. */
export async function recordClip(source: Engine, { format, size, rate, duration }: Clip, stop: AbortSignal, cancel: AbortSignal, onProgress: Progress): Promise<Blob> {
    const canvas = makeCanvas(size);
    const sound = format === 'gif' ? null : source.inputs.listen();
    let unwatch = () => {};
    try {
        source.snapshot(canvas);
        const movie = await createMovie(format, canvas, rate, sound?.track);
        try {
            cancel.throwIfAborted();
            const end = await new Promise<number>((resolve, reject) => {
                const start = performance.now();
                const now = () => (performance.now() - start) / 1000;
                let next = 0;
                let behind = 0;
                unwatch = source.watch(() => {
                    const slot = Math.floor(now() * rate);
                    // Better to skip a frame than to slow down what is being recorded
                    if (slot < next || slot >= duration * rate || behind > 3) return;
                    next = slot + 1;
                    source.snapshot(canvas);
                    behind++;
                    movie.add(slot / rate, 1 / rate).then(() => behind--, reject);
                });
                const timer = setInterval(() => {
                    onProgress(Math.min(1, now() / duration));
                    if (now() >= duration) finish();
                }, 50);
                const finish = () => {
                    clearInterval(timer);
                    resolve(Math.min(duration, now()));
                };
                stop.addEventListener('abort', finish, { once: true });
                cancel.addEventListener('abort', () => {
                    clearInterval(timer);
                    reject(cancel.reason as Error);
                }, { once: true });
            });
            unwatch();
            return await movie.finish(end);
        } catch (error) {
            movie.cancel();
            throw error;
        }
    } finally {
        unwatch();
        sound?.stop();
    }
}
