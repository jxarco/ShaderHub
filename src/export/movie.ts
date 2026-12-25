import type { Size } from '@/engine/engine';
import { FORMATS, type MovieFormat } from './formats';
import type { GifAnswer, GifRequest } from './gif-worker';

/** Takes the pictures of a canvas, one by one, and gives a file. */
export interface Movie {
    /** Takes the canvas before it returns. Wait for it to go at the pace of the encoder. Times are in seconds. */
    add(time: number, duration: number): Promise<void>;
    finish(end: number): Promise<Blob>;
    cancel(): void;
}

/** How many pictures of a GIF can wait. */
const GIF_QUEUE = 4;

export function createMovie(format: MovieFormat, canvas: HTMLCanvasElement, rate: number, sound?: MediaStreamAudioTrack): Promise<Movie> {
    return format === 'gif' ? Promise.resolve(createGif(canvas)) : createVideo(format, canvas, rate, sound);
}

async function createVideo(format: 'mp4' | 'webm', canvas: HTMLCanvasElement, rate: number, sound?: MediaStreamAudioTrack): Promise<Movie> {
    const { BufferTarget, CanvasSource, getFirstEncodableAudioCodec, getFirstEncodableVideoCodec, MediaStreamAudioTrackSource, Mp4OutputFormat, Output, Quality, WebMOutputFormat } = await import('mediabunny');
    const quality = new Quality('very-high');
    const { width, height } = canvas;
    const codec = await getFirstEncodableVideoCodec(format === 'mp4' ? ['avc', 'hevc'] : ['vp9', 'vp8', 'av1'], { width, height, quality, frameRate: rate });
    if (!codec) throw new Error(`This browser cannot make ${format === 'mp4' ? 'an' : 'a'} ${FORMATS[format]} of ${width} × ${height}. Try another format, or a smaller size.`);

    const output = new Output({ format: format === 'mp4' ? new Mp4OutputFormat() : new WebMOutputFormat(), target: new BufferTarget() });
    const source = new CanvasSource(canvas, { codec, quality });
    output.addVideoTrack(source, { frameRate: rate });
    if (sound) {
        const soundCodec = await getFirstEncodableAudioCodec(format === 'mp4' ? ['aac', 'opus'] : ['opus', 'vorbis']);
        if (soundCodec) output.addAudioTrack(new MediaStreamAudioTrackSource(sound, { codec: soundCodec, quality: new Quality('high') }));
    }
    await output.start();
    return {
        add: (time, duration) => source.add(time, duration),
        async finish() {
            await output.finalize();
            return new Blob([output.target.buffer!], { type: format === 'mp4' ? 'video/mp4' : 'video/webm' });
        },
        cancel: () => void output.cancel()
    };
}

/** In a worker, because choosing the 256 colors of each picture takes a while. */
function createGif(canvas: HTMLCanvasElement): Movie {
    const { width, height }: Size = canvas;
    const context = canvas.getContext('2d', { willReadFrequently: true })!;
    const worker = new Worker(new URL('./gif-worker.ts', import.meta.url), { type: 'module' });
    const send = (request: GifRequest, transfer: Transferable[] = []) => worker.postMessage(request, transfer);

    let waiting = 0;
    let failure: Error | null = null;
    let wake = () => {};
    let done: (file: Blob) => void;
    const file = new Promise<Blob>((resolve) => (done = resolve));
    worker.onmessage = ({ data }: MessageEvent<GifAnswer>) => {
        if (data) done(new Blob([data], { type: 'image/gif' }));
        else waiting--;
        wake();
    };
    worker.onerror = ({ message }) => {
        failure = new Error(message || 'The GIF could not be made');
        wake();
    };
    const until = async (ready: () => boolean) => {
        while (!ready() && !failure) await new Promise<void>((resolve) => (wake = resolve));
        if (failure) throw failure;
    };

    return {
        async add(time) {
            const { data } = context.getImageData(0, 0, width, height);
            waiting++;
            send({ time, width, height, pixels: data.buffer }, [data.buffer]);
            await until(() => waiting < GIF_QUEUE);
        },
        async finish(end) {
            send({ end });
            await until(() => waiting === 0);
            const result = await file;
            worker.terminate();
            return result;
        },
        cancel: () => worker.terminate()
    };
}
