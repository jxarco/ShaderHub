import type { CubemapChannel, TextureChannel } from '@/format/project';
import { readCubemap } from './cubemap';
import type { ResolvedPass } from './declared';
import type { Diagnostic } from './types';

async function download(url: string): Promise<Response> {
    // An address in a shader can be of anybody: tell them as little as possible
    const response = await fetch(url, { credentials: 'omit', referrerPolicy: 'no-referrer' }).catch(() => {
        throw new Error('its site does not allow it, or does not answer');
    });
    if (!response.ok) throw new Error(response.status === 404 ? 'there is nothing at that address' : `its page answered ${response.status}`);
    return response;
}

/** The first row is the bottom of the image, like in pass textures. */
async function loadImage(url: string): Promise<ImageBitmap> {
    const response = await download(url);
    return createImageBitmap(await response.blob(), { imageOrientation: 'flipY', premultiplyAlpha: 'none', colorSpaceConversion: 'none' }).catch(() => {
        throw new Error('that address is not an image');
    });
}

export const isRemote = (asset: string) => /^https?:/i.test(asset);
/** Someone writing an address goes through many that are not finished. */
const WRITING_PAUSE = 500;

/** Where an image is. Some of them have to be looked for first. */
export type TextureUrl = (asset: string) => string | Promise<string>;

/** What the code calls a channel, and where it says so. */
export function channelName(pass: ResolvedPass, i: number): { passId: string; line: number; column: number; name: string } {
    const { passId = pass.id, line = 1, name = `iChannel${i}` } = pass.origins?.[i] ?? {};
    return { passId, line, column: 1, name };
}

type Picture = TextureChannel | CubemapChannel;
const keyOf = (picture: Picture) => `${picture.kind} ${picture.kind === 'texture' ? (picture.linear ? 'linear' : 'plain') : picture.flipped ? 'flipped' : 'plain'} ${picture.asset}`;

interface Uploads<T> {
    image: (bitmap: ImageBitmap, linear: boolean) => T;
    /** Six faces of the same size. */
    cubemap: (faces: ImageBitmap[]) => T;
}

/** The images that the channels of a project read. Each one is loaded once per engine. */
export class TextureLibrary<T> {
    private readonly ready = new Map<string, T>();
    /** What went wrong with each one, or null. */
    private readonly loading = new Map<string, Promise<string | null>>();
    private wanted = new Set<string>();
    private closed = false;

    constructor(
        private readonly urlOf: TextureUrl,
        private readonly uploads: Uploads<T>
    ) {}

    get(picture: Picture): T | undefined {
        return this.ready.get(keyOf(picture));
    }

    /** Waits for every image. The ones that fail are reported on the pass that uses them, and read as empty. */
    async load(passes: ResolvedPass[]): Promise<Diagnostic[]> {
        const uses = passes.flatMap((pass) => pass.channels.flatMap((channel, i) => (channel?.kind === 'texture' || channel?.kind === 'cubemap' ? [{ pass, channel, i }] : [])));
        const first = !this.wanted.size;
        this.wanted = new Set(uses.map(({ channel }) => keyOf(channel)));
        const results = await Promise.all(uses.map(({ channel }) => this.request(channel, first)));
        return uses.flatMap(({ pass, i }, use) => {
            const problem = results[use];
            if (!problem) return [];
            const { name, ...place } = channelName(pass, i);
            return [{ ...place, message: `The image in ${name} could not be loaded: ${problem}` }];
        });
    }

    private request(picture: Picture, now: boolean): Promise<string | null> {
        const key = keyOf(picture);
        let request = this.loading.get(key);
        if (!request) {
            const ready = !now && isRemote(picture.asset) ? new Promise((resolve) => setTimeout(resolve, WRITING_PAUSE)) : Promise.resolve();
            request = ready
                .then(() => {
                    if (this.wanted.has(key)) return this.fetch(picture);
                    // Not finished, so it can be asked again
                    this.loading.delete(key);
                    return null;
                })
                .then(
                    (texture) => {
                        if (texture !== null) this.ready.set(key, texture);
                        return null;
                    },
                    (error: unknown) => (error instanceof Error ? error.message : String(error))
                );
            this.loading.set(key, request);
        }
        return request;
    }

    private async fetch(picture: Picture): Promise<T | null> {
        const url = await this.urlOf(picture.asset);
        const bitmaps = picture.kind === 'texture' ? [await loadImage(url)] : await readCubemap(await (await download(url)).arrayBuffer(), picture.flipped === true);
        const texture = this.closed ? null : picture.kind === 'texture' ? this.uploads.image(bitmaps[0], picture.linear === true) : this.uploads.cubemap(bitmaps);
        for (const bitmap of bitmaps) bitmap.close();
        return texture;
    }

    close() {
        this.closed = true;
        this.ready.clear();
    }
}
