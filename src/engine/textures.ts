import type { TextureChannel } from '@/format/project';
import type { ResolvedPass } from './declared';
import type { Diagnostic } from './types';

/** The first row is the bottom of the image, like in pass textures. */
async function loadBitmap(url: string): Promise<ImageBitmap> {
    // An address in a shader can be of anybody: tell them as little as possible
    const response = await fetch(url, { credentials: 'omit', referrerPolicy: 'no-referrer' }).catch(() => {
        throw new Error('its site does not allow it, or does not answer');
    });
    if (!response.ok) throw new Error(response.status === 404 ? 'there is nothing at that address' : `its page answered ${response.status}`);
    return createImageBitmap(await response.blob(), { imageOrientation: 'flipY', premultiplyAlpha: 'none', colorSpaceConversion: 'none' }).catch(() => {
        throw new Error('that address is not an image');
    });
}

const isRemote = (asset: string) => /^https?:/i.test(asset);
/** Someone writing an address goes through many that are not finished. */
const WRITING_PAUSE = 500;

/** Where an image is. Some of them have to be looked for first. */
export type TextureUrl = (asset: string) => string | Promise<string>;

type Picture = Pick<TextureChannel, 'asset' | 'linear'>;
const keyOf = ({ asset, linear }: Picture) => `${linear ? 'linear' : 'plain'} ${asset}`;

/** The images that the channels of a project read. Each one is loaded once per engine. */
export class TextureLibrary<T> {
    private readonly ready = new Map<string, T>();
    /** What went wrong with each one, or null. */
    private readonly loading = new Map<string, Promise<string | null>>();
    private wanted = new Set<string>();
    private closed = false;

    constructor(
        private readonly urlOf: TextureUrl,
        private readonly upload: (bitmap: ImageBitmap, linear: boolean) => T
    ) {}

    get(picture: Picture): T | undefined {
        return this.ready.get(keyOf(picture));
    }

    /** Waits for every image. The ones that fail are reported on the pass that uses them, and read as empty. */
    async load(passes: ResolvedPass[]): Promise<Diagnostic[]> {
        const uses = passes.flatMap((pass) => pass.channels.flatMap((channel, i) => (channel?.kind === 'texture' ? [{ pass, channel, i }] : [])));
        const first = !this.wanted.size;
        this.wanted = new Set(uses.map(({ channel }) => keyOf(channel)));
        const results = await Promise.all(uses.map(({ channel }) => this.request(channel, first)));
        return uses.flatMap(({ pass, i }, use) => {
            const problem = results[use];
            if (!problem) return [];
            const origin = pass.origins?.[i];
            return [{ passId: origin?.passId ?? pass.id, line: origin?.line ?? 1, column: 1, message: `The image ${origin ? origin.name : `in iChannel${i}`} could not be loaded: ${problem}` }];
        });
    }

    private request(picture: Picture, now: boolean): Promise<string | null> {
        const key = keyOf(picture);
        let request = this.loading.get(key);
        if (!request) {
            const ready = !now && isRemote(picture.asset) ? new Promise((resolve) => setTimeout(resolve, WRITING_PAUSE)) : Promise.resolve();
            request = ready.then(() => {
                if (this.wanted.has(key)) return this.urlOf(picture.asset);
                // Not finished, so it can be asked again
                this.loading.delete(key);
                throw new Error('it is not used');
            }).then(loadBitmap).then(
                (bitmap) => {
                    if (!this.closed) this.ready.set(key, this.upload(bitmap, picture.linear === true));
                    bitmap.close();
                    return null;
                },
                (error: unknown) => (error instanceof Error ? error.message : String(error))
            );
            this.loading.set(key, request);
        }
        return request;
    }

    close() {
        this.closed = true;
        this.ready.clear();
    }
}
