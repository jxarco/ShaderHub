import type { Pass, TextureChannel } from '@/format/project';
import type { Diagnostic } from './types';

/** The first row is the bottom of the image, like in pass textures. */
async function loadBitmap(url: string): Promise<ImageBitmap> {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`${response.status}`);
    return createImageBitmap(await response.blob(), { imageOrientation: 'flipY', premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
}

/** Where an image is. Some of them have to be looked for first. */
export type TextureUrl = (asset: string) => string | Promise<string>;

type Picture = Pick<TextureChannel, 'asset' | 'linear'>;
const keyOf = ({ asset, linear }: Picture) => `${linear ? 'linear' : 'plain'} ${asset}`;

/** The images that the channels of a project read. Each one is loaded once per engine. */
export class TextureLibrary<T> {
    private readonly ready = new Map<string, T>();
    private readonly loading = new Map<string, Promise<boolean>>();
    private closed = false;

    constructor(
        private readonly urlOf: TextureUrl,
        private readonly upload: (bitmap: ImageBitmap, linear: boolean) => T
    ) {}

    get(picture: Picture): T | undefined {
        return this.ready.get(keyOf(picture));
    }

    /** Waits for every image. The ones that fail are reported on the pass that uses them, and read as empty. */
    async load(passes: Pass[]): Promise<Diagnostic[]> {
        const uses = passes.flatMap((pass) => pass.channels.flatMap((channel, i) => (channel?.kind === 'texture' ? [{ passId: pass.id, channel, i }] : [])));
        const results = await Promise.all(uses.map(({ channel }) => this.request(channel)));
        return uses.filter((_, i) => !results[i]).map(({ passId, i }) => ({ passId, line: 1, column: 1, message: `The texture in iChannel${i} could not be loaded` }));
    }

    private request(picture: Picture): Promise<boolean> {
        const key = keyOf(picture);
        let request = this.loading.get(key);
        if (!request) {
            request = Promise.resolve(this.urlOf(picture.asset)).then(loadBitmap).then(
                (bitmap) => {
                    if (!this.closed) this.ready.set(key, this.upload(bitmap, picture.linear === true));
                    bitmap.close();
                    return true;
                },
                () => false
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
