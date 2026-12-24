import type { Pass } from '@/format/project';
import type { Diagnostic } from './types';

/** The first row is the bottom of the image, like in pass textures. */
async function loadBitmap(url: string): Promise<ImageBitmap> {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`${response.status}`);
    return createImageBitmap(await response.blob(), { imageOrientation: 'flipY', premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
}

/** The images that the channels of a project read. Each one is loaded once per engine. */
export class TextureLibrary<T> {
    private readonly ready = new Map<string, T>();
    private readonly loading = new Map<string, Promise<boolean>>();
    private closed = false;

    constructor(
        private readonly urlOf: (asset: string) => string,
        private readonly upload: (bitmap: ImageBitmap) => T
    ) {}

    get(asset: string): T | undefined {
        return this.ready.get(asset);
    }

    /** Waits for every image. The ones that fail are reported on the pass that uses them, and read as empty. */
    async load(passes: Pass[]): Promise<Diagnostic[]> {
        const uses = passes.flatMap((pass) => pass.channels.flatMap((channel, i) => (channel?.kind === 'texture' ? [{ passId: pass.id, asset: channel.asset, i }] : [])));
        const results = await Promise.all(uses.map(({ asset }) => this.request(asset)));
        return uses.filter((_, i) => !results[i]).map(({ passId, i }) => ({ passId, line: 1, column: 1, message: `The texture in iChannel${i} could not be loaded` }));
    }

    private request(asset: string): Promise<boolean> {
        let request = this.loading.get(asset);
        if (!request) {
            request = loadBitmap(this.urlOf(asset)).then(
                (bitmap) => {
                    if (!this.closed) this.ready.set(asset, this.upload(bitmap));
                    bitmap.close();
                    return true;
                },
                () => false
            );
            this.loading.set(asset, request);
        }
        return request;
    }

    close() {
        this.closed = true;
        this.ready.clear();
    }
}
