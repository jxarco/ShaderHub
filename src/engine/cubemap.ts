/** The faces of a cubemap come in a .zip, one image each. */

const FACES = ['px', 'nx', 'py', 'ny', 'pz', 'nz'] as const;

/** The files of a .zip that end in one of these names. */
async function unzip(data: ArrayBuffer): Promise<Map<string, Blob>> {
    const view = new DataView(data);
    // The list of files is at the end, after a mark
    let end = data.byteLength - 22;
    while (end >= 0 && view.getUint32(end, true) !== 0x06054b50) end--;
    if (end < 0) throw new Error('it is not a .zip file');
    const files = new Map<string, Blob>();
    let at = view.getUint32(end + 16, true);
    for (let i = view.getUint16(end + 10, true); i > 0; i--) {
        const [method, size] = [view.getUint16(at + 10, true), view.getUint32(at + 20, true)];
        const [nameSize, extraSize, commentSize] = [28, 30, 32].map((offset) => view.getUint16(at + offset, true));
        const name = new TextDecoder().decode(new Uint8Array(data, at + 46, nameSize));
        const local = view.getUint32(at + 42, true);
        const start = local + 30 + view.getUint16(local + 26, true) + view.getUint16(local + 28, true);
        const packed = new Blob([new Uint8Array(data, start, size)]);
        files.set(name, method === 0 ? packed : await new Response(packed.stream().pipeThrough(new DecompressionStream('deflate-raw'))).blob());
        at += 46 + nameSize + extraSize + commentSize;
    }
    return files;
}

/** In the order of the graphics APIs: right, left, up, down, front and back. Flipped, the sky is at the bottom. */
export async function readCubemap(data: ArrayBuffer, flipped: boolean): Promise<ImageBitmap[]> {
    const files = [...(await unzip(data))];
    return Promise.all(
        FACES.map((face) => {
            const wanted = flipped ? ({ py: 'ny', ny: 'py' } as Record<string, string>)[face] ?? face : face;
            const file = files.find(([name]) => new RegExp(`(^|/)${wanted}\\.(png|jpe?g|webp)$`, 'i').test(name))?.[1];
            if (!file) throw new Error(`it has no ${wanted} image`);
            return createImageBitmap(file, { imageOrientation: flipped ? 'flipY' : 'from-image', premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
        })
    );
}
