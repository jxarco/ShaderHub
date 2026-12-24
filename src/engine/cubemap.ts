/**
 * A cubemap can come as a panorama, as one image with its six faces, as six images, or as a .zip with them.
 *
 * Graphics APIs keep the faces for a world where z goes forward, and here it comes towards you. So the picture is
 * reflected along z: what is in the middle of it is where the camera looks at first, and nothing reads backwards.
 */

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

/** The biggest side of a face. More would take too much memory. */
const MAX_FACE = 2048;

type Cell = [column: number, row: number, upsideDown?: true];
interface Layout {
    columns: number;
    rows: number;
    /** Where each face is, in the order of FACES. */
    cells: Cell[];
}

const LAYOUTS: Layout[] = [
    { columns: 4, rows: 3, cells: [[2, 1], [0, 1], [1, 0], [1, 2], [1, 1], [3, 1]] },
    { columns: 3, rows: 4, cells: [[2, 1], [0, 1], [1, 0], [1, 2], [1, 1], [1, 3, true]] },
    { columns: 6, rows: 1, cells: FACES.map((_, i) => [i, 0]) },
    { columns: 1, rows: 6, cells: FACES.map((_, i) => [0, i]) }
];

/** What an image is, by its proportions. */
export function layoutOf(width: number, height: number): Layout | 'panorama' | null {
    const is = (ratio: number) => Math.abs(width / height / ratio - 1) < 0.01;
    return is(2) ? 'panorama' : (LAYOUTS.find(({ columns, rows }) => is(columns / rows)) ?? null);
}

/** "https://example.com/{right,left,top,bottom,front,back}.jpg" is six addresses, always in this order. */
export function faceAddresses(address: string): string[] | null {
    const [group, list] = /\{([^{}]*)\}/.exec(address) ?? [];
    const names = list?.split(',').map((name) => name.trim()) ?? [];
    return names.length === 6 ? names.map((name) => address.replace(group!, () => name)) : null;
}

const decode = (file: Blob, options?: ImageBitmapOptions) =>
    createImageBitmap(file, { premultiplyAlpha: 'none', colorSpaceConversion: 'none', ...options }).catch(() => {
        throw new Error('that address is not an image');
    });

/** The six faces, from where each one is, ready for the graphics APIs. */
function reflect(size: number, faces: { image: ImageBitmap; x: number; y: number; width: number; height: number; upsideDown?: boolean }[]): ImageBitmap[] {
    // Along z, the front and the back change places. The sides turn around, and so do the top and the bottom
    const [px, nx, py, ny, pz, nz] = faces;
    return [px, nx, py, ny, nz, pz].map(({ image, x, y, width, height, upsideDown }, i) => {
        const canvas = new OffscreenCanvas(size, size);
        const context = canvas.getContext('2d')!;
        const vertical = i === 2 || i === 3;
        const turn = upsideDown ? -1 : 1;
        context.translate(size / 2, size / 2);
        context.scale(vertical ? turn : -turn, vertical ? -turn : turn);
        context.imageSmoothingQuality = 'high';
        context.drawImage(image, x, y, width, height, -size / 2, -size / 2, size, size);
        return canvas.transferToImageBitmap();
    });
}

function fromFaces(images: ImageBitmap[]): ImageBitmap[] {
    const size = Math.min(MAX_FACE, Math.max(...images.map(({ width }) => width)));
    const faces = reflect(size, images.map((image) => ({ image, x: 0, y: 0, width: image.width, height: image.height })));
    for (const image of images) image.close();
    return faces;
}

function fromLayout(image: ImageBitmap, { columns, rows, cells }: Layout): ImageBitmap[] {
    const [width, height] = [image.width / columns, image.height / rows];
    return reflect(Math.min(MAX_FACE, Math.round(width)), cells.map(([column, row, upsideDown]) => ({ image, x: column * width, y: row * height, width, height, upsideDown })));
}

const PANORAMA_VERTEX = `#version 300 es
out vec2 at;
void main() {
    at = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2) * 2.0 - 1.0;
    gl_Position = vec4(at, 0.0, 1.0);
}`;
/** Upside down, because the first row that comes back is the bottom one, and the first row of a face is its top. */
const PANORAMA_FRAGMENT = `#version 300 es
precision highp float;
uniform sampler2D panorama;
uniform mat3 face;
in vec2 at;
out vec4 color;
void main() {
    vec3 ray = normalize(face * vec3(at.x, -at.y, 1.0));
    vec2 uv = vec2(0.5 + atan(ray.x, -ray.z) / 6.28318530718, acos(clamp(ray.y, -1.0, 1.0)) / 3.14159265359);
    color = vec4(texture(panorama, uv).rgb, 1.0);
}`;
/** What right, up and forward are for each face. */
const PANORAMA_FACES = [
    [0, 0, -1, 0, 1, 0, 1, 0, 0],
    [0, 0, 1, 0, 1, 0, -1, 0, 0],
    [1, 0, 0, 0, 0, -1, 0, 1, 0],
    [1, 0, 0, 0, 0, 1, 0, -1, 0],
    [1, 0, 0, 0, 1, 0, 0, 0, 1],
    [-1, 0, 0, 0, 1, 0, 0, 0, -1]
];

/** Drawn once with WebGL, whatever the shader uses, so it is the same picture in both. */
async function fromPanorama(image: ImageBitmap): Promise<ImageBitmap[]> {
    const size = Math.min(MAX_FACE, Math.max(1, Math.round(image.height / 2)));
    const canvas = new OffscreenCanvas(size, size);
    const gl = canvas.getContext('webgl2', { antialias: false, depth: false });
    if (!gl) throw new Error('this browser cannot turn panoramas into cubemaps');
    if (image.width > (gl.getParameter(gl.MAX_TEXTURE_SIZE) as number)) throw new Error('it is too big');
    try {
        const program = gl.createProgram();
        for (const [type, source] of [[gl.VERTEX_SHADER, PANORAMA_VERTEX], [gl.FRAGMENT_SHADER, PANORAMA_FRAGMENT]] as const) {
            const shader = gl.createShader(type)!;
            gl.shaderSource(shader, source);
            gl.compileShader(shader);
            gl.attachShader(program, shader);
        }
        gl.linkProgram(program);
        gl.useProgram(program);
        gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, image);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        // Its sides touch, but the top and the bottom do not
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.viewport(0, 0, size, size);
        const faces = PANORAMA_FACES.map((face) => {
            gl.uniformMatrix3fv(gl.getUniformLocation(program, 'face'), false, face);
            gl.drawArrays(gl.TRIANGLES, 0, 3);
            // Images taken from the canvas would go away with it
            const pixels = new ImageData(size, size);
            gl.readPixels(0, 0, size, size, gl.RGBA, gl.UNSIGNED_BYTE, pixels.data);
            return pixels;
        });
        return await Promise.all(faces.map((pixels) => createImageBitmap(pixels, { premultiplyAlpha: 'none', colorSpaceConversion: 'none' })));
    } finally {
        // Browsers only allow a few of these at a time
        gl.getExtension('WEBGL_lose_context')?.loseContext();
    }
}

async function fromImage(file: Blob): Promise<ImageBitmap[]> {
    const image = await decode(file);
    try {
        const layout = layoutOf(image.width, image.height);
        if (!layout) throw new Error(`an image of ${image.width} by ${image.height} is not a panorama, twice as wide as high, or six faces in a cross or in a row`);
        return layout === 'panorama' ? await fromPanorama(image) : fromLayout(image, layout);
    } finally {
        image.close();
    }
}

async function fromZip(data: ArrayBuffer, flipped: boolean): Promise<ImageBitmap[]> {
    const files = [...(await unzip(data))];
    const find = (face: string) => {
        const file = files.find(([name]) => new RegExp(`(^|/)${face}\\.(png|jpe?g|webp)$`, 'i').test(name))?.[1];
        if (!file) throw new Error(`it has no ${face} image`);
        return file;
    };
    // The first version had the sky at the bottom, and that also makes up for the reflection
    if (flipped) return Promise.all(['px', 'nx', 'ny', 'py', 'pz', 'nz'].map((face) => decode(find(face), { imageOrientation: 'flipY' })));
    return fromFaces(await Promise.all(FACES.map((face) => decode(find(face)))));
}

/** The six faces of the same size, in the order of the graphics APIs: right, left, up, down, and the two along z. */
export async function loadCubemap(address: string, flipped: boolean, download: (url: string) => Promise<Response>): Promise<ImageBitmap[]> {
    const six = faceAddresses(address);
    if (six) return fromFaces(await Promise.all(six.map(async (url) => decode(await (await download(url)).blob()))));
    const file = await (await download(address)).blob();
    const mark = new Uint8Array(await file.slice(0, 2).arrayBuffer());
    // Every .zip starts with PK
    return mark[0] === 0x50 && mark[1] === 0x4b ? fromZip(await file.arrayBuffer(), flipped) : fromImage(file);
}
