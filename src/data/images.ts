import type { BuiltinImage } from '@/format/project';
import { fileDataUrl } from './community';
import { listProjects } from './local-projects';

/** Every image that a channel can read: the ones of the library, the basic ones, and the ones kept in this browser. */

const LOCAL = 'local:';
const BUILTIN = 'builtin:';
const DATABASE = 'shaderhub';
const STORE = 'images';
/** Images that no shader uses are kept this long, in case its deletion gets undone. */
const SPARE_TIME = 864e5;

export interface LocalImage {
    asset: string;
    name: string;
    data: Blob;
    savedAt: number;
}

const finished = <T>(request: IDBRequest<T>) =>
    new Promise<T>((resolve, reject) => {
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error ?? new Error('This browser is not letting ShaderHub save images'));
    });

let database: Promise<IDBDatabase> | null = null;
function store(mode: IDBTransactionMode): Promise<IDBObjectStore> {
    database ??= (() => {
        const request = indexedDB.open(DATABASE, 1);
        request.onupgradeneeded = () => request.result.createObjectStore(STORE, { keyPath: 'asset' });
        return finished(request);
    })();
    // A failed attempt can be repeated
    database.catch(() => (database = null));
    return database.then((opened) => opened.transaction(STORE, mode).objectStore(STORE));
}

/** Keeps an image in this browser, and gives what a channel needs to read it. The same image is only kept once. */
export async function saveImage(name: string, data: Blob): Promise<string> {
    const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', await data.arrayBuffer()));
    const asset = LOCAL + [...hash.slice(0, 12)].map((byte) => byte.toString(16).padStart(2, '0')).join('');
    await finished((await store('readwrite')).put({ asset, name, data, savedAt: Date.now() } satisfies LocalImage));
    return asset;
}

export async function loadImage(asset: string): Promise<LocalImage | null> {
    if (!asset.startsWith(LOCAL)) return null;
    return ((await finished((await store('readonly')).get(asset))) as LocalImage | undefined) ?? null;
}

/** Forgets the images that no shader of this browser reads. */
export async function forgetSpareImages() {
    const used = new Set(listProjects().flatMap(({ passes }) => passes.flatMap(({ channels }) => channels.flatMap((channel) => (channel?.kind === 'texture' ? [channel.asset] : [])))));
    const images = (await finished((await store('readonly')).getAll())) as LocalImage[];
    const spare = images.filter(({ asset, savedAt }) => !used.has(asset) && Date.now() - savedAt > SPARE_TIME);
    if (!spare.length) return;
    const place = await store('readwrite');
    await Promise.all(spare.map(({ asset }) => finished(place.delete(asset))));
}

const SIZE = 256;
const COLORS: Partial<Record<BuiltinImage, string>> = { white: '#fff', grey: '#808080', black: '#000', red: '#f00', normal: '#8080ff' };

/** Numbers that repeat after `cells`, so the image has no seams. */
function noiseAt(x: number, y: number, cells: number): number {
    const hash = (i: number, j: number) => {
        const value = Math.sin((i % cells) * 127.1 + (j % cells) * 311.7 + cells * 74.7) * 43758.5453;
        return value - Math.floor(value);
    };
    const [px, py] = [x * cells, y * cells];
    const [i, j] = [Math.floor(px), Math.floor(py)];
    const smooth = (t: number) => t * t * (3 - 2 * t);
    const [fx, fy] = [smooth(px - i), smooth(py - j)];
    const mix = (a: number, b: number, t: number) => a + (b - a) * t;
    return mix(mix(hash(i, j), hash(i + 1, j), fx), mix(hash(i, j + 1), hash(i + 1, j + 1), fx), fy);
}

function paint(name: BuiltinImage): string {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = COLORS[name] ? 4 : SIZE;
    const context = canvas.getContext('2d')!;
    if (COLORS[name]) {
        context.fillStyle = COLORS[name];
        context.fillRect(0, 0, 4, 4);
    } else if (name === 'ramp') {
        const gradient = context.createLinearGradient(0, 0, SIZE, 0);
        gradient.addColorStop(0, '#000');
        gradient.addColorStop(1, '#fff');
        context.fillStyle = gradient;
        context.fillRect(0, 0, SIZE, SIZE);
    } else if (name === 'noise') {
        const image = context.createImageData(SIZE, SIZE);
        for (let i = 0; i < SIZE * SIZE; i++) {
            const [x, y] = [(i % SIZE) / SIZE, Math.floor(i / SIZE) / SIZE];
            const value = [4, 8, 16, 32].reduce((sum, cells, octave) => sum + noiseAt(x, y, cells) / 2 ** (octave + 1), 0) / 0.9375;
            image.data.set([value * 255, value * 255, value * 255, 255], i * 4);
        }
        context.putImageData(image, 0, 0);
    } else {
        // Its colors tell which way u and v grow
        const cells = 8;
        const cell = SIZE / cells;
        for (let x = 0; x < cells; x++) {
            for (let y = 0; y < cells; y++) {
                const light = (x + y) % 2 ? 62 : 74;
                context.fillStyle = `hsl(${200 + x * 14} ${28 + y * 3}% ${light}%)`;
                context.fillRect(x * cell, y * cell, cell, cell);
            }
        }
        context.strokeStyle = 'rgb(255 255 255 / 0.55)';
        context.lineWidth = 2;
        for (let i = 0; i <= cells; i++) {
            context.strokeRect(i * cell, -2, 0, SIZE + 4);
            context.strokeRect(-2, i * cell, SIZE + 4, 0);
        }
    }
    return canvas.toDataURL();
}

const urls = new Map<string, Promise<string>>();

/** Where to read an image from. */
export function imageUrl(asset: string): string | Promise<string> {
    if (/^(https?:|data:)/i.test(asset)) return asset;
    if (!asset.startsWith(LOCAL) && !asset.startsWith(BUILTIN)) return fileDataUrl(asset);
    let url = urls.get(asset);
    if (!url) {
        url = asset.startsWith(BUILTIN)
            ? Promise.resolve(paint(asset.slice(BUILTIN.length) as BuiltinImage))
            : loadImage(asset).then((image) => {
                  if (!image) throw new Error('This image is not in this browser');
                  return URL.createObjectURL(image.data);
              });
        url.catch(() => urls.delete(asset));
        urls.set(asset, url);
    }
    return url;
}
