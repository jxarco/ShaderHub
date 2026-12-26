import type { Size } from '@/engine/engine';
import { resolveProject } from '@/engine/declared';
import { ASPECT_NAMES, ASPECTS, type Project } from '@/format/project';

export const FORMATS = { png: 'PNG', gif: 'GIF', mp4: 'MP4', webm: 'WebM' } as const;
export type Format = keyof typeof FORMATS;
export type MovieFormat = Exclude<Format, 'png'>;

/** From wide to tall, or as the preview is right now. */
export const SHAPES = { ...ASPECTS, preview: null } as const;
export type Shape = keyof typeof SHAPES;
export const SHAPE_NAMES: Record<Shape, string> = { ...ASPECT_NAMES, preview: 'Preview' };

/** The short side of pictures and videos, and the long side of GIFs, which get heavy very soon. */
export const SIZES = { png: [1080, 2160], mp4: [720, 1080, 2160], webm: [720, 1080, 2160], gif: [320, 480, 640] } as const;

/** GIFs count time in hundredths of a second, and these are the ones that come out exact. */
export const RATES = { mp4: [30, 60], webm: [30, 60], gif: [10, 25, 50] } as const;

export const LONGEST = { mp4: 60, webm: 60, gif: 20 } as const;

/** Bigger than this, many devices cannot encode it. */
const MAX_SIDE = 4096;

const even = (length: number) => Math.max(2, Math.round(length / 2) * 2);

/** Videos need even sides. */
export function sizeOf(format: Format, side: number, aspect: number): Size {
    const short = format === 'gif' ? side / Math.max(aspect, 1 / aspect) : side;
    const [width, height] = aspect >= 1 ? [short * aspect, short] : [short, short / aspect];
    const scale = Math.min(1, MAX_SIDE / Math.max(width, height));
    return { width: even(width * scale), height: even(height * scale) };
}

/** The size of a recording of something that already has one. */
export function sizeLike(format: Format, side: number, { width, height }: Size): Size {
    if (format === 'gif') return sizeOf(format, side, width / height);
    const scale = Math.min(1, MAX_SIDE / Math.max(width, height));
    return { width: even(width * scale), height: even(height * scale) };
}

/** Whether something in it goes at its own pace, such as a song or a camera, and cannot wait for a slow frame. */
export const hasOwnPace = (project: Project) => resolveProject(project).project.passes.some(({ channels }) => channels.some((channel) => channel?.kind === 'sound' || channel?.kind === 'video'));

/** Whether a frame depends on the ones before it: a pass that reads itself or a later one, or the memory of a compute pass. */
export function hasMemory({ passes }: Project): boolean {
    return passes.some(({ type, channels }, place) => type === 'compute' || channels.some((channel) => channel?.kind === 'pass' && passes.findIndex(({ id }) => id === channel.passId) >= place));
}

/** Shaders with memory go wrong with big steps, so slow rates get some more frames in between. */
export const stepsPerFrame = (rate: number) => Math.max(1, Math.round(60 / rate));

export const fileName = (project: Project, format: Format) => `${project.name.replace(/[\\/:*?"<>|\s]+/g, ' ').trim().replace(/^\.+/, '') || 'shader'}.${format}`;
