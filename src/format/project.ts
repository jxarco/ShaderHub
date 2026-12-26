/** ShaderHub project format, version 2. */

export const LANGUAGES = ['wgsl', 'glsl'] as const;
export type Language = (typeof LANGUAGES)[number];

export const PASS_TYPES = ['common', 'buffer', 'volume', 'compute', 'mesh', 'image'] as const;
export type PassType = (typeof PASS_TYPES)[number];

export const MODELS = ['torus', 'sphere', 'cube', 'plane'] as const;
export type ModelName = (typeof MODELS)[number];

/** How many voxels a volume has on each side. */
export const VOLUME_SIZES = [32, 64, 128] as const;
export type VolumeSize = (typeof VOLUME_SIZES)[number];
export const DEFAULT_VOLUME_SIZE: VolumeSize = 64;

export const CHANNEL_COUNT = 4;
/** Shaders made by hand have the first 4. Imported ones can need more. */
export const MAX_CHANNELS = 12;

/** What a pass reads through one of its iChannel slots. */
export interface PassChannel {
    kind: 'pass';
    passId: string;
    /** How to read a volume, linear and clamp unless it says something else. Like the ones of an image, they only apply to GLSL. */
    filter?: 'linear' | 'nearest';
    wrap?: 'clamp' | 'repeat';
}

export const FILTERS = ['linear', 'nearest', 'mipmap'] as const;
/** Volumes have no smaller versions to choose from. */
export const VOLUME_FILTERS = ['linear', 'nearest'] as const;
export const WRAPS = ['clamp', 'repeat'] as const;

/** Images that ShaderHub draws by itself. */
export const BUILTIN_IMAGES = { white: 'White', grey: 'Grey', black: 'Black', red: 'Red', normal: 'Flat normal map', noise: 'Noise', ramp: 'Black to white', grid: 'Grid' } as const;
export type BuiltinImage = keyof typeof BUILTIN_IMAGES;
export const builtinAsset = (name: BuiltinImage) => `builtin:${name}`;

/** An image from the library, one of the above, or one that is only in this browser. In WGSL the code chooses a sampler, so filter and wrap only apply to GLSL. */
export interface TextureChannel {
    kind: 'texture';
    asset: string;
    filter: (typeof FILTERS)[number];
    wrap: (typeof WRAPS)[number];
    /** Reads its colors as light, to calculate with them, instead of as they are stored. */
    linear?: true;
}

/** The state of every key. */
export interface KeyboardChannel {
    kind: 'keyboard';
}

/** What a sound is made of right now: its spectrum, and its wave. */
export interface SoundChannel {
    kind: 'sound';
    /** A sound of the library, an address, or MICROPHONE. */
    asset: string;
}

export interface VideoChannel {
    kind: 'video';
    /** A video of the library, an address, or WEBCAM. */
    asset: string;
    filter: TextureChannel['filter'];
    wrap: TextureChannel['wrap'];
}

/** A picture in every direction. */
export interface CubemapChannel {
    kind: 'cubemap';
    asset: string;
    /** The first version had the sky at the bottom, and its shaders count on it. */
    flipped?: true;
}

export const MICROPHONE = 'microphone';
export const WEBCAM = 'webcam';

export type Channel = PassChannel | TextureChannel | KeyboardChannel | SoundChannel | VideoChannel | CubemapChannel | null;

/** The pass that a channel reads, if it reads one. */
export const channelPass = (channel: Channel | undefined): string | null => (channel?.kind === 'pass' ? channel.passId : null);

/** How many numbers each type of uniform has. A color is a vec3 with another control, and a bool is 0 or 1. */
export const UNIFORM_SIZES = { float: 1, int: 1, bool: 1, vec2: 2, vec3: 3, vec4: 4, color: 3 } as const;
export type UniformType = keyof typeof UNIFORM_SIZES;
export const MAX_UNIFORMS = 64;

/** A value of the pass that has its own control in the editor. */
export interface Uniform {
    name: string;
    type: UniformType;
    /** As many numbers as its type has. */
    value: number[];
    min: number;
    max: number;
    step?: number;
    /** Names for the values of an int, from 0. */
    labels?: string[];
}

export const isUniformName = (name: string) => /^[A-Za-z]\w{0,63}$/.test(name) && !name.endsWith('_');

export interface Pass {
    id: string;
    type: PassType;
    name: string;
    code: string;
    /** From CHANNEL_COUNT to MAX_CHANNELS entries. */
    channels: Channel[];
    /** Mesh passes only. */
    model?: ModelName;
    /** Volume passes only. */
    size?: VolumeSize;
    uniforms?: Uniform[];
}

/** The shapes that the result of a shader can have, as its width over its height. */
export const ASPECTS = { wide: 16 / 9, square: 1, tall: 9 / 16 } as const;
export type Aspect = keyof typeof ASPECTS;
export const ASPECT_NAMES: Record<Aspect, string> = { wide: '16:9', square: '1:1', tall: '9:16' };

export interface Project {
    version: 2;
    id: string;
    name: string;
    language: Language;
    /** In execution order. The last pass that draws is the final result. */
    passes: Pass[];
    updatedAt: number;
    /** The only shape it is drawn in. Without one, it fills the space it has. */
    aspect?: Aspect;
    /** The shader this one is a copy of. */
    origin?: Origin;
    /** The file of the saved version in the account of its author. What is in this browser has changes that are not there. */
    base?: string;
}

export interface Origin {
    id: string;
    name: string;
    author: string;
}

export const createId = () => crypto.randomUUID().slice(0, 8);

export const emptyChannels = (): Channel[] => Array.from({ length: CHANNEL_COUNT }, () => null);

/** Common passes only hold shared code: every other pass draws. */
export const isDrawable = (pass: Pass) => pass.type !== 'common';

export const outputPass = (project: Project) => project.passes.findLast(isDrawable) ?? null;

/** Whether there is something to turn around: the camera of iScene moves with the pointer. */
export const hasCamera = (project: Project) => project.passes.some(({ type }) => type === 'mesh' || type === 'volume');

/** Common and Image are unique, and the rest can repeat. WebGL has no compute. */
export const canAddPass = (project: Project, type: PassType) => {
    if (type === 'compute') return project.language === 'wgsl';
    return type === 'buffer' || type === 'mesh' || type === 'volume' || !project.passes.some((pass) => pass.type === type);
};

const PASS_LABELS: Record<PassType, string> = { common: 'Common', buffer: 'Buffer', volume: 'Volume', compute: 'Compute', mesh: 'Mesh', image: 'Image' };

export function nextPassName(project: Project, type: PassType): string {
    const label = PASS_LABELS[type];
    const taken = new Set(project.passes.map((pass) => pass.name));
    if (!taken.has(label)) return label;
    for (let i = 2;; i++) {
        if (!taken.has(`${label} ${i}`)) return `${label} ${i}`;
    }
}

/** Common goes first and Image stays last, so execution order is always valid. */
export function addPass(project: Project, pass: Pass): Project {
    const rank = (p: Pass) => (p.type === 'common' ? 0 : p.type === 'image' ? 2 : 1);
    const at = project.passes.findIndex((p) => rank(p) > rank(pass));
    const passes = [...project.passes];
    passes.splice(at === -1 ? passes.length : at, 0, pass);
    return { ...project, passes };
}

export function removePass(project: Project, passId: string): Project {
    const passes = project.passes
        .filter((pass) => pass.id !== passId)
        .map((pass) => ({ ...pass, channels: pass.channels.map((channel) => (channelPass(channel) === passId ? null : channel)) }));
    return { ...project, passes };
}

/** Undoes removePass without touching anything else that changed since. */
export function restorePass(project: Project, before: Project, passId: string): Project {
    const index = before.passes.findIndex((pass) => pass.id === passId);
    if (index === -1 || project.passes.some((pass) => pass.id === passId)) return project;

    const removed = before.passes[index];
    const exists = (id: string) => id === passId || project.passes.some((pass) => pass.id === id);
    const restored = { ...removed, channels: removed.channels.map((channel) => (channel?.kind === 'pass' && !exists(channel.passId) ? null : channel)) };

    const passes = project.passes.map((pass) => {
        const old = before.passes.find(({ id }) => id === pass.id);
        return { ...pass, channels: pass.channels.map((channel, i) => channel ?? (channelPass(old?.channels[i]) === passId ? old!.channels[i] : null)) };
    });
    const previous = before.passes.slice(0, index).findLast(({ id }) => exists(id));
    passes.splice(previous ? passes.findIndex(({ id }) => id === previous.id) + 1 : 0, 0, restored);
    return { ...project, passes };
}

export function updatePass(project: Project, passId: string, changes: Partial<Omit<Pass, 'id' | 'type'>>): Project {
    return { ...project, passes: project.passes.map((pass) => (pass.id === passId ? { ...pass, ...changes } : pass)) };
}

/** Whether two projects are the same shader, whatever their ids and dates. */
export function sameContent(a: Project, b: Project): boolean {
    const content = ({ name, language, aspect, passes }: Project) => {
        const index = (id: string) => passes.findIndex((pass) => pass.id === id);
        return JSON.stringify([
            name,
            language,
            aspect,
            passes.map(({ type, name, code, model, size, channels, uniforms = [] }) => [type, name, code, model, size, uniforms, channels.map((channel) => (channel?.kind === 'pass' ? [index(channel.passId), channel.filter, channel.wrap] : channel))])
        ]);
    };
    return content(a) === content(b);
}

const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === 'object' && value !== null;
const isOneOf = <T extends string>(options: readonly T[], value: unknown): value is T => options.includes(value as T);

function parseChannel(value: unknown): Channel {
    if (!isRecord(value)) return null;
    if (value.kind === 'pass' && typeof value.passId === 'string') {
        return { kind: 'pass', passId: value.passId, ...(isOneOf(VOLUME_FILTERS, value.filter) && { filter: value.filter }), ...(isOneOf(WRAPS, value.wrap) && { wrap: value.wrap }) };
    }
    if (value.kind === 'keyboard') return { kind: 'keyboard' };
    const { asset } = value;
    if (typeof asset !== 'string') return null;
    if (value.kind === 'sound') return { kind: 'sound', asset };
    if (value.kind === 'cubemap') return { kind: 'cubemap', asset, ...(value.flipped === true && { flipped: true }) };
    const options = { filter: isOneOf(FILTERS, value.filter) ? value.filter : 'linear', wrap: isOneOf(WRAPS, value.wrap) ? value.wrap : 'clamp' } as const;
    if (value.kind === 'video') return { kind: 'video', asset, ...options };
    return value.kind === 'texture' ? { kind: 'texture', asset, ...options, ...(value.linear === true && { linear: true }) } : null;
}

function parseUniform(value: unknown): Uniform | null {
    if (!isRecord(value) || typeof value.name !== 'string' || !isUniformName(value.name)) return null;
    if (typeof value.type !== 'string' || !Object.hasOwn(UNIFORM_SIZES, value.type)) return null;
    const type = value.type as UniformType;
    const number = (value: unknown, fallback: number) => (typeof value === 'number' && Number.isFinite(value) ? value : fallback);
    const values = Array.isArray(value.value) ? value.value : [];
    const uniform: Uniform = { name: value.name, type, value: Array.from({ length: UNIFORM_SIZES[type] }, (_, i) => number(values[i], 0)), min: number(value.min, 0), max: number(value.max, 1) };
    const step = number(value.step, 0);
    if (step > 0) uniform.step = step;
    return uniform;
}

/** Reads untrusted JSON. Returns null when it is not a usable v2 project. */
export function parseProject(value: unknown): Project | null {
    if (!isRecord(value) || value.version !== 2 || typeof value.id !== 'string') return null;
    if (!isOneOf(LANGUAGES, value.language) || !Array.isArray(value.passes)) return null;

    const passes: Pass[] = [];
    for (const raw of value.passes) {
        if (!isRecord(raw) || typeof raw.id !== 'string' || typeof raw.code !== 'string' || !isOneOf(PASS_TYPES, raw.type)) return null;
        const channels = emptyChannels();
        if (Array.isArray(raw.channels)) {
            raw.channels.slice(0, MAX_CHANNELS).forEach((channel, i) => {
                channels[i] = parseChannel(channel);
            });
        }
        const pass: Pass = { id: raw.id, type: raw.type, name: typeof raw.name === 'string' ? raw.name : PASS_LABELS[raw.type], code: raw.code, channels };
        if (pass.type === 'mesh') pass.model = isOneOf(MODELS, raw.model) ? raw.model : 'torus';
        if (pass.type === 'volume') pass.size = VOLUME_SIZES.find((size) => size === raw.size) ?? DEFAULT_VOLUME_SIZE;
        const uniforms = Array.isArray(raw.uniforms) ? raw.uniforms.map(parseUniform).filter((uniform) => uniform !== null) : [];
        if (uniforms.length) pass.uniforms = uniforms.slice(0, MAX_UNIFORMS);
        passes.push(pass);
    }
    if (!passes.some(isDrawable)) return null;

    const { origin } = value;
    // Before there were others, 16:9 was the only shape to choose
    const aspect = value.wide === true ? 'wide' : value.aspect;
    const copied = isRecord(origin) && typeof origin.id === 'string' && typeof origin.name === 'string' && typeof origin.author === 'string';
    return {
        version: 2,
        id: value.id,
        name: typeof value.name === 'string' ? value.name : 'Untitled shader',
        language: value.language,
        passes,
        updatedAt: typeof value.updatedAt === 'number' ? value.updatedAt : 0,
        ...(typeof aspect === 'string' && Object.hasOwn(ASPECTS, aspect) && { aspect: aspect as Aspect }),
        ...(typeof value.base === 'string' && { base: value.base }),
        ...(copied && { origin: { id: origin.id as string, name: origin.name as string, author: origin.author as string } })
    };
}
