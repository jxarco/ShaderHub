import { emptyChannels, isUniformName, MAX_UNIFORMS, UNIFORM_SIZES, type Channel, type Language, type Pass, type Project, type Uniform, type UniformType } from './project';

/** Reads the shader files of the first version of ShaderHub. */

/** What this version cannot run yet. */
export type MissingFeature = 'compute' | 'cubemap' | 'keyboard' | 'sound' | 'video';

export interface V1Asset {
    fileId: string;
    name: string;
    category: string;
    /** File id of a small version of it. */
    preview?: string;
}

interface V1Pass {
    type: 'image' | 'buffer' | 'common' | 'compute';
    name: string;
    lines: string[];
    /** The id is the name of a pass, or the id or the name of an asset. */
    channels: ({ id: string; filter?: unknown; wrap?: unknown } | null)[];
    uniforms: Record<string, unknown>[];
}

const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === 'object' && value !== null;
const list = (value: unknown): unknown[] => (Array.isArray(value) ? value : []);

function readPass(raw: unknown): V1Pass | null {
    if (!isRecord(raw)) return null;
    const type = (['image', 'buffer', 'common', 'compute'] as const).find((type) => type === raw.type);
    if (!type) return null;
    return {
        type,
        name: typeof raw.name === 'string' ? raw.name : type,
        lines: list(raw.codeLines).map(String),
        // Older files keep the id alone
        channels: list(raw.channels).map((channel) => {
            const { id, filter, wrap } = isRecord(channel) ? channel : { id: channel };
            return typeof id === 'string' && id ? { id, filter, wrap } : null;
        }),
        uniforms: list(raw.uniforms).filter(isRecord)
    };
}

const UNIFORM_TYPES: Record<string, UniformType> = { f32: 'float', vec2f: 'vec2', vec3f: 'vec3', vec4f: 'vec4' };

function readUniform({ name, type, value, min, max, step, isColor }: Record<string, unknown>): Uniform | null {
    if (typeof name !== 'string' || !isUniformName(name)) return null;
    const known = UNIFORM_TYPES[String(type ?? 'f32')];
    if (!known) return null;
    const kind = isColor && known === 'vec3' ? 'color' : known;
    const values = Array.isArray(value) ? value : [value];
    const uniform: Uniform = { name, type: kind, value: Array.from({ length: UNIFORM_SIZES[kind] }, (_, i) => Number(values[i]) || 0), min: Number(min ?? 0) || 0, max: Number(max ?? 1) || 0 };
    if (Number(step) > 0) uniform.step = Number(step);
    return uniform;
}

/** The first version had its own preprocessor in both languages. Two of its habits are errors in GLSL. */
function toGlslDirectives(lines: string[]): string[] {
    const tested = new Set(lines.map((line) => /^\s*#if\s+(\w+)\s*$/.exec(line)?.[1]));
    return lines.map((line) => {
        const empty = /^\s*#define\s+(\w+)\s*$/.exec(line)?.[1];
        // It counted an empty define as 0
        return empty && tested.has(empty) ? `#define ${empty} 0` : line.replace(/^(\s*)#elseif\b/, '$1#elif');
    });
}

const PASS_NAMES: Record<string, string> = { MainImage: 'Image', BufferA: 'Buffer A', BufferB: 'Buffer B', BufferC: 'Buffer C', BufferD: 'Buffer D' };
const ASSET_FEATURES: Record<string, MissingFeature> = { cubemap: 'cubemap', sound: 'sound', video: 'video' };
const RANK = { common: 0, compute: 1, buffer: 1, image: 2 };

/**
 * Null when the file is not a shader. With anything missing, the project is only good for reading its code:
 * compute passes show up as buffers, and inputs that do not exist yet are left empty.
 */
export function readV1(file: unknown, info: { id: string; name: string; language: Language }, assets: V1Asset[]): { project: Project; missing: MissingFeature[] } | null {
    const old = isRecord(file) ? list(file.passes).map(readPass).filter((pass) => pass !== null) : [];
    if (!old.some(({ type }) => type !== 'common')) return null;
    old.sort((a, b) => RANK[a.type] - RANK[b.type]);

    const missing = new Set<MissingFeature>();
    // Fixed ids, so the same file always gives the same project
    const passId = (pass: V1Pass) => `v1-${old.indexOf(pass)}`;

    const readChannel = (channel: V1Pass['channels'][number] | undefined): Channel => {
        if (!channel) return null;
        const { id, filter, wrap } = channel;
        const source = old.find((pass) => pass.type !== 'common' && pass.name === id);
        if (source) return { kind: 'pass', passId: passId(source) };
        if (id === 'Keyboard') {
            missing.add('keyboard');
            return null;
        }
        const asset = assets.find(({ fileId }) => fileId === id) ?? assets.find(({ name }) => name === id);
        if (asset?.category === 'texture') {
            return { kind: 'texture', asset: asset.fileId, filter: filter === 'nearest' || filter === 'mipmap' ? filter : 'linear', wrap: wrap === 'repeat' ? 'repeat' : 'clamp' };
        }
        const feature = asset && ASSET_FEATURES[asset.category];
        if (feature) missing.add(feature);
        return null;
    };

    const passes = old.map((pass): Pass => {
        if (pass.type === 'compute') missing.add('compute');
        const uniforms = pass.uniforms.map(readUniform).filter((uniform) => uniform !== null);
        return {
            id: passId(pass),
            type: pass.type === 'compute' ? 'buffer' : pass.type,
            name: PASS_NAMES[pass.name] ?? pass.name,
            code: `${(info.language === 'glsl' ? toGlslDirectives(pass.lines) : pass.lines).join('\n')}\n`,
            channels: emptyChannels().map((_, i) => readChannel(pass.channels[i])),
            ...(uniforms.length && { uniforms: uniforms.slice(0, MAX_UNIFORMS) })
        };
    });

    return { project: { version: 2, id: info.id, name: info.name, language: info.language, passes, updatedAt: 0, wide: true }, missing: [...missing].sort() };
}

const BASE62 = '0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ';

/** The first version shortened the ids in its links. Null when it is not one of them. */
export function decodeV1Id(short: string): string | null {
    if (!/^[\dA-Za-z]+$/.test(short) || short.length > 24) return null;
    const value = [...short].reduce((total, char) => total * 62n + BigInt(BASE62.indexOf(char)), 0n);
    return value.toString(16).padStart(20, '0');
}
