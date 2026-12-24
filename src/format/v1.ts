import { emptyChannels, type Channel, type Language, type Pass, type Project } from './project';

/** Reads the shader files of the first version of ShaderHub. */

/** What this version cannot run yet. */
export type MissingFeature = 'compute' | 'cubemap' | 'keyboard' | 'preprocessor' | 'sound' | 'texture' | 'uniforms' | 'video';

export interface V1Asset {
    fileId: string;
    name: string;
    category: string;
}

interface V1Pass {
    type: 'image' | 'buffer' | 'common' | 'compute';
    name: string;
    lines: string[];
    /** Pass names, asset ids or asset names. */
    channels: (string | null)[];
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
            const id = isRecord(channel) ? channel.id : channel;
            return typeof id === 'string' && id ? id : null;
        }),
        uniforms: list(raw.uniforms).filter(isRecord)
    };
}

const PASS_NAMES: Record<string, string> = { MainImage: 'Image', BufferA: 'Buffer A', BufferB: 'Buffer B', BufferC: 'Buffer C', BufferD: 'Buffer D' };
const ASSET_FEATURES: Record<string, MissingFeature> = { texture: 'texture', cubemap: 'cubemap', sound: 'sound', video: 'video' };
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

    const readChannel = (id: string | null | undefined): Channel => {
        if (!id) return null;
        const source = old.find((pass) => pass.type !== 'common' && pass.name === id);
        if (source) return { kind: 'pass', passId: passId(source) };
        if (id === 'Keyboard') {
            missing.add('keyboard');
            return null;
        }
        const asset = assets.find(({ fileId }) => fileId === id) ?? assets.find(({ name }) => name === id);
        const feature = asset && ASSET_FEATURES[asset.category];
        if (feature) missing.add(feature);
        return null;
    };

    const passes = old.map((pass): Pass => {
        if (pass.type === 'compute') missing.add('compute');
        if (pass.uniforms.length) missing.add('uniforms');
        if (info.language === 'wgsl' && pass.lines.some((line) => /^\s*#(define|if)/.test(line))) missing.add('preprocessor');
        return {
            id: passId(pass),
            type: pass.type === 'compute' ? 'buffer' : pass.type,
            name: PASS_NAMES[pass.name] ?? pass.name,
            code: `${pass.lines.join('\n')}\n`,
            channels: emptyChannels().map((_, i) => readChannel(pass.channels[i]))
        };
    });

    return { project: { version: 2, id: info.id, name: info.name, language: info.language, passes, updatedAt: 0 }, missing: [...missing].sort() };
}

const BASE62 = '0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ';

/** The first version shortened the ids in its links. Null when it is not one of them. */
export function decodeV1Id(short: string): string | null {
    if (!/^[\dA-Za-z]+$/.test(short) || short.length > 24) return null;
    const value = [...short].reduce((total, char) => total * 62n + BigInt(BASE62.indexOf(char)), 0n);
    return value.toString(16).padStart(20, '0');
}
