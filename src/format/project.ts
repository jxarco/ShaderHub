/** ShaderHub project format, version 2. */

export const LANGUAGES = ['wgsl', 'glsl'] as const;
export type Language = (typeof LANGUAGES)[number];

export const PASS_TYPES = ['common', 'buffer', 'mesh', 'image'] as const;
export type PassType = (typeof PASS_TYPES)[number];

export const MODELS = ['torus', 'sphere', 'cube', 'plane'] as const;
export type ModelName = (typeof MODELS)[number];

export const CHANNEL_COUNT = 4;

/** What a pass reads through one of its iChannel slots. */
export interface PassChannel {
    kind: 'pass';
    passId: string;
}
export type Channel = PassChannel | null;

export interface Pass {
    id: string;
    type: PassType;
    name: string;
    code: string;
    /** Always CHANNEL_COUNT entries. */
    channels: Channel[];
    /** Mesh passes only. */
    model?: ModelName;
}

export interface Project {
    version: 2;
    id: string;
    name: string;
    language: Language;
    /** In execution order. The last pass that draws is the final result. */
    passes: Pass[];
    updatedAt: number;
    /** The shader this one is a copy of. */
    origin?: Origin;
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

export const hasMesh = (project: Project) => project.passes.some((pass) => pass.type === 'mesh');

/** Common and Image are unique; Buffer and Mesh can repeat. */
export const canAddPass = (project: Project, type: PassType) =>
    type === 'buffer' || type === 'mesh' || !project.passes.some((pass) => pass.type === type);

const PASS_LABELS: Record<PassType, string> = { common: 'Common', buffer: 'Buffer', mesh: 'Mesh', image: 'Image' };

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
        .map((pass) => ({ ...pass, channels: pass.channels.map((channel) => (channel?.passId === passId ? null : channel)) }));
    return { ...project, passes };
}

/** Undoes removePass without touching anything else that changed since. */
export function restorePass(project: Project, before: Project, passId: string): Project {
    const index = before.passes.findIndex((pass) => pass.id === passId);
    if (index === -1 || project.passes.some((pass) => pass.id === passId)) return project;

    const removed = before.passes[index];
    const exists = (id: string) => id === passId || project.passes.some((pass) => pass.id === id);
    const restored = { ...removed, channels: removed.channels.map((channel) => (channel && exists(channel.passId) ? channel : null)) };

    const passes = project.passes.map((pass) => {
        const old = before.passes.find(({ id }) => id === pass.id);
        return { ...pass, channels: pass.channels.map((channel, i) => channel ?? (old?.channels[i]?.passId === passId ? old.channels[i] : null)) };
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
    const content = ({ name, language, passes }: Project) => {
        const index = (id: string) => passes.findIndex((pass) => pass.id === id);
        return JSON.stringify([
            name,
            language,
            passes.map(({ type, name, code, model, channels }) => [type, name, code, model, channels.map((channel) => channel && [channel.kind, index(channel.passId)])])
        ]);
    };
    return content(a) === content(b);
}

const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === 'object' && value !== null;
const isOneOf = <T extends string>(options: readonly T[], value: unknown): value is T => options.includes(value as T);

/** Reads untrusted JSON. Returns null when it is not a usable v2 project. */
export function parseProject(value: unknown): Project | null {
    if (!isRecord(value) || value.version !== 2 || typeof value.id !== 'string') return null;
    if (!isOneOf(LANGUAGES, value.language) || !Array.isArray(value.passes)) return null;

    const passes: Pass[] = [];
    for (const raw of value.passes) {
        if (!isRecord(raw) || typeof raw.id !== 'string' || typeof raw.code !== 'string' || !isOneOf(PASS_TYPES, raw.type)) return null;
        const channels = emptyChannels();
        if (Array.isArray(raw.channels)) {
            raw.channels.slice(0, CHANNEL_COUNT).forEach((channel, i) => {
                if (isRecord(channel) && channel.kind === 'pass' && typeof channel.passId === 'string') {
                    channels[i] = { kind: 'pass', passId: channel.passId };
                }
            });
        }
        const pass: Pass = { id: raw.id, type: raw.type, name: typeof raw.name === 'string' ? raw.name : PASS_LABELS[raw.type], code: raw.code, channels };
        if (pass.type === 'mesh') pass.model = isOneOf(MODELS, raw.model) ? raw.model : 'torus';
        passes.push(pass);
    }
    if (!passes.some(isDrawable)) return null;

    const { origin } = value;
    const copied = isRecord(origin) && typeof origin.id === 'string' && typeof origin.name === 'string' && typeof origin.author === 'string';
    return {
        version: 2,
        id: value.id,
        name: typeof value.name === 'string' ? value.name : 'Untitled shader',
        language: value.language,
        passes,
        updatedAt: typeof value.updatedAt === 'number' ? value.updatedAt : 0,
        ...(copied && { origin: { id: origin.id as string, name: origin.name as string, author: origin.author as string } })
    };
}
