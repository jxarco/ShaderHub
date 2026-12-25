import { readDeclarations, type Declaration } from '@/format/declarations';
import { channelPass, MAX_CHANNELS, MAX_UNIFORMS, type Language, type Pass, type Project } from '@/format/project';
import { dedupe } from './compose';
import type { InspectionCode } from './inspect';
import type { Diagnostic } from './types';

/** A pass with what its code declares already in its uniforms and channels. */
export interface ResolvedPass extends Pass {
    /** Engine code that gives each declared image the name it has in the code. */
    aliases?: string;
    /** The channels that read a volume. */
    volumes?: number[];
    /** Where each image was declared, by channel. */
    origins?: Record<number, { passId: string; line: number; name: string }>;
}

interface Owned {
    passId: string;
    declaration: Declaration;
}

const owned = (pass: Pass | undefined, language: Language): Owned[] => (pass ? readDeclarations(pass.code, language).map((declaration) => ({ passId: pass.id, declaration })) : []);

/** Removes the declarations without moving any line: the engine writes its own. */
function withoutDeclarations<T extends Pass>(pass: T, declarations: Owned[]): T {
    const code = declarations.filter(({ passId }) => passId === pass.id).reduceRight((code, { declaration: { from, to } }) => code.slice(0, from) + code.slice(to), pass.code);
    return code === pass.code ? pass : { ...pass, code };
}

/** What Common declares reaches every pass, like the rest of its code. */
function resolvePass(pass: Pass, declarations: Owned[], report?: (diagnostic: Diagnostic) => void): ResolvedPass {
    if (!declarations.length) return pass;
    const uniforms = new Map((pass.uniforms ?? []).map((uniform) => [uniform.name, uniform]));
    const channels = [...pass.channels];
    const origins: ResolvedPass['origins'] = {};
    const aliases: string[] = [];
    const names = new Set<string>();

    for (const { passId, declaration } of declarations) {
        const { kind, name, line } = declaration;
        const problem = (message: string) => report?.({ passId, line, column: 1, message });
        if (kind === 'broken') {
            if (declaration.problem) problem(declaration.problem);
            continue;
        }
        if (names.has(name)) {
            problem(`${name} is declared twice`);
            continue;
        }
        names.add(name);
        if (kind === 'value') {
            uniforms.set(name, declaration.uniform);
            if (uniforms.size > MAX_UNIFORMS) problem(`A pass can have ${MAX_UNIFORMS} uniforms`);
        } else if (channels.length >= MAX_CHANNELS) {
            problem(`A pass can read ${MAX_CHANNELS} channels, counting its images`);
        } else {
            origins[channels.length] = { passId, line, name };
            aliases.push(`#define ${name} iChannel${channels.length}`);
            channels.push(declaration.channel);
        }
    }
    return { ...withoutDeclarations(pass, declarations), uniforms: [...uniforms.values()].slice(0, MAX_UNIFORMS), channels, origins, aliases: aliases.join('\n') };
}

/** Volumes are read in another way, and only the project knows which passes are one. */
function withVolumes(pass: ResolvedPass, { passes }: Project): ResolvedPass {
    const volumes = pass.channels.flatMap((channel, i) => (passes.some(({ id, type }) => type === 'volume' && id === channelPass(channel)) ? [i] : []));
    return volumes.length ? { ...pass, volumes } : pass;
}

/** What the backends run. The mistakes in the declarations come once, even if every pass gets them from Common. */
export function resolveProject(project: Project): { project: Project; diagnostics: Diagnostic[] } {
    const { language, passes } = project;
    const common = passes.find((pass) => pass.type === 'common');
    const shared = owned(common, language);
    const diagnostics: Diagnostic[] = [];
    const resolved = passes.map((pass) => (pass === common ? withoutDeclarations(pass, shared) : withVolumes(resolvePass(pass, [...shared, ...owned(pass, language)], (diagnostic) => diagnostics.push(diagnostic)), project)));
    return { project: { ...project, passes: resolved }, diagnostics: dedupe(diagnostics) };
}

export function resolveCode({ pass, common }: InspectionCode, project: Project): InspectionCode {
    const { language } = project;
    const shared = owned(common, language);
    return { pass: withVolumes(resolvePass(pass, [...shared, ...owned(pass, language)]), project), common: common && withoutDeclarations(common, shared) };
}
