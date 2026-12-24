import type { SourcePart } from '../compose';
import { maskComments } from '../inspect';
import type { Diagnostic } from '../types';
import { calculate } from './preprocess';

/**
 * What a compute pass says with directives, because WGSL has no words for it:
 *
 *     #storage particles array<Particle, 1024>
 *     #workgroup_count update 16 1 1
 *     #dispatch_once init
 */

/** Memory that stays from one frame to the next. Passes that use the same name share it. */
export interface Storage {
    name: string;
    type: string;
    /** In bytes. */
    size: number;
    passId: string;
    line: number;
}

/** A function that a compute pass runs, in the order they are written. */
export interface EntryPoint {
    name: string;
    /** How many threads each group has. */
    groupSize: number[];
    /** How many groups, or null for as many as it takes to cover the canvas. */
    groups: number[] | null;
    once: boolean;
}

const DIRECTIVE = /^\s*#\s*(storage|workgroup_count|dispatch_once)\b\s*(.*)$/;

export interface ReadDirectives {
    parts: SourcePart[];
    storages: Storage[];
    counts: Map<string, number[]>;
    once: Set<string>;
    diagnostics: Diagnostic[];
}

/** Blanks the directives. Goes after the preprocessor, which can hide some of them. */
export function readDirectives(parts: SourcePart[]): ReadDirectives {
    const found: ReadDirectives = { parts, storages: [], counts: new Map(), once: new Set(), diagnostics: [] };
    if (!parts.some(({ text }) => /^\s*#/m.test(text))) return found;
    const types = new Layouts(parts.map(({ text }) => maskComments(text)).join('\n'));
    found.parts = parts.map(({ text, passId = '' }) => {
        const masked = maskComments(text).split('\n');
        const lines = text.split('\n').map((content, i) => {
            const [, directive, argument] = DIRECTIVE.exec(masked[i]) ?? [];
            if (!directive) return content;
            const report = (message: string) => found.diagnostics.push({ passId, line: i + 1, column: 1, message });
            const [name, ...rest] = argument.trim().split(/\s+/);
            try {
                if (!/^\w+$/.test(name)) throw new Error(`#${directive} needs a name`);
                if (directive === 'dispatch_once') {
                    found.once.add(name);
                } else if (directive === 'workgroup_count') {
                    if (!rest.length) throw new Error('#workgroup_count needs a function and how many groups to run, such as #workgroup_count update 16 1 1');
                    found.counts.set(name, [0, 1, 2].map((axis) => (rest[axis] === undefined ? 1 : Math.max(1, types.number(rest[axis])))));
                } else {
                    const type = rest.join(' ');
                    if (!type) throw new Error('#storage needs a name and a type, such as #storage particles array<vec4f, 1024>');
                    if (found.storages.some((storage) => storage.name === name)) throw new Error(`${name} is declared twice`);
                    // The buffer of a uniform needs 4 bytes at least
                    found.storages.push({ name, type, size: Math.max(4, Math.ceil(types.of(type).size / 4) * 4), passId, line: i + 1 });
                }
            } catch (error) {
                report((error as Error).message);
            }
            return '';
        });
        return { text: lines.join('\n'), passId };
    });
    return found;
}

/** The compute functions of a pass. Each one starts by reading its uniforms, which needs a change in the code but no more lines. */
export function readEntryPoints(code: string, { counts, once, parts }: ReadDirectives): { code: string; entries: EntryPoint[]; main: boolean } {
    const masked = maskComments(code);
    const types = new Layouts(parts.map(({ text }) => maskComments(text)).join('\n'));
    const starts: number[] = [];
    let main = false;
    const entries: EntryPoint[] = [];
    for (const match of masked.matchAll(/((?:@\w+\s*(?:\([^)]*\))?\s*)*)\bfn\s+(\w+)\s*\(/g)) {
        const [text, attributes, name] = match;
        const isEntry = /@compute\b/.test(attributes);
        if (!isEntry && name !== 'mainCompute') continue;
        const size = /@workgroup_size\s*\(([^)]*)\)/.exec(attributes)?.[1];
        const entry = { groups: counts.get(name) ?? null, once: once.has(name) };
        if (!isEntry) {
            main = true;
            entries.push({ name: MAIN, groupSize: [16, 16, 1], ...entry });
            continue;
        }
        const groupSize = size?.split(',').filter((axis) => axis.trim()).map((axis) => types.number(axis)) ?? [1];
        entries.push({ name, groupSize: [...groupSize, 1, 1].slice(0, 3), ...entry });
        // Its body starts after its parameters, which can have parentheses of their own
        let depth = 1;
        let at = match.index + text.length;
        for (; at < masked.length && depth > 0; at++) depth += masked[at] === '(' ? 1 : masked[at] === ')' ? -1 : 0;
        const body = masked.indexOf('{', at);
        if (body !== -1) starts.push(body + 1);
    }
    const withUniforms = starts.reduceRight((code, at) => `${code.slice(0, at)} readUniforms_();${code.slice(at)}`, code);
    return { code: withUniforms, entries, main };
}

/** What calls the mainCompute of a pass. */
export const MAIN = 'computeMain_';

interface Layout {
    size: number;
    align: number;
}

const roundUp = (value: number, to: number) => Math.ceil(value / to) * to;

/** How much memory each type takes, by the rules of WGSL. */
class Layouts {
    private readonly constants = new Map<string, string>();
    private readonly structs = new Map<string, string>();
    private readonly aliases = new Map<string, string>();

    /** Of code without comments. */
    constructor(code: string) {
        for (const [, name, value] of code.matchAll(/\bconst\s+(\w+)\s*(?::\s*\w+\s*)?=\s*([^;]+);/g)) this.constants.set(name, withoutSuffix(value));
        for (const [, name, body] of code.matchAll(/\bstruct\s+(\w+)\s*\{([^}]*)\}/g)) this.structs.set(name, body);
        for (const [, name, type] of code.matchAll(/\balias\s+(\w+)\s*=\s*([^;]+);/g)) this.aliases.set(name, type);
    }

    number(text: string): number {
        const value = Math.trunc(calculate(withoutSuffix(text), this.constants));
        if (!Number.isFinite(value)) throw new Error(`"${text.trim()}" is not a number that is known before running`);
        return value;
    }

    of(type: string, depth = 0): Layout {
        const name = type.replace(/\s+/g, '');
        if (depth > 16) throw new Error(`${name} contains itself`);
        if (/^(f32|i32|u32|atomic<[iu]32>)$/.test(name)) return { size: 4, align: 4 };
        if (name === 'f16') return { size: 2, align: 2 };
        const vector = /^vec([234])([fiuh]|<([fiu]32|f16)>)$/.exec(name);
        if (vector) return this.vector(Number(vector[1]), /h|f16/.test(vector[2]));
        const matrix = /^mat([234])x([234])([fh]|<(f32|f16)>)$/.exec(name);
        if (matrix) {
            const column = this.vector(Number(matrix[2]), /h|f16/.test(matrix[3]));
            return { size: Number(matrix[1]) * roundUp(column.size, column.align), align: column.align };
        }
        const array = /^array<(.+)>$/.exec(name);
        if (array) {
            const [element, count] = splitTop(array[1]);
            if (count === undefined) throw new Error(`${name} needs to say how many it has, such as array<${element}, 1024>`);
            const { size, align } = this.of(element, depth + 1);
            return { size: this.number(count) * roundUp(size, align), align };
        }
        const alias = this.aliases.get(name);
        if (alias) return this.of(alias, depth + 1);
        const struct = this.structs.get(name);
        if (struct === undefined) throw new Error(`There is no type called ${name}`);
        let [end, biggest] = [0, 1];
        for (const field of splitTop(struct)) {
            const [, attributes, fieldType] = /^\s*((?:@\w+\s*\([^)]*\)\s*)*)\w+\s*:\s*(.+?)\s*$/s.exec(field) ?? [];
            if (!fieldType) continue;
            const layout = this.of(fieldType, depth + 1);
            const asked = (attribute: string) => new RegExp(`@${attribute}\\s*\\(([^)]*)\\)`).exec(attributes)?.[1];
            const align = Math.max(layout.align, this.number(asked('align') ?? '1'));
            end = roundUp(end, align) + Math.max(layout.size, this.number(asked('size') ?? '0'));
            biggest = Math.max(biggest, align);
        }
        return { size: roundUp(end, biggest), align: biggest };
    }

    private vector(components: number, half: boolean): Layout {
        const unit = half ? 2 : 4;
        return { size: components * unit, align: (components === 2 ? 2 : 4) * unit };
    }
}

const withoutSuffix = (text: string) => text.replace(/(\d)[iuf]\b/g, '$1');

/** By the commas that are not inside of something. */
function splitTop(text: string): string[] {
    const parts = [''];
    let depth = 0;
    for (const char of text) {
        if (char === ',' && depth === 0) {
            parts.push('');
            continue;
        }
        depth += '<(['.includes(char) ? 1 : '>)]'.includes(char) ? -1 : 0;
        parts[parts.length - 1] += char;
    }
    return parts.filter((part) => part.trim());
}
