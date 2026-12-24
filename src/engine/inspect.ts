import { isDrawable, outputPass, type Language, type Pass, type Project } from '@/format/project';
import { resolveCode } from './declared';

/**
 * Finds what to inspect in the code of a pass, and builds copies of that code that also record its value.
 * It never needs to know the type: backends try each one and the compiler decides.
 */

export interface Range {
    from: number;
    to: number;
}

export interface InspectTarget extends Range {
    passId: string;
}

export interface InspectionCode {
    pass: Pass;
    common?: Pass;
}

export interface InspectionRequest {
    /** The pass that runs the code. Differs from the target when that is in Common. */
    passId: string;
    stage: 'vertex' | 'fragment';
    expression: string;
    /** The same code without the inspection. */
    original: InspectionCode;
    /** Places where the value could be recorded, best first. Each one receives the function to call. */
    variants: ((call: string) => InspectionCode)[];
}

/** Blanks out comments without moving anything. */
export const maskComments = (code: string) => code.replace(/\/\*[\s\S]*?(\*\/|$)|\/\/.*/g, (comment) => comment.replace(/[^\n]/g, ' '));

const NOT_VALUES = new Set(
    `alias break case const const_assert continue continuing default diagnostic discard do else enable false flat fn for highp if in inout let loop
    lowp mediump out override precision return struct switch true uniform var void while`.split(/\s+/)
);
const TYPE_NAME = /^(array|atomic|bool|f16|f32|i32|u32|float|int|uint|ptr|sampler\w*|texture_\w+|[biu]?vec[234][fhiu]?|mat[234](x[234])?[fh]?|VertexInput|Varyings|MouseData|SceneData)$/;
/** Built-in textures and samplers: they are read through functions and have no value of their own. */
const RESOURCE_NAME = /^(iChannel\d|(nearest|bilinear|trilinear)(Repeat)?Sampler)$/;

/** The images that the code declares, which are the same. */
const DECLARED_IMAGE = /\buniform\s+(?:\w+\s+)?sampler\w+\s+(\w+)|\bvar\s+(\w+)\s*:\s*texture_/g;

/** Names, with their fields, that can be inspected: "uv", "in.normal". Not types, keywords, calls or textures. */
export function inspectableNames(code: string): Range[] {
    const masked = maskComments(code);
    const functions = findFunctions(masked);
    const images = new Set([...masked.matchAll(DECLARED_IMAGE)].map(([, glsl, wgsl]) => glsl ?? wgsl));
    const ranges: Range[] = [];
    for (const match of masked.matchAll(/(?<![\w.#@])[A-Za-z_]\w*(\s*\.\s*[A-Za-z_]\w*)*/g)) {
        const [text] = match;
        const from = match.index;
        const to = from + text.length;
        const root = /^\w+/.exec(text)![0];
        if (TYPE_NAME.test(root) || RESOURCE_NAME.test(root) || images.has(root) || (NOT_VALUES.has(root) && root === text) || /^\s*\(/.test(masked.slice(to))) continue;
        if (functions.some((fn) => from >= fn.from && to <= fn.to && !(from < fn.body && root === fn.name))) ranges.push({ from, to });
    }
    return ranges;
}

/** The selected text, or the name under the cursor up to the field the cursor is on. */
export function expressionAt(code: string, { from, to }: Range): Range | null {
    if (from !== to) {
        const text = code.slice(from, to);
        const trimmed = { from: from + text.length - text.trimStart().length, to: to - text.length + text.trimEnd().length };
        return trimmed.from < trimmed.to ? trimmed : null;
    }
    const name = inspectableNames(code).find((range) => from >= range.from && from <= range.to);
    if (!name) return null;
    const rest = /^\w*/.exec(code.slice(from, name.to))![0];
    return { from: name.from, to: Math.max(from + rest.length, name.from + /^\w+/.exec(code.slice(name.from))![0].length) };
}

interface FunctionRange extends Range {
    name: string;
    /** Just after the opening brace. */
    body: number;
}

function findFunctions(masked: string): FunctionRange[] {
    const functions: FunctionRange[] = [];
    let depth = 0;
    let start = 0;
    let open = 0;
    for (let i = 0; i < masked.length; i++) {
        const char = masked[i];
        if (char === '{' && depth++ === 0) open = i;
        else if (char === ';' && depth === 0) start = i + 1;
        else if (char === '}' && depth > 0 && --depth === 0) {
            const header = masked.slice(start, open);
            const name = /\bfn\s+(\w+)/.exec(header)?.[1] ?? /(\w+)\s*\([^()]*\)\s*$/.exec(header)?.[1];
            if (name) functions.push({ name, from: start, body: open + 1, to: i + 1 });
            start = i + 1;
        }
    }
    return functions;
}

/** Where the value can be recorded, best first: after a statement that sets it, before one that uses it. */
function recordingPoints(masked: string, fn: FunctionRange, { from, to }: Range): number[] {
    if (from < fn.body) return [fn.body]; // A parameter

    let start = fn.body;
    let end = fn.to - 1;
    let brackets = 0;
    for (let i = fn.body; i < fn.to; i++) {
        const char = masked[i];
        if (char === '(' || char === '[') brackets++;
        else if (char === ')' || char === ']') brackets--;
        else if (brackets <= 0 && (char === ';' || char === '{' || char === '}')) {
            brackets = 0;
            if (i >= to) {
                end = char === '}' ? i : i + 1;
                break;
            }
            start = i + 1;
        }
    }
    // Code before a switch label would never run
    start += /^\s*(case\b[^:{]*|default\s*):/.exec(masked.slice(start, from))?.[0].length ?? 0;

    const rest = masked.slice(to, end);
    const assigned = /^\s*((\.\s*\w+|\[[^\]]*\])\s*)*(:[^=;]+)?([-+*/%&|^]|<<|>>)?=(?!=)/.test(rest) || /^\s*(\+\+|--)/.test(rest);
    const declared = /^\s*(:[^=;]+)?;/.test(rest) && /^\s*(var\b.*|[\w\s]*\b\w+\s+)$/s.test(masked.slice(start, from)) && !/^\s*return\b/.test(masked.slice(start, from));
    const looping = /^\s*for\b/.test(masked.slice(start, from));
    return assigned || declared || looping ? [end, start] : [start, end];
}

/** Null when the target is not inside a function. */
export function createInspection(project: Project, target: InspectTarget): InspectionRequest | null {
    const owner = project.passes.find((pass) => pass.id === target.passId);
    if (!owner || target.to > owner.code.length) return null;
    const masked = maskComments(owner.code);
    const fn = findFunctions(masked).find(({ from, to }) => target.from >= from && target.to <= to);
    const expression = masked.slice(target.from, target.to).replace(/\s+/g, ' ').trim();
    if (!fn || !expression) return null;

    const common = project.passes.find((pass) => pass.type === 'common');
    const calls = new RegExp(`\\b${fn.name}\\s*\\(`);
    const host = isDrawable(owner) ? owner : (project.passes.findLast((pass) => isDrawable(pass) && calls.test(maskComments(pass.code))) ?? outputPass(project));
    // A compute pass has no pixels to look at
    if (!host || host.type === 'compute') return null;

    return {
        passId: host.id,
        stage: host.type === 'mesh' && fn.name === 'mainVertex' ? 'vertex' : 'fragment',
        expression,
        original: resolveCode({ pass: host, common }, project.language),
        variants: recordingPoints(masked, fn, target).map((at) => (call) => {
            // No line breaks, so the rest of the code keeps its line numbers
            const code = `${owner.code.slice(0, at)} ${call}(${expression}); ${owner.code.slice(at)}`;
            return resolveCode(owner === host ? { pass: { ...host, code }, common } : { pass: host, common: { ...owner, code } }, project.language);
        })
    };
}

export interface ValueType {
    name: string;
    kind: 'float' | 'int' | 'uint' | 'bool';
    components: 1 | 2 | 3 | 4;
}

const SIZES = [1, 3, 2, 4] as const;
const NAMES: Record<Language, Record<ValueType['kind'], (size: number) => string>> = {
    wgsl: {
        float: (size) => (size === 1 ? 'f32' : `vec${size}f`),
        int: (size) => (size === 1 ? 'i32' : `vec${size}i`),
        uint: (size) => (size === 1 ? 'u32' : `vec${size}u`),
        bool: (size) => (size === 1 ? 'bool' : `vec${size}<bool>`)
    },
    glsl: {
        float: (size) => (size === 1 ? 'float' : `vec${size}`),
        int: (size) => (size === 1 ? 'int' : `ivec${size}`),
        uint: (size) => (size === 1 ? 'uint' : `uvec${size}`),
        bool: (size) => (size === 1 ? 'bool' : `bvec${size}`)
    }
};

/** Everything that can be shown, most common first. */
export const valueTypes = (language: Language): ValueType[] =>
    (['float', 'int', 'uint', 'bool'] as const).flatMap((kind) => SIZES.map((components) => ({ name: NAMES[language][kind](components), kind, components })));

/** The function that records a value of this type. */
export const recorder = ({ kind, components }: ValueType) => `inspect_${kind}${components}`;

/** Written where nothing was recorded. No real value gets close to it. */
export const EMPTY_VALUE = -1e30;
export const isEmptyValue = (values: ArrayLike<number>) => values[0] < EMPTY_VALUE / 10;

/** Size of the checkerboard shown where there is no value, in CSS pixels. */
export const CHECKER_CELL = 8;

export const INSPECT_MODES = ['direct', 'signed', 'fract', 'length'] as const;
export type InspectMode = (typeof INSPECT_MODES)[number];
