import { BUILTIN_IMAGES, builtinAsset, isUniformName, MICROPHONE, UNIFORM_SIZES, WEBCAM, type Channel, type Language, type Uniform, type UniformType } from './project';

/**
 * Uniforms and images that the code declares by itself. What a declaration cannot say goes in its comment:
 *
 *     uniform float speed;     // 1.0, [0.0, 5.0]
 *     uniform int mode;        // 0 {off, wrap, mirror}
 *     uniform vec3 tint;       // 1.0, 0.5, 0.2 color
 *     uniform sampler2D photo; // https://example.com/photo.png [nearest repeat]
 *     uniform samplerCube sky; // https://example.com/panorama.jpg
 *
 * In WGSL they are "var<uniform> speed : f32;", "var photo : texture_2d<f32>;" and "var sky : texture_cube<f32>;",
 * with the same comments.
 */

interface Place {
    name: string;
    /** 1-based. */
    line: number;
    /** The whole declaration, with its comment. */
    from: number;
    to: number;
    /** Just after its semicolon. */
    end: number;
}

interface Span {
    from: number;
    to: number;
}

export interface ValueDeclaration extends Place {
    kind: 'value';
    uniform: Uniform;
    /** Where the value is written, or where to write it. */
    valueAt: Span & { style: 'comment' | 'initializer' | 'new' };
    /** Where the range is written. Without it, there is one that fits the value. */
    rangeAt: Span | null;
    /** Just after the slashes of its comment. */
    commentAt: number | null;
}

export interface ImageDeclaration extends Place {
    kind: 'image';
    channel: NonNullable<Channel>;
}

export interface BrokenDeclaration extends Place {
    kind: 'broken';
    problem: string;
}

export type Declaration = ValueDeclaration | ImageDeclaration | BrokenDeclaration;

const TYPES: Record<Language, Record<string, UniformType | 'image' | 'cubemap' | 'volume'>> = {
    glsl: { float: 'float', int: 'int', bool: 'bool', vec2: 'vec2', vec3: 'vec3', vec4: 'vec4', sampler2D: 'image', samplerCube: 'cubemap', sampler3D: 'volume' },
    wgsl: {
        f32: 'float', i32: 'int', bool: 'bool', vec2f: 'vec2', vec3f: 'vec3', vec4f: 'vec4',
        'vec2<f32>': 'vec2', 'vec3<f32>': 'vec3', 'vec4<f32>': 'vec4', 'texture_2d<f32>': 'image', 'texture_cube<f32>': 'cubemap', 'texture_3d<f32>': 'volume'
    }
};
/** What a declaration looks like in each language, up to its semicolon. */
const PATTERNS: Record<Language, RegExp> = {
    glsl: /^[ \t]*uniform\s+(?:(?:lowp|mediump|highp)\s+)?(?<type>\w+)\s+(?<name>\w+)\s*(?:=\s*(?<initial>[^;]+))?;/,
    wgsl: /^[ \t]*var\s*(?:<\s*uniform\s*>\s*)?(?<name>\w+)\s*:\s*(?<type>texture_(?:2d|3d|cube)\s*<\s*f32\s*>|(?<=<\s*uniform\s*>\s*\w+\s*:\s*)[\w<>\s]+?)\s*;/
};

const NUMBER = String.raw`[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?f?`;
const NUMBERS = new RegExp(String.raw`${NUMBER}(?:\s*,\s*${NUMBER})*`);
const VALUE = new RegExp(String.raw`^\s*(?<value>true\b|false\b|${NUMBERS.source}(?![\w.]))`);
const RANGE = new RegExp(String.raw`\[\s*(${NUMBER})\s*,\s*(${NUMBER})\s*(?:,\s*(${NUMBER})\s*)?\]`);
/** What can go after the equals sign. */
const CONSTANT = new RegExp(String.raw`^\s*(?:[iu]?vec\d\s*\(\s*)?(true|false|${NUMBERS.source})\s*\)?\s*$`);
const BUILT_IN = /^(iTime|iTimeDelta|iFrame|iRefreshRate|iResolution|iDate|iMouse|iScene|iChannel\d+)$/;

const toNumbers = (text: string) => (/^(true|false)$/.test(text) ? [Number(text === 'true')] : [...text.matchAll(new RegExp(NUMBER, 'g'))].map(([number]) => parseFloat(number)));

/** A range that fits a value, when nobody gave one. */
function rangeFor(type: UniformType, value: number[], labels?: string[]): [number, number] {
    if (labels) return [0, labels.length - 1];
    if (type === 'bool' || type === 'color') return [0, 1];
    const biggest = Math.max(...value.map(Math.abs));
    const limit = type === 'int' ? Math.max(10, biggest * 2) : biggest > 1 ? Number((biggest * 2).toPrecision(2)) : 1;
    return [value.some((number) => number < 0) ? -limit : 0, limit];
}

const VIDEO = /\.(mp4|webm|ogv|mov)$/i;
const SOUND = /\.(mp3|ogg|oga|wav|m4a|aac|flac|opus)$/i;

const ADDRESS = /^(https?:\/\/[^\s/]+|data:image\/)/i;

/** Says what to read: an address, or the name of something that has none. The options can go in any order. */
function readImage(source: string): NonNullable<Channel> | string {
    const [, address = '', options = ''] = /^\s*(\S*)(?:\s*\[([^\]]*)\])?/.exec(source) ?? [];
    const words = options.toLowerCase().split(/[\s,]+/);
    if (address === 'keyboard') return { kind: 'keyboard' };
    if (address === MICROPHONE) return { kind: 'sound', asset: MICROPHONE };
    if (address === WEBCAM) return { kind: 'video', asset: WEBCAM, filter: 'linear', wrap: 'clamp' };
    const asset = Object.hasOwn(BUILTIN_IMAGES, address) ? builtinAsset(address as keyof typeof BUILTIN_IMAGES) : address;
    if (!asset) return 'Write where the image is after the declaration, such as // https://example.com/photo.png';
    if (asset === address && !ADDRESS.test(address)) return `"${address}" is not an address. It has to start with https://`;
    const path = address.replace(/[?#].*$/, '');
    if (SOUND.test(path)) return { kind: 'sound', asset };
    return {
        kind: VIDEO.test(path) ? 'video' : 'texture',
        asset,
        // Images get smaller than they are all the time, so mipmaps unless something else is asked for
        filter: words.includes('nearest') ? 'nearest' : words.includes('linear') && !words.includes('mipmap') ? 'linear' : 'mipmap',
        wrap: words.includes('clamp') ? 'clamp' : 'repeat'
    };
}

function readCubemap(source: string): NonNullable<Channel> | string {
    const [asset] = /\S*/.exec(source.trimStart())!;
    if (!asset) return 'Write where the cubemap is after the declaration, such as // https://example.com/panorama.jpg';
    if (!ADDRESS.test(asset)) return `"${asset}" is not an address. It has to start with https://`;
    const [, extension] = /\.(hdr|exr)$/i.exec(asset.replace(/[?#].*$/, '')) ?? [];
    if (extension) return `.${extension.toLowerCase()} images do not work yet. Use the same one as .jpg or .png`;
    return { kind: 'cubemap', asset };
}

/** Every declaration of a code, in order. The ones inside of a comment do not count. */
export function readDeclarations(code: string, language: Language): Declaration[] {
    const mark = language === 'glsl' ? 'uniform' : 'var';
    if (!code.includes(mark)) return [];
    const masked = maskBlocks(code);
    const found: Declaration[] = [];
    let from = 0;
    let depth = 0;
    code.split('\n').forEach((text, i) => {
        const clean = masked.slice(from, from + text.length);
        const match = depth === 0 ? PATTERNS[language].exec(clean) : null;
        if (match) found.push(...readLine(match, text, from, i + 1, language));
        for (const char of clean.replace(/\/\/.*/, '')) depth += char === '{' ? 1 : char === '}' ? -1 : 0;
        from += text.length + 1;
    });
    return found;
}

/** Blanks out block comments. The ones of a line stay, because they are read. */
const maskBlocks = (code: string) => code.replace(/\/\/.*|\/\*[\s\S]*?(\*\/|$)/g, (comment) => (comment.startsWith('//') ? comment : comment.replace(/[^\n]/g, ' ')));

function readLine(match: RegExpExecArray, text: string, start: number, line: number, language: Language): Declaration[] {
    const { name, initial } = match.groups!;
    const typeName = match.groups!.type.replace(/\s+/g, '');
    const end = match[0].length;
    const indent = text.length - text.trimStart().length;
    // Its comment is the one that comes right after it
    const slashes = /^\s*\/\//.test(text.slice(end)) ? text.indexOf('//', end) : -1;
    const place: Place = { name, line, from: start + indent, to: start + (slashes === -1 ? end : text.trimEnd().length), end: start + end };
    const type = Object.hasOwn(TYPES[language], typeName) ? TYPES[language][typeName] : undefined;
    if (!type) {
        // GLSL accepts any type here. WGSL needs a binding, which nobody can write
        return language === 'glsl' ? [] : [{ ...place, kind: 'broken', problem: `A uniform cannot be ${typeName}. Use f32, i32, bool, vec2f, vec3f or vec4f` }];
    }
    if (BUILT_IN.test(name)) return [{ ...place, kind: 'broken', problem: '' }];
    if (!isUniformName(name)) return [{ ...place, kind: 'broken', problem: `"${name}" cannot be the name of a uniform` }];

    const at = slashes === -1 ? end : slashes + 2;
    const comment = slashes === -1 ? '' : text.slice(at);

    if (type === 'volume') return [{ ...place, kind: 'broken', problem: 'A volume is read through a channel. Choose a Volume pass in one of them, and use its iChannel here' }];
    if (type === 'image' || type === 'cubemap') {
        const read = type === 'image' ? readImage(comment) : readCubemap(comment);
        if (typeof read === 'string') return [{ ...place, kind: 'broken', problem: read }];
        return [{ ...place, kind: 'image', channel: read }];
    }

    const written = VALUE.exec(comment);
    const constant = initial ? CONSTANT.exec(initial) : null;
    if (initial && !constant) return [{ ...place, kind: 'broken', problem: `The value of ${name} has to be a number. Calculate it in the code instead` }];
    const range = RANGE.exec(comment);
    const labels = /\{([^}]*)\}/.exec(comment)?.[1].split(',').map((label) => label.trim()).filter(Boolean);
    const isColor = type === 'vec3' && /\bcolou?r\b/i.test(comment);
    const size = UNIFORM_SIZES[type];

    const source = constant?.[1] ?? written?.groups!.value ?? '';
    const numbers = toNumbers(source);
    const low = range ? parseFloat(range[1]) : 0;
    const high = range ? parseFloat(range[2]) : Infinity;
    // One number is for every component, as in vec3(1.0)
    const value = Array.from({ length: size }, (_, i) => numbers[i] ?? (numbers.length === 1 ? numbers[0] : Math.min(high, Math.max(low, isColor ? 1 : 0))));
    const [min, max] = range ? [low, high] : rangeFor(isColor ? 'color' : type, value, labels?.length ? labels : undefined);
    const uniform: Uniform = { name, type: isColor ? 'color' : type, value, min, max };
    if (range?.[3]) uniform.step = parseFloat(range[3]);
    else if (type === 'int' || type === 'bool') uniform.step = 1;
    if (type === 'int' && labels?.length) uniform.labels = labels;

    const initialAt = initial ? start + match[0].lastIndexOf(initial) : 0;
    const valueStart = start + at + comment.length - comment.trimStart().length;
    const valueAt: ValueDeclaration['valueAt'] = constant
        ? { from: initialAt, to: initialAt + initial.trimEnd().length, style: 'initializer' }
        : written
          ? { from: valueStart, to: valueStart + written.groups!.value.length, style: 'comment' }
          : slashes === -1
            ? { from: start + end, to: start + end, style: 'new' }
            : { from: valueStart, to: valueStart, style: 'comment' };
    return [{ ...place, kind: 'value', uniform, valueAt, rangeAt: range ? { from: start + at + range.index, to: start + at + range.index + range[0].length } : null, commentAt: slashes === -1 ? null : start + at }];
}



// Writing them back

/** Enough decimals to move smoothly in a range, and none to spare. */
function decimals({ min, max, step, type }: Uniform): number {
    if (type === 'int' || type === 'bool') return 0;
    const smallest = step ?? (Math.abs(max - min) / 1000 || 0.001);
    return Math.min(6, Math.max(type === 'color' ? 3 : 1, Math.ceil(-Math.log10(smallest) - 1e-9)));
}

function writeNumber(value: number, uniform: Uniform): string {
    if (uniform.type === 'bool') return String(value !== 0);
    if (uniform.type === 'int') return String(Math.round(value));
    const text = String(Number(value.toFixed(decimals(uniform))));
    return /[.e]/.test(text) ? text : `${text}.0`;
}

const writeRange = (uniform: Uniform) => {
    const limits = [uniform.min, uniform.max, ...(uniform.step && !['int', 'bool'].includes(uniform.type) ? [uniform.step] : [])];
    return `[${limits.map((number) => writeNumber(number, { ...uniform, min: 0, max: 0, step: 1e-6 })).join(', ')}]`;
};

export interface Edit {
    from: number;
    to: number;
    insert: string;
}

const hasOwnRange = ({ type, labels }: Uniform) => type !== 'bool' && type !== 'color' && !labels;

/** The part of the code that says the value. The first time, it also leaves the range written: it would change with the value. */
export function editValue(declaration: ValueDeclaration, value: number[], language: Language): Edit {
    const { uniform, valueAt, rangeAt } = declaration;
    const { from, to, style } = valueAt;
    const numbers = value.map((number) => writeNumber(number, uniform)).join(', ');
    if (style === 'initializer') return { from, to, insert: value.length > 1 && language === 'glsl' ? `vec${value.length}(${numbers})` : numbers };
    const range = !rangeAt && hasOwnRange(uniform) ? `, ${writeRange(uniform)}` : '';
    if (style === 'new') return { from, to, insert: ` // ${numbers}${range}${uniform.type === 'color' ? ' color' : ''}` };
    // Next to something that was already there
    return { from, to, insert: `${numbers}${range}${from === to ? ' ' : ''}` };
}

export function editRange(declaration: ValueDeclaration, limits: Pick<Uniform, 'min' | 'max' | 'step'>, language: Language): Edit {
    const { rangeAt, valueAt, commentAt, end } = declaration;
    const uniform = { ...declaration.uniform, ...limits };
    const range = writeRange(uniform);
    if (rangeAt) return { ...rangeAt, insert: range };
    if (valueAt.style !== 'initializer') return editValue({ ...declaration, uniform }, uniform.value, language);
    return commentAt === null ? { from: end, to: end, insert: ` // ${range}` } : { from: commentAt, to: commentAt, insert: ` ${range}` };
}

/** Where a new line goes: after the last declaration, or at the start. */
export function insertDeclaration(code: string, declarations: Declaration[], text: string): Edit {
    const last = declarations.at(-1);
    if (last) {
        const lineEnd = code.indexOf('\n', last.to);
        const at = lineEnd === -1 ? code.length : lineEnd;
        return { from: at, to: at, insert: `\n${text}` };
    }
    return { from: 0, to: 0, insert: code.startsWith('\n') ? `${text}\n` : `${text}\n\n` };
}

/** Its whole line, or only the declaration when it shares the line. */
export function removeDeclaration(code: string, { from, to }: Declaration): Edit {
    const start = code.lastIndexOf('\n', from - 1) + 1;
    const alone = !code.slice(start, from).trim() && /^[ \t]*(\n|$)/.exec(code.slice(to));
    return alone ? { from: start, to: to + alone[0].length, insert: '' } : { from, to, insert: '' };
}

/** A new declaration, ready to go on a line of its own. */
export function writeDeclaration(uniform: Uniform, language: Language): string {
    const { name, type, value } = uniform;
    const names = Object.entries(TYPES[language]);
    const typeName = names.find(([, known]) => known === (type === 'color' ? 'vec3' : type))![0];
    const code = language === 'glsl' ? `uniform ${typeName} ${name};` : `var<uniform> ${name} : ${typeName};`;
    const range = hasOwnRange(uniform) ? `, ${writeRange(uniform)}` : '';
    return `${code} // ${value.map((number) => writeNumber(number, uniform)).join(', ')}${range}${type === 'color' ? ' color' : ''}`;
}

const PICTURES: Record<Language, Record<'image' | 'cubemap', string>> = {
    glsl: { image: 'sampler2D', cubemap: 'samplerCube' },
    wgsl: { image: 'texture_2d<f32>', cubemap: 'texture_cube<f32>' }
};
export const writeImage = (name: string, source: string, language: Language, kind: 'image' | 'cubemap' = 'image') =>
    `${language === 'glsl' ? `uniform ${PICTURES.glsl[kind]} ${name};` : `var ${name} : ${PICTURES.wgsl[kind]};`} // ${source}`;
