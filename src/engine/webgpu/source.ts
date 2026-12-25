import { DEFAULT_VOLUME_SIZE, MAX_CHANNELS, MAX_UNIFORMS, UNIFORM_SIZES, type Pass, type UniformType } from '@/format/project';
import { compose, declaresVaryings, type ComposedSource, type SourcePart } from '../compose';
import type { ResolvedPass } from '../declared';
import { EMPTY_VALUE, recorder, valueTypes, type InspectionCode, type InspectionRequest } from '../inspect';
import type { Diagnostic } from '../types';
import { AROUND_SLICE } from '../volume';
import { MAIN, readDirectives, readEntryPoints, type EntryPoint, type Storage } from './compute';
import { preprocess } from './preprocess';

/** Every uniform gets its own slot in one buffer, so user code can use plain names such as iTime. */
export const UNIFORM_SLOT = 256;
export const UNIFORMS = [
    { name: 'iTime', type: 'f32', size: 4 },
    { name: 'iTimeDelta', type: 'f32', size: 4 },
    { name: 'iFrame', type: 'i32', size: 4 },
    { name: 'iRefreshRate', type: 'i32', size: 4 },
    { name: 'iResolution', type: 'vec2f', size: 8 },
    { name: 'iDate', type: 'vec4f', size: 16 },
    { name: 'iMouse', type: 'MouseData', size: 40 },
    // For the engine. See placeSlice
    { name: 'slice_', type: 'vec4f', size: 16 },
    // Last on purpose: it does not fit in one slot
    { name: 'iScene', type: 'SceneData', size: 272 }
] as const;

export const FIRST_CHANNEL = UNIFORMS.length;
export const FIRST_SAMPLER = FIRST_CHANNEL + MAX_CHANNELS;
export const SAMPLERS = ['nearestSampler', 'bilinearSampler', 'trilinearSampler', 'nearestRepeatSampler', 'bilinearRepeatSampler', 'trilinearRepeatSampler'] as const;
/** The uniforms of the pass share one binding: there are not enough for one each. */
export const CUSTOM_UNIFORMS = FIRST_SAMPLER + SAMPLERS.length;
/** Where a compute pass writes its picture, and a volume its voxels. */
export const SCREEN = CUSTOM_UNIFORMS + 1;

const PRELUDE = `struct MouseData {
    pos : vec2f,
    start : vec2f,
    delta : vec2f,
    press : f32,
    click : f32,
    scroll : f32,
}
struct SceneData {
    model : mat4x4f,
    view : mat4x4f,
    projection : mat4x4f,
    viewProjection : mat4x4f,
    cameraPos : vec3f,
}
${UNIFORMS.map(({ name, type }, i) => `@group(0) @binding(${i}) var<uniform> ${name} : ${type};`).join('\n')}
${SAMPLERS.map((name, i) => `@group(0) @binding(${FIRST_SAMPLER + i}) var ${name} : sampler;`).join('\n')}`;

/** The shape of what a channel reads, which is part of its type. */
export type Shape = '2d' | 'cube' | '3d';
const shapesOf = (pass: ResolvedPass) => Array.from({ length: MAX_CHANNELS }, (_, i): Shape => (pass.channels[i]?.kind === 'cubemap' ? 'cube' : pass.volumes?.includes(i) ? '3d' : '2d'));
const channels = (shapes: Shape[]) => shapes.map((shape, i) => `@group(0) @binding(${FIRST_CHANNEL + i}) var iChannel${i} : texture_${shape}<f32>;`).join('\n');

const KEYBOARD: Record<string, string> = {
    keyDown: 'fn keyDown(keys : texture_2d<f32>, code : i32) -> f32 { return textureLoad(keys, vec2i(code, 0), 0).x; }',
    keyPressed: 'fn keyPressed(keys : texture_2d<f32>, code : i32) -> f32 { return textureLoad(keys, vec2i(code, 1), 0).x; }',
    keyState: 'fn keyState(keys : texture_2d<f32>, code : i32) -> f32 { return textureLoad(keys, vec2i(code, 2), 0).x; }'
};
/** Unless the code already has its own. */
const keyboard = (pass: Pass, user: SourcePart[]) =>
    pass.channels.some((channel) => channel?.kind === 'keyboard') ? Object.keys(KEYBOARD).filter((name) => !user.some(({ text }) => new RegExp(`\\bfn\\s+${name}\\b`).test(text))).map((name) => KEYBOARD[name]).join('\n') : '';

const UNIFORM_TYPES: Record<UniformType, string> = { float: 'f32', int: 'i32', bool: 'bool', vec2: 'vec2f', vec3: 'vec3f', vec4: 'vec4f', color: 'vec3f' };

/**
 * Every entry point starts by copying the uniforms of the pass to variables with plain names.
 * The compiler can no longer tell that they are the same for every pixel, so that check is turned off.
 */
function customUniforms({ uniforms = [] }: Pass): { directives: string; code: string } {
    if (!uniforms.length) return { directives: '', code: 'fn readUniforms_() {}' };
    const read = (type: UniformType, from: string) => ({ int: `i32(${from}.x)`, bool: `${from}.x > 0.5` })[type as string] ?? `${from}.${'xyzw'.slice(0, UNIFORM_SIZES[type])}`;
    return {
        directives: 'diagnostic(off, derivative_uniformity);',
        code: [
            `@group(0) @binding(${CUSTOM_UNIFORMS}) var<uniform> uniforms_ : array<vec4f, ${MAX_UNIFORMS}>;`,
            ...uniforms.map(({ name, type }) => `var<private> ${name} : ${UNIFORM_TYPES[type]};`),
            `fn readUniforms_() { ${uniforms.map(({ name, type }, i) => `${name} = ${read(type, `uniforms_[${i}]`)};`).join(' ')} }`
        ].join('\n')
    };
}

const VERTEX_INPUT = `struct VertexInput {
    @location(0) position : vec3f,
    @location(1) normal : vec3f,
    @location(2) uv : vec2f,
    @location(3) tangent : vec4f,
}`;

const VARYINGS = `struct Varyings {
    @builtin(position) position : vec4f,
    @location(0) worldPos : vec3f,
    @location(1) normal : vec3f,
    @location(2) texcoord : vec2f,
}`;

// Pass textures keep the bottom of the image in their first row, hence the flipped y
const FULLSCREEN_MAIN = `struct FullscreenVaryings_ {
    @builtin(position) position : vec4f,
    @location(0) uv : vec2f,
}
@vertex fn vertexMain_(@builtin(vertex_index) index : u32) -> FullscreenVaryings_ {
    let p = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return FullscreenVaryings_(vec4f(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0), p);
}
@fragment fn fragmentMain_(v : FullscreenVaryings_) -> @location(0) vec4f {
    readUniforms_();
    return mainImage(v.uv, v.uv * iResolution);
}`;

const MESH_MAIN = `@vertex fn vertexMain_(v : VertexInput) -> Varyings {
    readUniforms_();
    var o = mainVertex(v);
    o.position.y = -o.position.y;
    return o;
}
// The second output says that the model is there, whatever alpha the code gives
struct Drawn_ {
    @location(0) color : vec4f,
    @location(1) coverage : f32,
}
@fragment fn fragmentMain_(v : Varyings) -> Drawn_ {
    readUniforms_();
    return Drawn_(mainFragment(v), 1.0);
}`;

const COMPUTE_MAIN = `@compute @workgroup_size(16, 16) fn ${MAIN}(@builtin(global_invocation_id) id : vec3u) {
    readUniforms_();
    mainCompute(id);
}`;

const VOLUME_GROUP = 4;
const volumeMain = (size: number) => `@compute @workgroup_size(${VOLUME_GROUP}, ${VOLUME_GROUP}, ${VOLUME_GROUP}) fn ${MAIN}(@builtin(global_invocation_id) id : vec3u) {
    readUniforms_();
    textureStore(volume_, id, mainVolume((vec3f(id) + 0.5) / ${size}.0, vec3i(id)));
}`;

const FULLSCREEN_VERTEX = FULLSCREEN_MAIN.slice(0, FULLSCREEN_MAIN.indexOf('@fragment'));

// Recording functions. The value goes in the first components and the rest stay at 0
const RECORDERS = `var<private> inspected_ : vec4f;
var<private> recorded_ : bool;
${
    valueTypes('wgsl')
        .map((type) => {
            const { name, components } = type;
            const value = ['vec4f(f32(v), 0.0, 0.0, 0.0)', 'vec4f(vec2f(v), 0.0, 0.0)', 'vec4f(vec3f(v), 0.0)', 'vec4f(v)'][components - 1];
            return `fn ${recorder(type)}(v : ${name}) { inspected_ = ${value}; recorded_ = true; }`;
        })
        .join('\n')
}`;

const INSPECT_FULLSCREEN = `${FULLSCREEN_VERTEX}@fragment fn fragmentMain_(v : FullscreenVaryings_) -> @location(0) vec4f {
    readUniforms_();
    _ = mainImage(v.uv, v.uv * iResolution);
    if (!recorded_) { discard; }
    return inspected_;
}`;

/** Where a pixel of the canvas falls in the slice that is being shown. */
const IN_SLICE = `fn inSlice_(uv : vec2f) -> vec3f { return vec3f((uv - 0.5) * slice_.xy + 0.5, slice_.z); }
fn isOutside_(p : vec3f) -> bool { return any(p < vec3f(0.0)) || any(p >= vec3f(1.0)); }`;

const inspectVolume = (size: number) => `${IN_SLICE}
${FULLSCREEN_VERTEX}@fragment fn fragmentMain_(v : FullscreenVaryings_) -> @location(0) vec4f {
    readUniforms_();
    let at = inSlice_(v.uv);
    if (isOutside_(at)) { discard; }
    // The same voxels that the pass fills, so the values are the ones it gets
    let voxel = vec3i(at * ${size}.0);
    _ = mainVolume((vec3f(voxel) + 0.5) / ${size}.0, voxel);
    if (!recorded_) { discard; }
    return inspected_;
}`;

const INSPECT_FRAGMENT = `${MESH_MAIN.slice(0, MESH_MAIN.indexOf('// The second output'))}@fragment fn fragmentMain_(v : Varyings) -> @location(0) vec4f {
    readUniforms_();
    _ = mainFragment(v);
    if (!recorded_) { discard; }
    return inspected_;
}`;

// Values from the vertex stage travel in two extra varyings
const VERTEX_VARYINGS = 'struct Varyings { @location(14) recorded_ : f32, @location(15) inspected_ : vec4f,';
const INSPECT_VERTEX = `@vertex fn vertexMain_(v : VertexInput) -> Varyings {
    readUniforms_();
    var o = mainVertex(v);
    o.position.y = -o.position.y;
    o.recorded_ = select(0.0, 1.0, recorded_);
    o.inspected_ = inspected_;
    return o;
}
@fragment fn fragmentMain_(v : Varyings) -> @location(0) vec4f {
    if (v.recorded_ < 0.5) { discard; }
    return v.inspected_;
}`;

export interface Size {
    width: number;
    height: number;
}

/** Everything that a pipeline needs to know about its code. */
export interface WgslModule {
    code: string;
    /** By channel. */
    shapes: Shape[];
    storages: Storage[];
    /** What a compute pass runs, or a volume. */
    entries: EntryPoint[];
}

export interface WgslSource extends ComposedSource, WgslModule {
    /** Mistakes in the directives. The code is not worth compiling until they are gone. */
    diagnostics: Diagnostic[];
}

/** Names that the code can use for the size of the canvas where WGSL needs a constant. */
export const SCREEN_SIZE = /\bSCREEN_(WIDTH|HEIGHT)\b/;

const sizeOf = ({ size = DEFAULT_VOLUME_SIZE }: Pass) => size;

function readParts({ pass, common }: { pass: ResolvedPass; common?: Pass }, { width, height }: Size) {
    const { parts, diagnostics } = preprocess(
        [{ text: pass.aliases ?? '' }, ...(common ? [{ text: common.code, passId: common.id }] : []), { text: pass.code, passId: pass.id }],
        { SCREEN_WIDTH: width, SCREEN_HEIGHT: height, ...(pass.type === 'volume' && { VOLUME_SIZE: sizeOf(pass) }) }
    );
    const read = readDirectives(parts);
    return { ...read, diagnostics: [...diagnostics, ...read.diagnostics] };
}

function engineCode(pass: Pass, user: SourcePart[], storages: Storage[], filling = false): string {
    const { directives, code } = customUniforms(pass);
    const compute = pass.type === 'compute';
    const parts = [
        compute || filling ? '' : directives,
        PRELUDE,
        channels(shapesOf(pass)),
        code,
        keyboard(pass, user),
        // Only compute passes can write in it
        ...storages.map(({ name, type }, i) => `@group(1) @binding(${i}) var<storage, ${compute ? 'read_write' : 'read'}> ${name} : ${type};`)
    ];
    if (compute) parts.push(`@group(0) @binding(${SCREEN}) var screen : texture_storage_2d<rgba16float, write>;`);
    if (filling) parts.push(`@group(0) @binding(${SCREEN}) var volume_ : texture_storage_3d<rgba16float, write>;`);
    if (pass.type === 'mesh') {
        parts.push(VERTEX_INPUT);
        if (!user.some(({ text }) => declaresVaryings(text))) parts.push(VARYINGS);
    }
    return parts.join('\n');
}

export function composeWgsl(pass: Pass, common: Pass | undefined, size: Size = { width: 1, height: 1 }): WgslSource {
    const read = readParts({ pass, common }, size);
    const { storages, diagnostics } = read;
    let { parts } = read;
    let entries: EntryPoint[] = [];
    let main = pass.type === 'mesh' ? MESH_MAIN : FULLSCREEN_MAIN;
    const volume = pass.type === 'volume';
    if (volume) {
        const groups = Math.ceil(sizeOf(pass) / VOLUME_GROUP);
        main = volumeMain(sizeOf(pass));
        entries = [{ name: MAIN, groupSize: [VOLUME_GROUP, VOLUME_GROUP, VOLUME_GROUP], groups: [groups, groups, groups], once: false }];
    }
    if (pass.type === 'compute') {
        const own = parts.at(-1)!;
        const functions = readEntryPoints(own.text, read);
        parts = [...parts.slice(0, -1), { ...own, text: functions.code }];
        entries = functions.entries;
        main = functions.main ? COMPUTE_MAIN : '';
        if (!entries.length) diagnostics.push({ passId: pass.id, line: 1, column: 1, message: 'A compute pass needs a function called mainCompute, or one with @compute' });
    }
    return { ...compose([{ text: engineCode(pass, parts, storages, volume) }, ...parts, { text: main }]), shapes: shapesOf(pass), storages, entries, diagnostics };
}

/** The same pass, but it outputs the recorded value instead of its color. */
export function composeInspection(code: InspectionCode, stage: InspectionRequest['stage'], size: Size): WgslModule {
    const { pass } = code;
    const mesh = pass.type === 'mesh';
    const { parts, storages } = readParts(code, size);
    const main = pass.type === 'volume' ? inspectVolume(sizeOf(pass)) : !mesh ? INSPECT_FULLSCREEN : stage === 'vertex' ? INSPECT_VERTEX : INSPECT_FRAGMENT;
    const source = [engineCode(pass, parts, storages), RECORDERS, ...parts.map(({ text }) => text), main].join('\n');
    return { code: mesh && stage === 'vertex' ? source.replace(/\bstruct\s+Varyings\s*\{/, VERTEX_VARYINGS) : source, shapes: shapesOf(pass), storages, entries: [] };
}

/** Draws each mip level of an image from the one before. */
export const DOWNSAMPLE = `@group(0) @binding(0) var source : texture_2d<f32>;
@group(0) @binding(1) var linear : sampler;
struct Varyings {
    @builtin(position) position : vec4f,
    @location(0) uv : vec2f,
}
@vertex fn vertexMain(@builtin(vertex_index) index : u32) -> Varyings {
    let p = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return Varyings(vec4f(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0), p);
}
@fragment fn fragmentMain(v : Varyings) -> @location(0) vec4f {
    return textureSampleLevel(source, linear, v.uv, 0.0);
}`;

/**
 * Ends the smooth edges of a mesh. There, its color comes mixed with the empty space around it, and this takes that out.
 * The alpha keeps it, so mixing with a background gives a clean edge.
 */
export const FINISH_MESH = `@group(0) @binding(0) var color : texture_2d<f32>;
@group(0) @binding(1) var coverage : texture_2d<f32>;
@vertex fn vertexMain(@builtin(vertex_index) index : u32) -> @builtin(position) vec4f {
    return vec4f(f32((index << 1u) & 2u) * 2.0 - 1.0, 1.0 - f32(index & 2u) * 2.0, 0.0, 1.0);
}
@fragment fn fragmentMain(@builtin(position) position : vec4f) -> @location(0) vec4f {
    let pixel = vec2i(position.xy);
    let mixed = textureLoad(color, pixel, 0);
    return vec4f(mixed.rgb / max(textureLoad(coverage, pixel, 0).r, 0.001), mixed.a);
}`;

/** Nothing shows through the canvas, so the edges of a mesh are mixed with black. */
export const PRESENT = `@group(0) @binding(0) var source : texture_2d<f32>;
@group(0) @binding(1) var linear : sampler;
@group(0) @binding(2) var coverage : texture_2d<f32>;
struct Varyings {
    @builtin(position) position : vec4f,
    @location(0) uv : vec2f,
}
@vertex fn vertexMain(@builtin(vertex_index) index : u32) -> Varyings {
    let p = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return Varyings(vec4f(p * 2.0 - 1.0, 0.0, 1.0), p);
}
@fragment fn fragmentMain(v : Varyings) -> @location(0) vec4f {
    return vec4f(textureSampleLevel(source, linear, v.uv, 0.0).rgb * textureSampleLevel(coverage, linear, v.uv, 0.0).r, 1.0);
}`;

/** One slice of a volume, with its voxels as they are. */
export const PRESENT_VOLUME = `@group(0) @binding(0) var source : texture_3d<f32>;
@group(0) @binding(1) var<uniform> slice_ : vec4f;
${IN_SLICE}
struct Varyings {
    @builtin(position) position : vec4f,
    @location(0) uv : vec2f,
}
@vertex fn vertexMain(@builtin(vertex_index) index : u32) -> Varyings {
    let p = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return Varyings(vec4f(p * 2.0 - 1.0, 0.0, 1.0), p);
}
@fragment fn fragmentMain(v : Varyings) -> @location(0) vec4f {
    let at = inSlice_(v.uv);
    if (isOutside_(at)) { return vec4f(vec3f(${AROUND_SLICE}), 1.0); }
    return vec4f(textureLoad(source, vec3u(at * vec3f(textureDimensions(source))), 0).rgb, 1.0);
}`;

/** Matches INSPECT_MODES. Pixels with nothing recorded get a checkerboard, so they do not look like a 0. */
export const PRESENT_INSPECTION = `struct Options {
    mode : u32,
    components : u32,
    cell : f32,
}
@group(0) @binding(0) var source : texture_2d<f32>;
@group(0) @binding(1) var<uniform> options : Options;
struct Varyings {
    @builtin(position) position : vec4f,
    @location(0) uv : vec2f,
}
@vertex fn vertexMain(@builtin(vertex_index) index : u32) -> Varyings {
    let p = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return Varyings(vec4f(p * 2.0 - 1.0, 0.0, 1.0), p);
}
@fragment fn fragmentMain(v : Varyings) -> @location(0) vec4f {
    let size = textureDimensions(source);
    let value = textureLoad(source, min(vec2u(v.uv * vec2f(size)), size - 1u), 0);
    if (value.x < ${EMPTY_VALUE / 10}) {
        let cell = floor(v.position.xy / options.cell);
        return vec4f(vec3f(select(0.09, 0.13, (cell.x + cell.y) % 2.0 == 0.0)), 1.0);
    }
    var shown = value;
    if (options.mode == 1u) { shown = value * 0.5 + 0.5; }
    if (options.mode == 2u) { shown = fract(value); }
    if (options.mode == 3u) { return vec4f(vec3f(length(value)), 1.0); }
    if (options.components == 1u) { return vec4f(shown.xxx, 1.0); }
    if (options.components == 2u) { return vec4f(shown.xy, 0.0, 1.0); }
    return vec4f(shown.rgb, 1.0);
}`;
