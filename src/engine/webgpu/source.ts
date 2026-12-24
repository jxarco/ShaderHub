import { MAX_CHANNELS, MAX_UNIFORMS, UNIFORM_SIZES, type Pass, type UniformType } from '@/format/project';
import { compose, declaresVaryings, type ComposedSource, type SourcePart } from '../compose';
import type { ResolvedPass } from '../declared';
import { EMPTY_VALUE, recorder, valueTypes, type InspectionCode, type InspectionRequest } from '../inspect';
import type { Diagnostic } from '../types';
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
    // Last on purpose: it does not fit in one slot
    { name: 'iScene', type: 'SceneData', size: 272 }
] as const;

export const FIRST_CHANNEL = UNIFORMS.length;
export const CHANNELS = Array.from({ length: MAX_CHANNELS }, (_, i) => `iChannel${i}`);
export const FIRST_SAMPLER = FIRST_CHANNEL + CHANNELS.length;
export const SAMPLERS = ['nearestSampler', 'bilinearSampler', 'trilinearSampler', 'nearestRepeatSampler', 'bilinearRepeatSampler', 'trilinearRepeatSampler'] as const;
/** The uniforms of the pass share one binding: there are not enough for one each. */
export const CUSTOM_UNIFORMS = FIRST_SAMPLER + SAMPLERS.length;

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
${CHANNELS.map((name, i) => `@group(0) @binding(${FIRST_CHANNEL + i}) var ${name} : texture_2d<f32>;`).join('\n')}
${SAMPLERS.map((name, i) => `@group(0) @binding(${FIRST_SAMPLER + i}) var ${name} : sampler;`).join('\n')}`;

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
@fragment fn fragmentMain_(v : Varyings) -> @location(0) vec4f {
    readUniforms_();
    return mainFragment(v);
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

const INSPECT_FRAGMENT = `${MESH_MAIN.slice(0, MESH_MAIN.indexOf('@fragment'))}@fragment fn fragmentMain_(v : Varyings) -> @location(0) vec4f {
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

const userParts = ({ pass, common }: { pass: ResolvedPass; common?: Pass }) =>
    preprocess([{ text: pass.aliases ?? '' }, ...(common ? [{ text: common.code, passId: common.id }] : []), { text: pass.code, passId: pass.id }]);

function engineCode(pass: Pass, user: SourcePart[]): string {
    const { directives, code } = customUniforms(pass);
    const parts = [directives, PRELUDE, code];
    if (pass.type === 'mesh') {
        parts.push(VERTEX_INPUT);
        if (!user.some(({ text }) => declaresVaryings(text))) parts.push(VARYINGS);
    }
    return parts.join('\n');
}

export interface WgslSource extends ComposedSource {
    /** Mistakes in the directives. The code is not worth compiling until they are gone. */
    diagnostics: Diagnostic[];
}

export function composeWgsl(pass: Pass, common: Pass | undefined): WgslSource {
    const { parts, diagnostics } = userParts({ pass, common });
    return { ...compose([{ text: engineCode(pass, parts) }, ...parts, { text: pass.type === 'mesh' ? MESH_MAIN : FULLSCREEN_MAIN }]), diagnostics };
}

/** The same pass, but it outputs the recorded value instead of its color. */
export function composeInspection(code: InspectionCode, stage: InspectionRequest['stage']): string {
    const mesh = code.pass.type === 'mesh';
    const { parts } = userParts(code);
    const main = !mesh ? INSPECT_FULLSCREEN : stage === 'vertex' ? INSPECT_VERTEX : INSPECT_FRAGMENT;
    const source = [engineCode(code.pass, parts), RECORDERS, ...parts.map(({ text }) => text), main].join('\n');
    return mesh && stage === 'vertex' ? source.replace(/\bstruct\s+Varyings\s*\{/, VERTEX_VARYINGS) : source;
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

export const PRESENT = `@group(0) @binding(0) var source : texture_2d<f32>;
@group(0) @binding(1) var linear : sampler;
struct Varyings {
    @builtin(position) position : vec4f,
    @location(0) uv : vec2f,
}
@vertex fn vertexMain(@builtin(vertex_index) index : u32) -> Varyings {
    let p = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return Varyings(vec4f(p * 2.0 - 1.0, 0.0, 1.0), p);
}
@fragment fn fragmentMain(v : Varyings) -> @location(0) vec4f {
    return vec4f(textureSampleLevel(source, linear, v.uv, 0.0).rgb, 1.0);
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
