import { DEFAULT_VOLUME_SIZE, MAX_CHANNELS, type Pass, type UniformType } from '@/format/project';
import { compose, declaresVaryings, type ComposedSource, type SourcePart } from '../compose';
import type { ResolvedPass } from '../declared';
import { EMPTY_VALUE, recorder, valueTypes, type InspectionCode, type InspectionRequest } from '../inspect';
import { AROUND_SLICE } from '../volume';

const HEADER = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp samplerCube;
precision highp sampler3D;`;

const PRELUDE = `struct MouseData {
    vec2 pos;
    vec2 start;
    vec2 delta;
    float press;
    float click;
    float scroll;
};
struct SceneData {
    mat4 model;
    mat4 view;
    mat4 projection;
    mat4 viewProjection;
    vec3 cameraPos;
};
uniform float iTime;
uniform float iTimeDelta;
uniform int iFrame;
uniform int iRefreshRate;
uniform vec2 iResolution;
uniform vec4 iDate;
uniform MouseData iMouse;
uniform SceneData iScene;`;

const samplerOf = (pass: ResolvedPass, i: number) => (pass.channels[i]?.kind === 'cubemap' ? 'samplerCube' : pass.volumes?.includes(i) ? 'sampler3D' : 'sampler2D');
const channels = (pass: ResolvedPass) => Array.from({ length: MAX_CHANNELS }, (_, i) => `uniform ${samplerOf(pass, i)} iChannel${i};`).join('\n');

const KEYBOARD: Record<string, number> = { keyDown: 0, keyPressed: 1, keyState: 2 };
/** Unless the code already has its own. */
const keyboard = (pass: Pass, user: SourcePart[]) =>
    pass.channels.some((channel) => channel?.kind === 'keyboard')
        ? Object.entries(KEYBOARD).filter(([name]) => !user.some(({ text }) => new RegExp(`\\bfloat\\s+${name}\\s*\\(`).test(text))).map(([name, row]) => `float ${name}(sampler2D keys, int code) { return texelFetch(keys, ivec2(code, ${row}), 0).x; }`).join('\n')
        : '';

const UNIFORM_TYPES: Record<UniformType, string> = { float: 'float', int: 'int', bool: 'bool', vec2: 'vec2', vec3: 'vec3', vec4: 'vec4', color: 'vec3' };
const customUniforms = ({ uniforms = [], aliases = '' }: ResolvedPass) => [...uniforms.map(({ name, type }) => `uniform ${UNIFORM_TYPES[type]} ${name};`), aliases].join('\n');

const VERTEX_INPUT = `struct VertexInput {
    vec3 position;
    vec3 normal;
    vec2 uv;
    vec4 tangent;
};`;

const VARYINGS = `struct Varyings {
    vec4 position;
    vec3 worldPos;
    vec3 normal;
    vec2 texcoord;
};`;

// The whole pass is compiled for both stages, so what only exists in fragment shaders needs a stand-in
const VERTEX_STAND_INS = `#define dFdx(x) (x)
#define dFdy(x) (x)
#define fwidth(x) (x)
#define discard`;

const FULLSCREEN_VERTEX = `${HEADER}
out vec2 uv_;
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    uv_ = p;
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}`;

const FULLSCREEN_FRAGMENT = `in vec2 uv_;
out vec4 fragColor_;
void main() {
    fragColor_ = mainImage(uv_, uv_ * iResolution);
}`;

const MESH_VERTEX = `layout(location = 0) in vec3 position_;
layout(location = 1) in vec3 normal_;
layout(location = 2) in vec2 texcoord_;
layout(location = 3) in vec4 tangent_;
out Varyings varyings_;
void main() {
    varyings_ = mainVertex(VertexInput(position_, normal_, texcoord_, tangent_));
    gl_Position = varyings_.position;
}`;

// The second output says that the model is there, whatever alpha the code gives
const MESH_FRAGMENT = `in Varyings varyings_;
layout(location = 0) out vec4 fragColor_;
layout(location = 1) out vec4 coverage_;
void main() {
    fragColor_ = mainFragment(varyings_);
    coverage_ = vec4(1.0);
}`;

/** WebGL draws a volume layer by layer. */
const VOLUME_FRAGMENT = `uniform int layer_;
out vec4 fragColor_;
void main() {
    ivec3 voxel = ivec3(ivec2(gl_FragCoord.xy), layer_);
    fragColor_ = mainVolume((vec3(voxel) + 0.5) / float(VOLUME_SIZE), voxel);
}`;

export const ANY_RECORDER = 'inspect_any';

export interface GlslSources {
    vertex: ComposedSource;
    fragment: ComposedSource;
}

// Recording functions. The value goes in the first components and the rest stay at 0
const RECORDERS = `vec4 inspected_ = vec4(0.0);
bool wasRecorded_ = false;
${
    valueTypes('glsl')
        .map((type) => {
            const { name, components } = type;
            const value = ['vec4(float(v), 0.0, 0.0, 0.0)', 'vec4(vec2(v), 0.0, 0.0)', 'vec4(vec3(v), 0.0)', 'vec4(v)'][components - 1];
            // The overload accepts every type at once: one compile tells whether a place works
            return [recorder(type), ANY_RECORDER].map((fn) => `void ${fn}(${name} v) { inspected_ = ${value}; wasRecorded_ = true; }`).join('\n');
        })
        .join('\n')
}`;

const INSPECT_FULLSCREEN = `in vec2 uv_;
out vec4 fragColor_;
void main() {
    mainImage(uv_, uv_ * iResolution);
    if (!wasRecorded_) discard;
    fragColor_ = inspected_;
}`;

/** Where a pixel of the canvas falls in the slice that is being shown. */
const SLICE = `uniform vec3 slice_;
in vec2 uv_;
out vec4 fragColor_;
vec3 inSlice_() { return vec3((uv_ - 0.5) * slice_.xy + 0.5, slice_.z); }
bool isOutside_(vec3 p) { return any(lessThan(p, vec3(0.0))) || any(greaterThanEqual(p, vec3(1.0))); }`;

const INSPECT_VOLUME = `${SLICE}
void main() {
    vec3 at = inSlice_();
    if (isOutside_(at)) discard;
    // The same voxels that the pass fills, so the values are the ones it gets
    ivec3 voxel = ivec3(at * float(VOLUME_SIZE));
    mainVolume((vec3(voxel) + 0.5) / float(VOLUME_SIZE), voxel);
    if (!wasRecorded_) discard;
    fragColor_ = inspected_;
}`;

const INSPECT_FRAGMENT = `in Varyings varyings_;
out vec4 fragColor_;
void main() {
    mainFragment(varyings_);
    if (!wasRecorded_) discard;
    fragColor_ = inspected_;
}`;

const INSPECT_VERTEX = `layout(location = 0) in vec3 position_;
layout(location = 1) in vec3 normal_;
layout(location = 2) in vec2 texcoord_;
layout(location = 3) in vec4 tangent_;
out float recordedVarying_;
out vec4 inspectedVarying_;
void main() {
    gl_Position = mainVertex(VertexInput(position_, normal_, texcoord_, tangent_)).position;
    recordedVarying_ = wasRecorded_ ? 1.0 : 0.0;
    inspectedVarying_ = inspected_;
}`;

const SHOW_VERTEX_VALUE = `${HEADER}
in float recordedVarying_;
in vec4 inspectedVarying_;
out vec4 fragColor_;
void main() {
    if (recordedVarying_ < 0.5) discard;
    fragColor_ = inspectedVarying_;
}`;

const userParts = ({ pass, common }: InspectionCode): SourcePart[] => [
    ...(common ? [{ text: common.code, passId: common.id }] : []),
    { text: pass.code, passId: pass.id }
];

function engineParts(pass: Pass, user: SourcePart[]): SourcePart[] {
    const parts = [HEADER, PRELUDE, channels(pass), customUniforms(pass), keyboard(pass, user)];
    if (pass.type === 'mesh') {
        parts.push(VERTEX_INPUT);
        if (!user.some(({ text }) => declaresVaryings(text))) parts.push(VARYINGS);
    }
    if (pass.type === 'volume') parts.push(`#define VOLUME_SIZE ${pass.size ?? DEFAULT_VOLUME_SIZE}`);
    return parts.map((text) => ({ text }));
}

export function composeGlsl(pass: Pass, common: Pass | undefined): GlslSources {
    const mesh = pass.type === 'mesh';
    const user = userParts({ pass, common });
    const engine = engineParts(pass, user);
    return {
        vertex: mesh ? compose([...engine, { text: VERTEX_STAND_INS }, ...user, { text: MESH_VERTEX }]) : compose([{ text: FULLSCREEN_VERTEX }]),
        fragment: compose([...engine, ...user, { text: mesh ? MESH_FRAGMENT : pass.type === 'volume' ? VOLUME_FRAGMENT : FULLSCREEN_FRAGMENT }])
    };
}

/** The same pass, but it outputs the recorded value instead of its color. */
export function composeInspection(code: InspectionCode, stage: InspectionRequest['stage']): { vertex: string; fragment: string } {
    const mesh = code.pass.type === 'mesh';
    const user = userParts(code);
    const build = (main: string, standIns = '') => compose([...engineParts(code.pass, user), { text: standIns }, { text: RECORDERS }, ...user, { text: main }]).code;
    if (!mesh) return { vertex: FULLSCREEN_VERTEX, fragment: build(code.pass.type === 'volume' ? INSPECT_VOLUME : INSPECT_FULLSCREEN) };
    return stage === 'vertex'
        ? { vertex: build(INSPECT_VERTEX, VERTEX_STAND_INS), fragment: SHOW_VERTEX_VALUE }
        : { vertex: build(MESH_VERTEX, VERTEX_STAND_INS), fragment: build(INSPECT_FRAGMENT) };
}

export const PRESENT_VERTEX = FULLSCREEN_VERTEX;
/** Nothing shows through the canvas, so the edges of a mesh are mixed with black. */
export const PRESENT_FRAGMENT = `${HEADER}
uniform sampler2D source;
uniform sampler2D coverage;
in vec2 uv_;
out vec4 fragColor_;
void main() {
    fragColor_ = vec4(texture(source, uv_).rgb * texture(coverage, uv_).r, 1.0);
}`;

/** One slice of a volume, with its voxels as they are. */
export const PRESENT_VOLUME = `${HEADER}
uniform sampler3D source;
${SLICE}
void main() {
    vec3 at = inSlice_();
    fragColor_ = vec4(isOutside_(at) ? vec3(${AROUND_SLICE}) : texelFetch(source, ivec3(at * vec3(textureSize(source, 0))), 0).rgb, 1.0);
}`;

/**
 * Ends the smooth edges of a mesh. There, its color comes mixed with the empty space around it, and this takes that out.
 * The alpha keeps it, so mixing with a background gives a clean edge.
 */
export const FINISH_MESH = `${HEADER}
uniform sampler2D source;
uniform sampler2D coverage;
out vec4 fragColor_;
void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    vec4 mixed = texelFetch(source, pixel, 0);
    fragColor_ = vec4(mixed.rgb / max(texelFetch(coverage, pixel, 0).r, 0.001), mixed.a);
}`;

/** Matches INSPECT_MODES. Pixels with nothing recorded get a checkerboard, so they do not look like a 0. */
export const PRESENT_INSPECTION = `${HEADER}
uniform sampler2D source;
uniform int mode;
uniform int components;
uniform float cellSize;
in vec2 uv_;
out vec4 fragColor_;
void main() {
    ivec2 size = textureSize(source, 0);
    vec4 value = texelFetch(source, min(ivec2(uv_ * vec2(size)), size - 1), 0);
    if (value.x < ${EMPTY_VALUE / 10}) {
        // From the top left, like WebGPU
        vec2 cell = floor(vec2(gl_FragCoord.x, float(size.y) - gl_FragCoord.y) / cellSize);
        fragColor_ = vec4(vec3(mod(cell.x + cell.y, 2.0) == 0.0 ? 0.13 : 0.09), 1.0);
        return;
    }
    vec4 shown = value;
    if (mode == 1) shown = value * 0.5 + 0.5;
    if (mode == 2) shown = fract(value);
    if (mode == 3) shown = vec4(length(value));
    else if (components == 1) shown = shown.xxxx;
    else if (components == 2) shown = vec4(shown.xy, 0.0, 1.0);
    fragColor_ = vec4(shown.rgb, 1.0);
}`;

/** Reads driver logs such as "ERROR: 0:12: 'foo' : undeclared identifier". */
export function parseInfoLog(log: string): { line: number; message: string }[] {
    const errors = [...log.matchAll(/^ERROR:\s*\d+:(\d+):\s*(.+)$/gm)].map(([, line, message]) => ({ line: Number(line), message: message.trim() }));
    const text = log.replaceAll('\0', '').trim();
    return errors.length || !text ? errors : [{ line: 0, message: text }];
}
