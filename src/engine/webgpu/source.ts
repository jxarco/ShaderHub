import type { Pass } from '@/format/project';
import { compose, declaresVaryings, type ComposedSource } from '../compose';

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
export const CHANNELS = ['iChannel0', 'iChannel1', 'iChannel2', 'iChannel3'] as const;
export const FIRST_SAMPLER = FIRST_CHANNEL + CHANNELS.length;
export const SAMPLERS = ['nearestSampler', 'bilinearSampler', 'trilinearSampler', 'nearestRepeatSampler', 'bilinearRepeatSampler', 'trilinearRepeatSampler'] as const;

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

const VERTEX_INPUT = `struct VertexInput {
    @location(0) position : vec3f,
    @location(1) normal : vec3f,
    @location(2) uv : vec2f,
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
    return mainImage(v.uv, v.uv * iResolution);
}`;

const MESH_MAIN = `@vertex fn vertexMain_(v : VertexInput) -> Varyings {
    var o = mainVertex(v);
    o.position.y = -o.position.y;
    return o;
}
@fragment fn fragmentMain_(v : Varyings) -> @location(0) vec4f {
    return mainFragment(v);
}`;

export function composeWgsl(pass: Pass, common: Pass | undefined): ComposedSource {
    const mesh = pass.type === 'mesh';
    const user = [...(common ? [{ text: common.code, passId: common.id }] : []), { text: pass.code, passId: pass.id }];
    const engine = [PRELUDE];
    if (mesh) {
        engine.push(VERTEX_INPUT);
        if (!user.some(({ text }) => declaresVaryings(text))) engine.push(VARYINGS);
    }
    return compose([{ text: engine.join('\n') }, ...user, { text: mesh ? MESH_MAIN : FULLSCREEN_MAIN }]);
}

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
