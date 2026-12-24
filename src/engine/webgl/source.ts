import type { Pass } from '@/format/project';
import { compose, declaresVaryings, type ComposedSource } from '../compose';

const HEADER = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;`;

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
uniform SceneData iScene;
uniform sampler2D iChannel0;
uniform sampler2D iChannel1;
uniform sampler2D iChannel2;
uniform sampler2D iChannel3;`;

const VERTEX_INPUT = `struct VertexInput {
    vec3 position;
    vec3 normal;
    vec2 uv;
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
out Varyings varyings_;
void main() {
    varyings_ = mainVertex(VertexInput(position_, normal_, texcoord_));
    gl_Position = varyings_.position;
}`;

const MESH_FRAGMENT = `in Varyings varyings_;
out vec4 fragColor_;
void main() {
    fragColor_ = mainFragment(varyings_);
}`;

export interface GlslSources {
    vertex: ComposedSource;
    fragment: ComposedSource;
}

export function composeGlsl(pass: Pass, common: Pass | undefined): GlslSources {
    const user = [...(common ? [{ text: common.code, passId: common.id }] : []), { text: pass.code, passId: pass.id }];
    if (pass.type !== 'mesh') {
        return {
            vertex: compose([{ text: FULLSCREEN_VERTEX }]),
            fragment: compose([{ text: HEADER }, { text: PRELUDE }, ...user, { text: FULLSCREEN_FRAGMENT }])
        };
    }
    const engine = [HEADER, PRELUDE, VERTEX_INPUT];
    if (!user.some(({ text }) => declaresVaryings(text))) engine.push(VARYINGS);
    return {
        vertex: compose([...engine.map((text) => ({ text })), { text: VERTEX_STAND_INS }, ...user, { text: MESH_VERTEX }]),
        fragment: compose([...engine.map((text) => ({ text })), ...user, { text: MESH_FRAGMENT }])
    };
}

export const PRESENT_VERTEX = FULLSCREEN_VERTEX;
export const PRESENT_FRAGMENT = `${HEADER}
uniform sampler2D source;
in vec2 uv_;
out vec4 fragColor_;
void main() {
    fragColor_ = vec4(texture(source, uv_).rgb, 1.0);
}`;

/** Reads driver logs such as "ERROR: 0:12: 'foo' : undeclared identifier". */
export function parseInfoLog(log: string): { line: number; message: string }[] {
    const errors = [...log.matchAll(/^ERROR:\s*\d+:(\d+):\s*(.+)$/gm)].map(([, line, message]) => ({ line: Number(line), message: message.trim() }));
    const text = log.replaceAll('\0', '').trim();
    return errors.length || !text ? errors : [{ line: 0, message: text }];
}
