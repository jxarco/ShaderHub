import { MESH_VERTEX, type Sources } from '@/format/templates';

/** The code of the lesson. Only the fragment function: the vertex one is added when it runs. */

const wgsl = (body: string) => `fn mainFragment(in : Varyings) -> vec4f {\n${body}\n}`;
const glsl = (body: string) => `vec4 mainFragment(Varyings i) {\n${body}\n}`;
const both = (inWgsl: string, inGlsl: string): Sources => ({ wgsl: wgsl(inWgsl), glsl: glsl(inGlsl) });

export const SHOW_UV = both(
    `    let uv = in.texcoord;

    return vec4f(uv.x, uv.y, 0.0, 1.0);`,
    `    vec2 uv = i.texcoord;

    return vec4(uv.x, uv.y, 0.0, 1.0);`
);

export const BANDS = both(
    `    let uv = in.texcoord;

    let count = 12.0;
    let bands = fract(uv.x * count);
    return vec4f(vec3f(bands), 1.0);`,
    `    vec2 uv = i.texcoord;

    float count = 12.0;
    float bands = fract(uv.x * count);
    return vec4(vec3(bands), 1.0);`
);

/** From stripes that are 0 or 1 to a painted surface with some light. */
const painted = (inWgsl: string, inGlsl: string) =>
    both(
        `    let uv = in.texcoord;

${inWgsl}

    let orange  = vec3f(1.0, 0.45, 0.12);
    let navy    = vec3f(0.1, 0.16, 0.62);
    let color   = mix(orange, navy, stripes);

    // Some light, to see the shape
    let sun     = normalize(vec3f(0.6, 0.8, 0.5));
    let light   = 0.15 + max(dot(normalize(in.normal), sun), 0.0);
    return vec4f(color * light, 1.0);`,
        `    vec2 uv = i.texcoord;

${inGlsl}

    vec3  orange  = vec3(1.0, 0.45, 0.12);
    vec3  navy    = vec3(0.1, 0.16, 0.62);
    vec3  color   = mix(orange, navy, stripes);

    // Some light, to see the shape
    vec3  sun     = normalize(vec3(0.6, 0.8, 0.5));
    float light   = 0.15 + max(dot(normalize(i.normal), sun), 0.0);
    return vec4(color * light, 1.0);`
    );

export const STRIPES = painted(
    `    let bands   = fract(uv.x * 12.0);
    let edge    = 0.5;
    let stripes = step(edge, bands);`,
    `    float bands   = fract(uv.x * 12.0);
    float edge    = 0.5;
    float stripes = step(edge, bands);`
);

const soft = (bands: string) =>
    painted(
        `    let across  = uv.x * 8.0;
    let bands   = ${bands};
    let stripes = smoothstep(0.3, 0.7, bands);`,
        `    float across  = uv.x * 8.0;
    float bands   = ${bands};
    float stripes = smoothstep(0.3, 0.7, bands);`
    );
export const HALF_SOFT = soft('fract(across)');
export const SOFT = soft('abs(fract(across) - 0.5) * 2.0');

const sharp = (across: string) =>
    painted(
        `    let across  = ${across};
    let bands   = abs(fract(across) - 0.5) * 2.0;

    // An edge as wide as a pixel, whatever its size
    let pixel   = fwidth(across) * 2.0;
    let stripes = smoothstep(0.5 - pixel, 0.5 + pixel, bands);`,
        `    float across  = ${across};
    float bands   = abs(fract(across) - 0.5) * 2.0;

    // An edge as wide as a pixel, whatever its size
    float pixel   = fwidth(across) * 2.0;
    float stripes = smoothstep(0.5 - pixel, 0.5 + pixel, bands);`
    );
export const STRAIGHT = sharp('uv.x * 12.0');
export const TWISTED = sharp('uv.x * 12.0 + uv.y * 2.0');

/** The torus of the first figure. */
export const CANDY: Sources = {
    wgsl: `${MESH_VERTEX.wgsl}fn mainFragment(in : Varyings) -> vec4f {
    let uv      = in.texcoord;
    let across  = uv.x * count + uv.y * twist + iTime * 0.25;
    let bands   = abs(fract(across) - 0.5) * 2.0;
    let pixel   = fwidth(across) * 2.0 + softness;
    let stripes = smoothstep(width - pixel, width + pixel, bands);
    let base    = mix(vec3f(1.0, 0.45, 0.12), vec3f(0.1, 0.16, 0.62), stripes);

    let normal  = normalize(in.normal);
    let view    = normalize(iScene.cameraPos - in.worldPos);
    let light   = 0.15 + max(dot(normal, normalize(vec3f(0.6, 0.8, 0.5))), 0.0);
    let rim     = pow(1.0 - max(dot(normal, view), 0.0), 3.0);
    return vec4f(base * light + rim * vec3f(0.45, 0.75, 1.0), 1.0);
}
`,
    glsl: `${MESH_VERTEX.glsl}vec4 mainFragment(Varyings i) {
    vec2  uv      = i.texcoord;
    float across  = uv.x * count + uv.y * twist + iTime * 0.25;
    float bands   = abs(fract(across) - 0.5) * 2.0;
    float pixel   = fwidth(across) * 2.0 + softness;
    float stripes = smoothstep(width - pixel, width + pixel, bands);
    vec3  base    = mix(vec3(1.0, 0.45, 0.12), vec3(0.1, 0.16, 0.62), stripes);

    vec3  normal  = normalize(i.normal);
    vec3  view    = normalize(iScene.cameraPos - i.worldPos);
    float light   = 0.15 + max(dot(normal, normalize(vec3(0.6, 0.8, 0.5))), 0.0);
    float rim     = pow(1.0 - max(dot(normal, view), 0.0), 3.0);
    return vec4(base * light + rim * vec3(0.45, 0.75, 1.0), 1.0);
}
`
};

/** Functions to take away. */
export const SNIPPET: Sources = {
    wgsl: `// Stripes that go from 0 to 1. One repetition for each whole number of "x", and "width" is how much of it is 0.
// The edges are always smooth, from any distance
fn stripes(x : f32, width : f32) -> f32 {
    let bands = abs(fract(x) - 0.5) * 2.0;
    let pixel = fwidth(x) * 2.0;
    return smoothstep(width - pixel, width + pixel, bands);
}

// Squares in two values, like a chessboard
fn checker(uv : vec2f) -> f32 {
    let cell = floor(uv);
    return fract((cell.x + cell.y) * 0.5) * 2.0;
}`,
    glsl: `// Stripes that go from 0 to 1. One repetition for each whole number of "x", and "width" is how much of it is 0.
// The edges are always smooth, from any distance
float stripes(float x, float width) {
    float bands = abs(fract(x) - 0.5) * 2.0;
    float pixel = fwidth(x) * 2.0;
    return smoothstep(width - pixel, width + pixel, bands);
}

// Squares in two values, like a chessboard
float checker(vec2 uv) {
    vec2 cell = floor(uv);
    return fract((cell.x + cell.y) * 0.5) * 2.0;
}`
};
