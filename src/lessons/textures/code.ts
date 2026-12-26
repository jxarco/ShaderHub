import { builtinAsset, type Channel } from '@/format/project';
import { MESH_VERTEX, type Sources } from '@/format/templates';

/** The code of the lesson, and the images that it reads. */

const image = (asset: string, wrap: 'repeat' | 'clamp' = 'repeat'): Channel => ({ kind: 'texture', asset, filter: 'mipmap', wrap });
/** From the library: Rusty Metal, Pebbles and London. The noise is one of the basic ones. */
export const METAL: Channel[] = [image('68bdcf160027f2d3d63d'), image(builtinAsset('noise'))];
export const PEBBLES: Channel[] = [image('68c862980035541efb4a')];
export const STREET: Channel[] = [image('68bdc7df000157b32148', 'clamp')];

const wgsl = (body: string) => `fn mainFragment(in : Varyings) -> vec4f {\n${body}\n}`;
const glsl = (body: string) => `vec4 mainFragment(Varyings i) {\n${body}\n}`;
const both = (inWgsl: string, inGlsl: string): Sources => ({ wgsl: wgsl(inWgsl), glsl: glsl(inGlsl) });

export const READ = both(
    `    let uv = in.texcoord;

    let image = textureSample(iChannel0, trilinearRepeatSampler, uv).rgb;
    return vec4f(image, 1.0);`,
    `    vec2 uv = i.texcoord;

    vec3 image = texture(iChannel0, uv).rgb;
    return vec4(image, 1.0);`
);

export const TILE = both(
    `    let uv = in.texcoord;

    let tiles = vec2f(2.0, 2.0);
    let place = uv * tiles;
    let image = textureSample(iChannel0, trilinearRepeatSampler, place).rgb;
    return vec4f(image, 1.0);`,
    `    vec2 uv = i.texcoord;

    vec2 tiles = vec2(2.0, 2.0);
    vec2 place = uv * tiles;
    vec3 image = texture(iChannel0, place).rgb;
    return vec4(image, 1.0);`
);

export const WORN = both(
    `    let uv = in.texcoord * vec2f(2.0, 1.0);

    let rust  = textureSample(iChannel0, trilinearRepeatSampler, uv * 3.0).rgb;
    let noise = textureSample(iChannel1, trilinearRepeatSampler, uv * 1.5).r;

    // Paint where the noise is over this number, and rust under it
    let wear  = 0.45;
    let mask  = smoothstep(wear - 0.02, wear + 0.02, noise);
    let paint = vec3f(1.0, 0.45, 0.12);
    let color = mix(rust, paint, mask);

    // Some light, to see the shape
    let sun   = normalize(vec3f(0.6, 0.8, 0.5));
    let light = 0.2 + max(dot(normalize(in.normal), sun), 0.0);
    return vec4f(color * light, 1.0);`,
    `    vec2 uv = i.texcoord * vec2(2.0, 1.0);

    vec3  rust  = texture(iChannel0, uv * 3.0).rgb;
    float noise = texture(iChannel1, uv * 1.5).r;

    // Paint where the noise is over this number, and rust under it
    float wear  = 0.45;
    float mask  = smoothstep(wear - 0.02, wear + 0.02, noise);
    vec3  paint = vec3(1.0, 0.45, 0.12);
    vec3  color = mix(rust, paint, mask);

    // Some light, to see the shape
    vec3  sun   = normalize(vec3(0.6, 0.8, 0.5));
    float light = 0.2 + max(dot(normalize(i.normal), sun), 0.0);
    return vec4(color * light, 1.0);`
);

const pebbles = (inWgsl: string, inGlsl: string) =>
    both(
        `    let uv = ${inWgsl};

    let stones = textureSample(iChannel0, trilinearRepeatSampler, uv * vec2f(4.0, 2.0)).rgb;

    // Some light, to see the shape
    let sun    = normalize(vec3f(0.6, 0.8, 0.5));
    let light  = 0.2 + max(dot(normalize(in.normal), sun), 0.0);
    return vec4f(stones * light, 1.0);`,
        `    vec2 uv = ${inGlsl};

    vec3  stones = texture(iChannel0, uv * vec2(4.0, 2.0)).rgb;

    // Some light, to see the shape
    vec3  sun    = normalize(vec3(0.6, 0.8, 0.5));
    float light  = 0.2 + max(dot(normalize(i.normal), sun), 0.0);
    return vec4(stones * light, 1.0);`
    );
export const STRETCHED = pebbles('in.worldPos.xy', 'i.worldPos.xy');
export const WRAPPED = pebbles('in.texcoord', 'i.texcoord');

const street = (push: string): Sources => ({
    wgsl: `fn mainImage(fragUV : vec2f, fragCoord : vec2f) -> vec4f {
    let size  = 0.02;
    let waves = 30.0;
    let speed = 2.0;

    // How far to the side this pixel looks
    let push  = ${push};
    let place = fragUV + vec2f(push, 0.0);
    let image = textureSample(iChannel0, trilinearSampler, place).rgb;
    return vec4f(image * vec3f(0.55, 0.9, 1.0), 1.0);
}`,
    glsl: `vec4 mainImage(vec2 fragUV, vec2 fragCoord) {
    float size  = 0.02;
    float waves = 30.0;
    float speed = 2.0;

    // How far to the side this pixel looks
    float push  = ${push};
    vec2  place = fragUV + vec2(push, 0.0);
    vec3  image = texture(iChannel0, place).rgb;
    return vec4(image * vec3(0.55, 0.9, 1.0), 1.0);
}`
});
export const DRY = street('0.0');
export const WET = street('size * sin(fragUV.y * waves + iTime * speed)');

/** The ball of the first figure. */
export const OLD_PAINT: Sources = {
    wgsl: `${MESH_VERTEX.wgsl}fn mainFragment(in : Varyings) -> vec4f {
    let uv     = in.texcoord * vec2f(2.0, 1.0);
    let plain  = vec3f(0.35, 0.2, 0.14);
    let rust   = mix(plain, textureSample(iChannel0, trilinearRepeatSampler, uv * tiles).rgb * 1.3, showImage);
    let noise  = mix(uv.y, textureSample(iChannel1, trilinearRepeatSampler, uv * 1.5).r, showNoise);

    let mask   = smoothstep(wear - 0.015, wear + 0.015, noise);
    // Darker where the paint ends, as if it had some thickness
    let border = 1.0 - 0.6 * smoothstep(0.05, 0.0, abs(noise - wear + 0.02));
    let color  = mix(rust * border, vec3f(1.0, 0.42, 0.1), mask);

    let normal = normalize(in.normal);
    let view   = normalize(iScene.cameraPos - in.worldPos);
    let sun    = normalize(vec3f(0.6, 0.8, 0.5));
    let light  = 0.18 + max(dot(normal, sun), 0.0);
    let shine  = pow(max(dot(reflect(-sun, normal), view), 0.0), 40.0) * mask * 0.6;
    return vec4f(color * light + shine, 1.0);
}
`,
    glsl: `${MESH_VERTEX.glsl}vec4 mainFragment(Varyings i) {
    vec2  uv     = i.texcoord * vec2(2.0, 1.0);
    vec3  plain  = vec3(0.35, 0.2, 0.14);
    vec3  rust   = mix(plain, texture(iChannel0, uv * tiles).rgb * 1.3, showImage);
    float noise  = mix(uv.y, texture(iChannel1, uv * 1.5).r, showNoise);

    float mask   = smoothstep(wear - 0.015, wear + 0.015, noise);
    // Darker where the paint ends, as if it had some thickness
    float border = 1.0 - 0.6 * smoothstep(0.05, 0.0, abs(noise - wear + 0.02));
    vec3  color  = mix(rust * border, vec3(1.0, 0.42, 0.1), mask);

    vec3  normal = normalize(i.normal);
    vec3  view   = normalize(iScene.cameraPos - i.worldPos);
    vec3  sun    = normalize(vec3(0.6, 0.8, 0.5));
    float light  = 0.18 + max(dot(normal, sun), 0.0);
    float shine  = pow(max(dot(reflect(-sun, normal), view), 0.0), 40.0) * mask * 0.6;
    return vec4(color * light + shine, 1.0);
}
`
};
