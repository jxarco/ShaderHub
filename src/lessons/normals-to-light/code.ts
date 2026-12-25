import type { Sources } from '@/format/templates';

/** The code of the lesson. Only the fragment function: the vertex one is added when it runs. */

const wgsl = (body: string) => `fn mainFragment(in : Varyings) -> vec4f {\n${body}\n}`;
const glsl = (body: string) => `vec4 mainFragment(Varyings i) {\n${body}\n}`;
const both = (inWgsl: string, inGlsl: string): Sources => ({ wgsl: wgsl(inWgsl), glsl: glsl(inGlsl) });

export const SHOW_NORMAL = both(
    `    let normal = normalize(in.normal);

    let shown = normal * 0.5 + 0.5;
    return vec4f(shown, 1.0);`,
    `    vec3 normal = normalize(i.normal);

    vec3 shown = normal * 0.5 + 0.5;
    return vec4(shown, 1.0);`
);

export const DIFFUSE = both(
    `    let normal = normalize(in.normal);
    let light  = normalize(vec3f(0.8, 0.5, -0.4));

    let cosine  = dot(normal, light);
    let diffuse = max(cosine, 0.0);
    return vec4f(vec3f(diffuse), 1.0);`,
    `    vec3 normal = normalize(i.normal);
    vec3 light  = normalize(vec3(0.8, 0.5, -0.4));

    float cosine  = dot(normal, light);
    float diffuse = max(cosine, 0.0);
    return vec4(vec3(diffuse), 1.0);`
);

export const LAMBERT = both(
    `    let normal = normalize(in.normal);
    let light  = normalize(vec3f(0.8, 0.5, -0.4));

    let cosine  = dot(normal, light);
    let diffuse = max(cosine, 0.0);

    let albedo  = vec3f(1.0, 0.45, 0.12);
    let ambient = 0.08;
    let color   = albedo * (ambient + diffuse);
    return vec4f(color, 1.0);`,
    `    vec3 normal = normalize(i.normal);
    vec3 light  = normalize(vec3(0.8, 0.5, -0.4));

    float cosine  = dot(normal, light);
    float diffuse = max(cosine, 0.0);

    vec3  albedo  = vec3(1.0, 0.45, 0.12);
    float ambient = 0.08;
    vec3  color   = albedo * (ambient + diffuse);
    return vec4(color, 1.0);`
);

/** With the direction of the light as an engine gives it. */
const withSun = (inWgsl: string, inGlsl: string) =>
    both(
        `    let normal  = normalize(in.normal);
    let albedo  = vec3f(1.0, 0.45, 0.12);
    let ambient = 0.08;

    // Where the sunlight travels, as the engine gives it
    let sun = vec3f(-2.7, -0.9, 0.9);

    let light   = ${inWgsl};
    let diffuse = max(dot(normal, light), 0.0);
    return vec4f(albedo * (ambient + diffuse), 1.0);`,
        `    vec3  normal  = normalize(i.normal);
    vec3  albedo  = vec3(1.0, 0.45, 0.12);
    float ambient = 0.08;

    // Where the sunlight travels, as the engine gives it
    vec3 sun = vec3(-2.7, -0.9, 0.9);

    vec3  light   = ${inGlsl};
    float diffuse = max(dot(normal, light), 0.0);
    return vec4(albedo * (ambient + diffuse), 1.0);`
    );
export const BROKEN = withSun('sun', 'sun');
export const FIXED = withSun('normalize(-sun)', 'normalize(-sun)');

const withView = (inWgsl: string, inGlsl: string) =>
    both(
        `    let normal = normalize(in.normal);
    let light  = normalize(vec3f(0.8, 0.5, -0.4));
    let view   = normalize(iScene.cameraPos - in.worldPos);

    let albedo  = vec3f(1.0, 0.45, 0.12);
    let blue    = vec3f(0.45, 0.75, 1.0);
    let ambient = 0.08;
    let diffuse = max(dot(normal, light), 0.0);

${inWgsl}
    return vec4f(color, 1.0);`,
        `    vec3 normal = normalize(i.normal);
    vec3 light  = normalize(vec3(0.8, 0.5, -0.4));
    vec3 view   = normalize(iScene.cameraPos - i.worldPos);

    vec3  albedo  = vec3(1.0, 0.45, 0.12);
    vec3  blue    = vec3(0.45, 0.75, 1.0);
    float ambient = 0.08;
    float diffuse = max(dot(normal, light), 0.0);

${inGlsl}
    return vec4(color, 1.0);`
    );
export const RIM_START = withView('    let color = albedo * (ambient + diffuse);', '    vec3 color = albedo * (ambient + diffuse);');
export const RIM_TARGET = withView(
    `    let rim   = pow(1.0 - max(dot(normal, view), 0.0), 3.0);
    let color = albedo * (ambient + diffuse) + blue * rim;`,
    `    float rim   = pow(1.0 - max(dot(normal, view), 0.0), 3.0);
    vec3  color = albedo * (ambient + diffuse) + blue * rim;`
);

/** The three balls of the first question. */
const guess = (inWgsl: string, inGlsl: string) =>
    both(
        `    let normal = normalize(in.normal);
    let light  = normalize(vec3f(0.9, 0.25, -0.4));
    let view   = normalize(iScene.cameraPos - in.worldPos);
    let bright = ${inWgsl};
    return vec4f(vec3f(1.0, 0.45, 0.12) * (0.08 + bright), 1.0);`,
        `    vec3 normal = normalize(i.normal);
    vec3 light  = normalize(vec3(0.9, 0.25, -0.4));
    vec3 view   = normalize(iScene.cameraPos - i.worldPos);
    float bright = ${inGlsl};
    return vec4(vec3(1.0, 0.45, 0.12) * (0.08 + bright), 1.0);`
    );
const HARD = 'step(0.0, dot(normal, light))';
const SOFT = 'max(dot(normal, light), 0.0)';
const SHINY = 'pow(max(dot(normal, normalize(light + view)), 0.0), 60.0)';
export const GUESSES = { hard: guess(HARD, HARD), soft: guess(SOFT, SOFT), shiny: guess(SHINY, SHINY) };

/** Its light is relative to the camera, so it stays where it was dragged to. */
export const SUN: Sources = both(
    `    let normal  = normalize(in.normal);
    let light   = (transpose(iScene.view) * vec4f(sun, 0.0)).xyz;
    let diffuse = max(dot(normal, light), 0.0);
    return vec4f(albedo * (ambient + diffuse), 1.0);`,
    `    vec3  normal  = normalize(i.normal);
    vec3  light   = (transpose(iScene.view) * vec4(sun, 0.0)).xyz;
    float diffuse = max(dot(normal, light), 0.0);
    return vec4(albedo * (ambient + diffuse), 1.0);`
);

/** A function to take away. */
export const SNIPPET: Sources = {
    wgsl: `// Light of a matte surface. "normal" and "light" have length 1, and "light" points to the light
fn lambert(albedo : vec3f, normal : vec3f, light : vec3f, lightColor : vec3f, ambient : vec3f) -> vec3f {
    return albedo * (ambient + lightColor * max(dot(normal, light), 0.0));
}

// A glow where the surface turns away from the camera. More power makes it thinner
fn rimLight(normal : vec3f, view : vec3f, power : f32) -> f32 {
    return pow(1.0 - max(dot(normal, view), 0.0), power);
}`,
    glsl: `// Light of a matte surface. "normal" and "light" have length 1, and "light" points to the light
vec3 lambert(vec3 albedo, vec3 normal, vec3 light, vec3 lightColor, vec3 ambient) {
    return albedo * (ambient + lightColor * max(dot(normal, light), 0.0));
}

// A glow where the surface turns away from the camera. More power makes it thinner
float rimLight(vec3 normal, vec3 view, float power) {
    return pow(1.0 - max(dot(normal, view), 0.0), power);
}`
};

/** The planet of the first figure: the light of this lesson, on a map made of noise. */
export const PLANET: Sources = {
    wgsl: `fn random(p : vec3f) -> f32 { return fract(sin(dot(p, vec3f(12.99, 78.23, 37.72))) * 43758.55); }

fn noise(p : vec3f) -> f32 {
    let cell = floor(p);
    let f    = fract(p);
    let s    = f * f * (3.0 - 2.0 * f);
    let near = mix(mix(random(cell), random(cell + vec3f(1.0, 0.0, 0.0)), s.x), mix(random(cell + vec3f(0.0, 1.0, 0.0)), random(cell + vec3f(1.0, 1.0, 0.0)), s.x), s.y);
    let far  = mix(mix(random(cell + vec3f(0.0, 0.0, 1.0)), random(cell + vec3f(1.0, 0.0, 1.0)), s.x), mix(random(cell + vec3f(0.0, 1.0, 1.0)), random(cell + vec3f(1.0, 1.0, 1.0)), s.x), s.y);
    return mix(near, far, s.z);
}

fn detail(p : vec3f) -> f32 {
    var sum = 0.0;
    var at  = p;
    for (var i = 1; i <= 6; i++) {
        sum += noise(at) / exp2(f32(i));
        at = at * 2.03 + 7.1;
    }
    return sum;
}

fn mainFragment(in : Varyings) -> vec4f {
    let normal = normalize(in.normal);
    let view   = normalize(iScene.cameraPos - in.worldPos);
    let sun    = 1.05 + 0.75 * sin(iTime * 0.25);
    let light  = normalize(vec3f(sin(sun + 0.45), 0.5, cos(sun + 0.45)));

    // The map turns with the planet
    let turn = iTime * 0.04;
    let p    = vec3f(normal.x * cos(turn) - normal.z * sin(turn), normal.y, normal.x * sin(turn) + normal.z * cos(turn));
    let height = detail(p * 1.9 + 3.0);
    let ground = mix(vec3f(0.16, 0.36, 0.13), vec3f(0.62, 0.47, 0.26), smoothstep(0.5, 0.62, detail(p * 3.0)));
    let sea    = mix(vec3f(0.01, 0.07, 0.24), vec3f(0.03, 0.25, 0.42), smoothstep(0.38, 0.51, height));
    var albedo = mix(sea, ground, smoothstep(0.505, 0.52, height));
    albedo = mix(albedo, vec3f(0.92), smoothstep(0.84, 0.9, abs(p.y) + 0.2 * (height - 0.5)));
    albedo = mix(albedo, vec3f(1.0), 0.85 * smoothstep(0.5, 0.68, detail(p * vec3f(2.4, 4.0, 2.4) + vec3f(iTime * 0.02, 0.0, 9.0))));

    // The three terms of the lesson
    let ambient = 0.09 * showAmbient;
    let diffuse = 1.15 * max(dot(normal, light), 0.0) * showDiffuse;
    let rim     = pow(1.0 - max(dot(normal, view), 0.0), 3.0) * showRim;
    let sky     = vec3f(0.3, 0.62, 1.0) * (0.25 + smoothstep(-0.3, 0.7, dot(normal, light)));
    return vec4f(albedo * (ambient + diffuse) + sky * rim, 1.0);
}
`,
    glsl: `float random(vec3 p) { return fract(sin(dot(p, vec3(12.99, 78.23, 37.72))) * 43758.55); }

float noise(vec3 p) {
    vec3 cell = floor(p);
    vec3 f    = fract(p);
    vec3 s    = f * f * (3.0 - 2.0 * f);
    float near = mix(mix(random(cell), random(cell + vec3(1.0, 0.0, 0.0)), s.x), mix(random(cell + vec3(0.0, 1.0, 0.0)), random(cell + vec3(1.0, 1.0, 0.0)), s.x), s.y);
    float far  = mix(mix(random(cell + vec3(0.0, 0.0, 1.0)), random(cell + vec3(1.0, 0.0, 1.0)), s.x), mix(random(cell + vec3(0.0, 1.0, 1.0)), random(cell + vec3(1.0, 1.0, 1.0)), s.x), s.y);
    return mix(near, far, s.z);
}

float detail(vec3 p) {
    float sum = 0.0;
    for (int i = 1; i <= 6; i++) {
        sum += noise(p) / exp2(float(i));
        p = p * 2.03 + 7.1;
    }
    return sum;
}

vec4 mainFragment(Varyings i) {
    vec3  normal = normalize(i.normal);
    vec3  view   = normalize(iScene.cameraPos - i.worldPos);
    float sun    = 1.05 + 0.75 * sin(iTime * 0.25);
    vec3  light  = normalize(vec3(sin(sun + 0.45), 0.5, cos(sun + 0.45)));

    // The map turns with the planet
    float turn = iTime * 0.04;
    vec3  p    = vec3(normal.x * cos(turn) - normal.z * sin(turn), normal.y, normal.x * sin(turn) + normal.z * cos(turn));
    float height = detail(p * 1.9 + 3.0);
    vec3  ground = mix(vec3(0.16, 0.36, 0.13), vec3(0.62, 0.47, 0.26), smoothstep(0.5, 0.62, detail(p * 3.0)));
    vec3  sea    = mix(vec3(0.01, 0.07, 0.24), vec3(0.03, 0.25, 0.42), smoothstep(0.38, 0.51, height));
    vec3  albedo = mix(sea, ground, smoothstep(0.505, 0.52, height));
    albedo = mix(albedo, vec3(0.92), smoothstep(0.84, 0.9, abs(p.y) + 0.2 * (height - 0.5)));
    albedo = mix(albedo, vec3(1.0), 0.85 * smoothstep(0.5, 0.68, detail(p * vec3(2.4, 4.0, 2.4) + vec3(iTime * 0.02, 0.0, 9.0))));

    // The three terms of the lesson
    float ambient = 0.09 * showAmbient;
    float diffuse = 1.15 * max(dot(normal, light), 0.0) * showDiffuse;
    float rim     = pow(1.0 - max(dot(normal, view), 0.0), 3.0) * showRim;
    vec3  sky     = vec3(0.3, 0.62, 1.0) * (0.25 + smoothstep(-0.3, 0.7, dot(normal, light)));
    return vec4(albedo * (ambient + diffuse) + sky * rim, 1.0);
}
`
};

export const STARS: Sources = {
    wgsl: `fn mainImage(fragUV : vec2f, fragCoord : vec2f) -> vec4f {
    // iChannel0 is the planet. Behind it, one star in some of the cells of a grid
    let planet = textureSampleLevel(iChannel0, bilinearSampler, fragUV, 0.0);
    let p      = fragCoord / iResolution.y * 26.0;
    let cell   = floor(p);
    let random = fract(sin(cell * mat2x2f(127.1, 311.7, 269.5, 183.3)) * 43758.55);
    let star   = smoothstep(0.09, 0.0, distance(fract(p), random * 0.8 + 0.1)) * pow(random.x, 6.0);
    return vec4f(mix(vec3f(0.012, 0.014, 0.03) + star, planet.rgb, planet.a), 1.0);
}
`,
    glsl: `vec4 mainImage(vec2 fragUV, vec2 fragCoord) {
    // iChannel0 is the planet. Behind it, one star in some of the cells of a grid
    vec4  planet = textureLod(iChannel0, fragUV, 0.0);
    vec2  p      = fragCoord / iResolution.y * 26.0;
    vec2  cell   = floor(p);
    vec2  random = fract(sin(cell * mat2(127.1, 311.7, 269.5, 183.3)) * 43758.55);
    float star   = smoothstep(0.09, 0.0, distance(fract(p), random * 0.8 + 0.1)) * pow(random.x, 6.0);
    return vec4(mix(vec3(0.012, 0.014, 0.03) + star, planet.rgb, planet.a), 1.0);
}
`
};
