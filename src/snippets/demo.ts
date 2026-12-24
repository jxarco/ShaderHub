import { createId, type Language, type Project } from '@/format/project';
import { createPass, type Sources } from '@/format/templates';
import { catalog } from './catalog';
import { collect, readDefinitions } from './definitions';
import type { Demo, Snippet } from './snippets';

/** Turns the few lines of a demo into a whole shader. */

const WGSL_TYPES: Record<string, string> = { vec2: 'vec2f', vec3: 'vec3f', vec4: 'vec4f', mat2: 'mat2x2f', mat3: 'mat3x3f', float: 'f32', int: 'i32' };

/** Only what demos are made of: declarations that never change, and calls. */
export function demoIn(language: Language, code: string): string {
    if (language === 'glsl') return code;
    return code
        .replace(/^(?:float|int|vec[234]|mat[23])(?= \w+ =)/gm, 'let')
        .replace(/\b(vec[234]|mat[23]|float|int)\(/g, (_, type: string) => `${WGSL_TYPES[type]}(`)
        .replace(/\batan\(/g, 'atan2(');
}

const CENTER: Sources = {
    wgsl: '    let p = (fragCoord - 0.5 * iResolution) / iResolution.y;\n',
    glsl: '    vec2 p = (fragCoord - 0.5 * iResolution) / iResolution.y;\n'
};
const image = (language: Language, body: string) => `${language === 'wgsl' ? 'fn mainImage(fragUV : vec2f, fragCoord : vec2f) -> vec4f' : 'vec4 mainImage(vec2 fragUV, vec2 fragCoord)'} {\n${body}}\n`;

/** Around the lines of the demo. $ is the last one. */
const FRAMES: Record<Demo['show'], Sources> = {
    value: {
        wgsl: `    let value = clamp($, 0.0, 1.0);
    let color = mix(mix(vec3f(0.05, 0.04, 0.12), vec3f(0.42, 0.36, 0.85), smoothstep(0.0, 0.55, value)), vec3f(1.0, 0.9, 0.8), smoothstep(0.45, 1.0, value));
    return vec4f(color, 1.0);
`,
        glsl: `    float value = clamp($, 0.0, 1.0);
    vec3 color = mix(mix(vec3(0.05, 0.04, 0.12), vec3(0.42, 0.36, 0.85), smoothstep(0.0, 0.55, value)), vec3(1.0, 0.9, 0.8), smoothstep(0.45, 1.0, value));
    return vec4(color, 1.0);
`
    },
    color: {
        wgsl: `    return vec4f($, 1.0);
`,
        glsl: `    return vec4($, 1.0);
`
    },
    shape: {
        wgsl: `    let d = $;

    // Purple inside, dark outside, and a line for every step away from the border
    let lines = 0.86 + 0.14 * cos(d * 130.0);
    let color = mix(vec3f(0.62, 0.56, 1.0), vec3f(0.16, 0.14, 0.26), antialias(-d)) * lines * (0.7 + 0.3 * exp(-6.0 * abs(d)));
    return vec4f(mix(color, vec3f(1.0, 0.94, 0.86), antialiasLine(d, 3.0)), 1.0);
`,
        glsl: `    float d = $;

    // Purple inside, dark outside, and a line for every step away from the border
    float lines = 0.86 + 0.14 * cos(d * 130.0);
    vec3 color = mix(vec3(0.62, 0.56, 1.0), vec3(0.16, 0.14, 0.26), antialias(-d)) * lines * (0.7 + 0.3 * exp(-6.0 * abs(d)));
    return vec4(mix(color, vec3(1.0, 0.94, 0.86), antialiasLine(d, 3.0)), 1.0);
`
    },
    solid: {
        wgsl: `    let turn = iTime * 0.5;
    let eye = vec3f(3.2 * cos(turn), 1.7, 3.2 * sin(turn));
    let ray = rayDirection(p, eye, vec3f(0.0), 1.7);
    let background = mix(vec3f(0.2, 0.18, 0.32), vec3f(0.06, 0.055, 0.1), length(p));

    let t = rayMarch(eye, ray);
    if (t < 0.0) {
        return vec4f(background, 1.0);
    }
    let at = eye + ray * t;
    let normal = mapNormal(at);
    let light = normalize(vec3f(cos(turn + 0.9), 1.1, sin(turn + 0.9)));

    var color = vec3f(1.0, 0.56, 0.32) * softLight(normal, light) * (0.45 + 0.55 * softShadow(at, light, 10.0));
    color = color * ambientOcclusion(at, normal) + specular(normal, -ray, light, 50.0) * 0.4;
    color += vec3f(0.45, 0.4, 1.0) * fresnel(normal, -ray, 3.0) * 0.6;
    return vec4f(color, 1.0);
`,
        glsl: `    float turn = iTime * 0.5;
    vec3 eye = vec3(3.2 * cos(turn), 1.7, 3.2 * sin(turn));
    vec3 ray = rayDirection(p, eye, vec3(0.0), 1.7);
    vec3 background = mix(vec3(0.2, 0.18, 0.32), vec3(0.06, 0.055, 0.1), length(p));

    float t = rayMarch(eye, ray);
    if (t < 0.0) {
        return vec4(background, 1.0);
    }
    vec3 at = eye + ray * t;
    vec3 normal = mapNormal(at);
    vec3 light = normalize(vec3(cos(turn + 0.9), 1.1, sin(turn + 0.9)));

    vec3 color = vec3(1.0, 0.56, 0.32) * softLight(normal, light) * (0.45 + 0.55 * softShadow(at, light, 10.0));
    color = color * ambientOcclusion(at, normal) + specular(normal, -ray, light, 50.0) * 0.4;
    color += vec3(0.45, 0.4, 1.0) * fresnel(normal, -ray, 3.0) * 0.6;
    return vec4(color, 1.0);
`
    },
    curve: {
        wgsl: `    let y = $;

    // The curve, what is under it, and the lines for 0 and 1
    let d = (point.y - y) / length(vec2f(dpdx(y) / fwidth(point.x), 1.0));
    let border = antialiasLine(point.y, 1.0) + antialiasLine(point.y - 1.0, 1.0);
    var color = mix(vec3f(0.09, 0.08, 0.15), vec3f(0.3, 0.26, 0.6), step(point.y, y) * step(0.0, point.y) * 0.6);
    color = mix(color, vec3f(0.5, 0.5, 0.6), 0.5 * border);
    color = mix(color, vec3f(1.0, 0.72, 0.42), smoothstep(0.022, 0.012, abs(d)));
    return vec4f(color, 1.0);
`,
        glsl: `    float y = $;

    // The curve, what is under it, and the lines for 0 and 1
    float d = (point.y - y) / length(vec2(dFdx(y) / fwidth(point.x), 1.0));
    float border = antialiasLine(point.y, 1.0) + antialiasLine(point.y - 1.0, 1.0);
    vec3 color = mix(vec3(0.09, 0.08, 0.15), vec3(0.3, 0.26, 0.6), step(point.y, y) * step(0.0, point.y) * 0.6);
    color = mix(color, vec3(0.5, 0.5, 0.6), 0.5 * border);
    color = mix(color, vec3(1.0, 0.72, 0.42), smoothstep(0.022, 0.012, abs(d)));
    return vec4(color, 1.0);
`
    }
};

const POINT: Sources = {
    wgsl: '    // From 0 to 1, with some room above and below\n    let point = vec2f(fragUV.x, fragUV.y * 1.4 - 0.2);\n    let x = point.x;\n',
    glsl: '    // From 0 to 1, with some room above and below\n    vec2 point = vec2(fragUV.x, fragUV.y * 1.4 - 0.2);\n    float x = point.x;\n'
};

/** The demo as the code of an Image pass, with everything that it needs. */
export function demoCode({ demo: { show, code } }: Snippet, language: Language): string {
    const lines = demoIn(language, code).split('\n');
    const last = lines.pop()!;
    const before = lines.map((line) => `    ${line}\n`).join('');

    let main = '';
    let frame = FRAMES[show][language];
    if (show === 'solid') {
        const head = language === 'wgsl' ? 'fn map(p : vec3f) -> f32' : 'float map(vec3 p)';
        main = `// The scene: the distance from a point to the closest thing\n${head} {\n${before}    return ${last};\n}\n\n`;
    } else {
        frame = before + frame;
    }
    const start = show === 'curve' ? POINT[language] : /\bp\b/.test(frame + last) ? CENTER[language].replace('(', show === 'shape' ? '0.8 * (' : '(') : '';
    main += image(language, start + frame.replace('$', () => last));

    // What the demo defines goes before what the library has with the same name
    const own = new Map(readDefinitions(main, language).map((definition) => [definition.name, definition]));
    return `${collect(['mainImage'], new Map([...catalog(language), ...own]))
        .map((definition) => definition.code)
        .join('\n\n')}\n`;
}

export function demoProject(snippet: Snippet, language: Language): Project {
    const code = demoCode(snippet, language);
    return { version: 2, id: createId(), name: snippet.name, language, passes: [createPass('image', 'Image', language, { code: { wgsl: code, glsl: code } })], updatedAt: Date.now() };
}
