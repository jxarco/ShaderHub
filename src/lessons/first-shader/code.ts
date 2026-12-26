import type { Sources } from '@/format/templates';

/** The code of the lesson: a sunset, one line after another. */

const wgsl = (body: string) => `fn mainImage(fragUV : vec2f, fragCoord : vec2f) -> vec4f {\n${body}\n}`;
const glsl = (body: string) => `vec4 mainImage(vec2 fragUV, vec2 fragCoord) {\n${body}\n}`;
const both = (inWgsl: string, inGlsl: string): Sources => ({ wgsl: wgsl(inWgsl), glsl: glsl(inGlsl) });

export const FLAT = both(
    `    let color = vec3f(1.0, 0.45, 0.12);
    return vec4f(color, 1.0);`,
    `    vec3 color = vec3(1.0, 0.45, 0.12);
    return vec4(color, 1.0);`
);

export const SKY = both(
    `    let orange = vec3f(1.0, 0.45, 0.12);
    let navy   = vec3f(0.06, 0.08, 0.32);

    let height = fragUV.y;
    let color  = mix(orange, navy, height);
    return vec4f(color, 1.0);`,
    `    vec3 orange = vec3(1.0, 0.45, 0.12);
    vec3 navy   = vec3(0.06, 0.08, 0.32);

    float height = fragUV.y;
    vec3  color  = mix(orange, navy, height);
    return vec4(color, 1.0);`
);

export const SUN = both(
    `    let orange = vec3f(1.0, 0.45, 0.12);
    let navy   = vec3f(0.06, 0.08, 0.32);
    let sky    = mix(orange, navy, fragUV.y);

    let sun   = vec2f(0.5, 0.4);
    let far   = distance(fragUV, sun);
    let glow  = 0.05 / far;
    let color = sky + vec3f(1.0, 0.7, 0.4) * glow;
    return vec4f(color, 1.0);`,
    `    vec3 orange = vec3(1.0, 0.45, 0.12);
    vec3 navy   = vec3(0.06, 0.08, 0.32);
    vec3 sky    = mix(orange, navy, fragUV.y);

    vec2  sun   = vec2(0.5, 0.4);
    float far   = distance(fragUV, sun);
    float glow  = 0.05 / far;
    vec3  color = sky + vec3(1.0, 0.7, 0.4) * glow;
    return vec4(color, 1.0);`
);

export const TIME = both(
    `    let orange = vec3f(1.0, 0.45, 0.12);
    let navy   = vec3f(0.06, 0.08, 0.32);
    let sky    = mix(orange, navy, fragUV.y);

    let speed  = 1.0;
    let height = 0.4 + 0.2 * sin(iTime * speed);

    let sun   = vec2f(0.5, height);
    let far   = distance(fragUV, sun);
    let glow  = 0.05 / far;
    let color = sky + vec3f(1.0, 0.7, 0.4) * glow;
    return vec4f(color, 1.0);`,
    `    vec3 orange = vec3(1.0, 0.45, 0.12);
    vec3 navy   = vec3(0.06, 0.08, 0.32);
    vec3 sky    = mix(orange, navy, fragUV.y);

    float speed  = 1.0;
    float height = 0.4 + 0.2 * sin(iTime * speed);

    vec2  sun   = vec2(0.5, height);
    float far   = distance(fragUV, sun);
    float glow  = 0.05 / far;
    vec3  color = sky + vec3(1.0, 0.7, 0.4) * glow;
    return vec4(color, 1.0);`
);

/** A sun with an edge, so it can be seen that it is not round. */
const withShape = (inWgsl: string, inGlsl: string) =>
    both(
        `    let orange = vec3f(1.0, 0.45, 0.12);
    let navy   = vec3f(0.06, 0.08, 0.32);
    let yellow = vec3f(1.0, 0.85, 0.5);
    let sky    = mix(orange, navy, fragUV.y);

    let sun   = vec2f(0.5, 0.5);
    let toSun = ${inWgsl};
    let far   = length(toSun);

    // 1 where far is less than 0.3, and 0 in the rest
    let inside = step(far, 0.3);
    let color  = mix(sky, yellow, inside);
    return vec4f(color, 1.0);`,
        `    vec3 orange = vec3(1.0, 0.45, 0.12);
    vec3 navy   = vec3(0.06, 0.08, 0.32);
    vec3 yellow = vec3(1.0, 0.85, 0.5);
    vec3 sky    = mix(orange, navy, fragUV.y);

    vec2  sun   = vec2(0.5, 0.5);
    vec2  toSun = ${inGlsl};
    float far   = length(toSun);

    // 1 where far is less than 0.3, and 0 in the rest
    float inside = step(far, 0.3);
    vec3  color  = mix(sky, yellow, inside);
    return vec4(color, 1.0);`
    );
export const EGG = withShape('fragUV - sun', 'fragUV - sun');
export const ROUND = withShape('(fragUV - sun) * vec2f(iResolution.x / iResolution.y, 1.0)', '(fragUV - sun) * vec2(iResolution.x / iResolution.y, 1.0)');

const withHeight = (height: string) =>
    both(
        `    let orange  = vec3f(1.0, 0.45, 0.12);
    let navy    = vec3f(0.06, 0.08, 0.32);
    let aspect  = iResolution.x / iResolution.y;
    let horizon = 0.4;

    // How high this pixel is over the horizon
    let height = ${height};

    let sky   = mix(orange, navy, height * 1.6);
    let toSun = vec2f((fragUV.x - 0.5) * aspect, height - 0.2);
    let glow  = 0.05 / length(toSun);
    let color = sky + vec3f(1.0, 0.7, 0.4) * glow;

    // Under the horizon there is less light
    let light = mix(0.6, 1.0, step(horizon, fragUV.y));
    return vec4f(color * light, 1.0);`,
        `    vec3  orange  = vec3(1.0, 0.45, 0.12);
    vec3  navy    = vec3(0.06, 0.08, 0.32);
    float aspect  = iResolution.x / iResolution.y;
    float horizon = 0.4;

    // How high this pixel is over the horizon
    float height = ${height};

    vec3  sky   = mix(orange, navy, height * 1.6);
    vec2  toSun = vec2((fragUV.x - 0.5) * aspect, height - 0.2);
    float glow  = 0.05 / length(toSun);
    vec3  color = sky + vec3(1.0, 0.7, 0.4) * glow;

    // Under the horizon there is less light
    float light = mix(0.6, 1.0, step(horizon, fragUV.y));
    return vec4(color * light, 1.0);`
    );
export const DRY = withHeight('fragUV.y - horizon');
export const SEA = withHeight('abs(fragUV.y - horizon)');

/** The one of the first figure, with a switch for each part. */
export const SUNSET: Sources = {
    wgsl: `fn mainImage(fragUV : vec2f, fragCoord : vec2f) -> vec4f {
    let aspect  = iResolution.x / iResolution.y;
    let horizon = 0.38;
    let time    = iTime * showTime;

    // Under the horizon the height is folded, so the sea is the sky upside down
    let deep   = max(horizon - fragUV.y, 0.0) * showSea;
    let height = mix(fragUV.y - horizon, abs(fragUV.y - horizon), showSea);
    let ripple = sin(2.6 / (deep + 0.03) + time * 1.6) * min(deep * 0.35, 0.05);
    let place  = vec2f((fragUV.x - 0.5) * aspect + ripple, height);

    // The sky, from its height
    let low    = mix(vec3f(1.0, 0.36, 0.14), vec3f(0.62, 0.16, 0.34), smoothstep(0.0, 0.3, height));
    let sky    = mix(low, vec3f(0.05, 0.06, 0.24), smoothstep(0.08, 0.62, height)) * showSky;

    // The sun, from how far it is
    let far    = distance(place, vec2f(0.0, 0.17 + 0.06 * sin(time * 0.5)));
    let glow   = (0.035 / far + smoothstep(0.108, 0.1, far)) * showSun;

    let water  = 1.0 - 0.45 * smoothstep(0.0, 0.004, deep);
    return vec4f((sky + vec3f(1.0, 0.66, 0.34) * glow) * water, 1.0);
}
`,
    glsl: `vec4 mainImage(vec2 fragUV, vec2 fragCoord) {
    float aspect  = iResolution.x / iResolution.y;
    float horizon = 0.38;
    float time    = iTime * showTime;

    // Under the horizon the height is folded, so the sea is the sky upside down
    float deep   = max(horizon - fragUV.y, 0.0) * showSea;
    float height = mix(fragUV.y - horizon, abs(fragUV.y - horizon), showSea);
    float ripple = sin(2.6 / (deep + 0.03) + time * 1.6) * min(deep * 0.35, 0.05);
    vec2  place  = vec2((fragUV.x - 0.5) * aspect + ripple, height);

    // The sky, from its height
    vec3  low    = mix(vec3(1.0, 0.36, 0.14), vec3(0.62, 0.16, 0.34), smoothstep(0.0, 0.3, height));
    vec3  sky    = mix(low, vec3(0.05, 0.06, 0.24), smoothstep(0.08, 0.62, height)) * showSky;

    // The sun, from how far it is
    float far    = distance(place, vec2(0.0, 0.17 + 0.06 * sin(time * 0.5)));
    float glow   = (0.035 / far + smoothstep(0.108, 0.1, far)) * showSun;

    float water  = 1.0 - 0.45 * smoothstep(0.0, 0.004, deep);
    return vec4((sky + vec3(1.0, 0.66, 0.34) * glow) * water, 1.0);
}
`
};

/** Without the switches, which only exist in the figure. */
const alone = (code: string) =>
    code
        .replace(/ \* show(?:Sea|Sky|Time)\b/g, '')
        .replace(/mix\(fragUV\.y - horizon, (abs\(fragUV\.y - horizon\)), showSea\)/, '$1')
        .replace(/\((0\.035.*)\) \* showSun/, '$1');
export const SUNSET_ALONE: Sources = { wgsl: alone(SUNSET.wgsl), glsl: alone(SUNSET.glsl) };
