import { createId, emptyChannels, type Channel, type Language, type ModelName, type Pass, type PassType, type Project } from './project';

export type Sources = Record<Language, string>;

const IMAGE: Sources = {
    wgsl: `fn mainImage(fragUV : vec2f, fragCoord : vec2f) -> vec4f {
    // fragUV goes from 0 to 1, fragCoord is in pixels
    let color = 0.5 + 0.5 * cos(iTime + fragUV.xyx + vec3f(0.0, 2.0, 4.0));

    return vec4f(color, 1.0);
}
`,
    glsl: `vec4 mainImage(vec2 fragUV, vec2 fragCoord) {
    // fragUV goes from 0 to 1, fragCoord is in pixels
    vec3 color = 0.5 + 0.5 * cos(iTime + fragUV.xyx + vec3(0.0, 2.0, 4.0));

    return vec4(color, 1.0);
}
`
};

const COMMON: Sources = {
    wgsl: `// Code here is available in every pass
const PI = 3.14159265;
`,
    glsl: `// Code here is available in every pass
const float PI = 3.14159265;
`
};

const BUFFER: Sources = {
    wgsl: `fn mainImage(fragUV : vec2f, fragCoord : vec2f) -> vec4f {
    return vec4f(fragUV, 0.0, 1.0);
}
`,
    glsl: `vec4 mainImage(vec2 fragUV, vec2 fragCoord) {
    return vec4(fragUV, 0.0, 1.0);
}
`
};

/** Places the model in the scene. Ends with a blank line, ready for the fragment code. */
export const MESH_VERTEX: Sources = {
    wgsl: `fn mainVertex(v : VertexInput) -> Varyings {
    var out : Varyings;
    out.worldPos = (iScene.model * vec4f(v.position, 1.0)).xyz;
    out.position = iScene.viewProjection * vec4f(out.worldPos, 1.0);
    out.normal   = (iScene.model * vec4f(v.normal, 0.0)).xyz;
    out.texcoord = v.uv;
    return out;
}

`,
    glsl: `Varyings mainVertex(VertexInput v) {
    Varyings o;
    o.worldPos = (iScene.model * vec4(v.position, 1.0)).xyz;
    o.position = iScene.viewProjection * vec4(o.worldPos, 1.0);
    o.normal   = (iScene.model * vec4(v.normal, 0.0)).xyz;
    o.texcoord = v.uv;
    return o;
}

`
};

const MESH: Sources = {
    wgsl: `${MESH_VERTEX.wgsl}fn mainFragment(in : Varyings) -> vec4f {
    let uv     = in.texcoord;
    let normal = normalize(in.normal);
    let light  = normalize(vec3f(0.6, 0.8, 0.5));
    let view   = normalize(iScene.cameraPos - in.worldPos);

    // Candy stripes, twisted around the surface
    let stripes = step(0.5, fract(uv.x * 12.0 + uv.y * 2.0));
    let base    = mix(vec3f(1.0, 0.45, 0.12), vec3f(0.1, 0.16, 0.62), stripes);

    let diffuse = max(dot(normal, light), 0.0);
    let rim     = pow(1.0 - max(dot(normal, view), 0.0), 3.0);

    let color = base * (0.15 + diffuse) + rim * vec3f(0.45, 0.75, 1.0);
    return vec4f(color, 1.0);
}
`,
    glsl: `${MESH_VERTEX.glsl}vec4 mainFragment(Varyings i) {
    vec2 uv     = i.texcoord;
    vec3 normal = normalize(i.normal);
    vec3 light  = normalize(vec3(0.6, 0.8, 0.5));
    vec3 view   = normalize(iScene.cameraPos - i.worldPos);

    // Candy stripes, twisted around the surface
    float stripes = step(0.5, fract(uv.x * 12.0 + uv.y * 2.0));
    vec3  base    = mix(vec3(1.0, 0.45, 0.12), vec3(0.1, 0.16, 0.62), stripes);

    float diffuse = max(dot(normal, light), 0.0);
    float rim     = pow(1.0 - max(dot(normal, view), 0.0), 3.0);

    vec3 color = base * (0.15 + diffuse) + rim * vec3(0.45, 0.75, 1.0);
    return vec4(color, 1.0);
}
`
};

const POST: Sources = {
    wgsl: `fn mainImage(fragUV : vec2f, fragCoord : vec2f) -> vec4f {
    // iChannel0 is the Mesh pass. Its alpha is 0 where there is no model
    let mesh = textureSample(iChannel0, bilinearSampler, fragUV);

    let center     = (fragCoord - 0.5 * iResolution) / iResolution.y;
    let background = mix(vec3f(0.17, 0.18, 0.24), vec3f(0.03, 0.03, 0.045), min(length(center) * 1.15, 1.0));

    let color = mix(background, mesh.rgb, mesh.a);
    return vec4f(color, 1.0);
}
`,
    glsl: `vec4 mainImage(vec2 fragUV, vec2 fragCoord) {
    // iChannel0 is the Mesh pass. Its alpha is 0 where there is no model
    vec4 mesh = texture(iChannel0, fragUV);

    vec2 center     = (fragCoord - 0.5 * iResolution) / iResolution.y;
    vec3 background = mix(vec3(0.17, 0.18, 0.24), vec3(0.03, 0.03, 0.045), min(length(center) * 1.15, 1.0));

    vec3 color = mix(background, mesh.rgb, mesh.a);
    return vec4(color, 1.0);
}
`
};

const TRAILS: Sources = {
    wgsl: `fn mainImage(fragUV : vec2f, fragCoord : vec2f) -> vec4f {
    // iChannel0 is this same buffer, one frame ago
    let drift    = vec2f(sin(fragUV.y * 9.0 + iTime), cos(fragUV.x * 9.0 - iTime)) * iTimeDelta * 0.05;
    let previous = textureSample(iChannel0, bilinearSampler, fragUV + drift).rgb;

    let p     = (fragCoord - 0.5 * iResolution) / iResolution.y;
    let spot  = vec2f(cos(iTime * 1.7), sin(iTime * 2.3)) * vec2f(0.4, 0.32);
    let spark = smoothstep(0.045, 0.02, distance(p, spot));
    let hue   = 0.5 + 0.5 * cos(iTime * 0.8 + vec3f(0.0, 2.0, 4.0));

    // Fade by time, not by frame, so it looks the same on every screen
    let fade = pow(0.4, iTimeDelta);
    return vec4f(max(previous * fade, hue * spark), 1.0);
}
`,
    glsl: `vec4 mainImage(vec2 fragUV, vec2 fragCoord) {
    // iChannel0 is this same buffer, one frame ago
    vec2 drift    = vec2(sin(fragUV.y * 9.0 + iTime), cos(fragUV.x * 9.0 - iTime)) * iTimeDelta * 0.05;
    vec3 previous = texture(iChannel0, fragUV + drift).rgb;

    vec2  p     = (fragCoord - 0.5 * iResolution) / iResolution.y;
    vec2  spot  = vec2(cos(iTime * 1.7), sin(iTime * 2.3)) * vec2(0.4, 0.32);
    float spark = smoothstep(0.045, 0.02, distance(p, spot));
    vec3  hue   = 0.5 + 0.5 * cos(iTime * 0.8 + vec3(0.0, 2.0, 4.0));

    // Fade by time, not by frame, so it looks the same on every screen
    float fade = pow(0.4, iTimeDelta);
    return vec4(max(previous * fade, hue * spark), 1.0);
}
`
};

const SHOW_BUFFER: Sources = {
    wgsl: `fn mainImage(fragUV : vec2f, fragCoord : vec2f) -> vec4f {
    let trails = textureSample(iChannel0, bilinearSampler, fragUV).rgb;
    return vec4f(trails + vec3f(0.02, 0.02, 0.035), 1.0);
}
`,
    glsl: `vec4 mainImage(vec2 fragUV, vec2 fragCoord) {
    vec3 trails = texture(iChannel0, fragUV).rgb;
    return vec4(trails + vec3(0.02, 0.02, 0.035), 1.0);
}
`
};

const STARTERS: Record<PassType, Sources> = { common: COMMON, buffer: BUFFER, mesh: MESH, image: IMAGE };

export function createPass(type: PassType, name: string, language: Language, options: { code?: Sources; channels?: Channel[]; model?: ModelName } = {}): Pass {
    const channels = emptyChannels();
    options.channels?.forEach((channel, i) => (channels[i] = channel));
    const pass: Pass = { id: createId(), type, name, code: (options.code ?? STARTERS[type])[language], channels };
    if (type === 'mesh') pass.model = options.model ?? 'torus';
    return pass;
}

const from = (pass: Pass): Channel => ({ kind: 'pass', passId: pass.id });

export const TEMPLATES = {
    fullscreen: {
        title: 'Fullscreen',
        description: 'One Image pass over the whole canvas',
        build: (language: Language) => [createPass('image', 'Image', language)]
    },
    mesh: {
        title: 'Mesh',
        description: 'A model with its own vertex and fragment code',
        build: (language: Language) => [createPass('mesh', 'Mesh', language)]
    },
    post: {
        title: 'Mesh + post-process',
        description: 'A model, then an Image pass on top',
        build: (language: Language) => {
            const mesh = createPass('mesh', 'Mesh', language);
            return [createPass('common', 'Common', language), mesh, createPass('image', 'Image', language, { code: POST, channels: [from(mesh)] })];
        }
    },
    feedback: {
        title: 'Feedback',
        description: 'A Buffer that reads its previous frame',
        build: (language: Language) => {
            const buffer = createPass('buffer', 'Buffer', language, { code: TRAILS });
            buffer.channels[0] = from(buffer);
            return [buffer, createPass('image', 'Image', language, { code: SHOW_BUFFER, channels: [from(buffer)] })];
        }
    }
} satisfies Record<string, { title: string; description: string; build: (language: Language) => Pass[] }>;

export type TemplateId = keyof typeof TEMPLATES;

export function createProject(template: TemplateId, language: Language, name = 'Untitled shader'): Project {
    return { version: 2, id: createId(), name, language, passes: TEMPLATES[template].build(language), updatedAt: Date.now() };
}
