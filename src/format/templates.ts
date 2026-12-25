import { createId, DEFAULT_VOLUME_SIZE, emptyChannels, type Channel, type Language, type ModelName, type Pass, type PassType, type Project, type VolumeSize } from './project';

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

    // Candy stripes, twisted around the surface. fwidth is the size of a pixel, for a smooth edge
    let across  = uv.x * 12.0 + uv.y * 2.0;
    let pixel   = fwidth(across);
    let stripes = smoothstep(-pixel, pixel, 0.25 - abs(fract(across - 0.25) - 0.5));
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

    // Candy stripes, twisted around the surface. fwidth is the size of a pixel, for a smooth edge
    float across  = uv.x * 12.0 + uv.y * 2.0;
    float pixel   = fwidth(across);
    float stripes = smoothstep(-pixel, pixel, 0.25 - abs(fract(across - 0.25) - 0.5));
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

const VOLUME: Sources = {
    wgsl: `fn mainVolume(uvw : vec3f, voxel : vec3i) -> vec4f {
    // uvw goes from 0 to 1, voxel counts from 0 to VOLUME_SIZE - 1
    let ball = step(length(uvw - 0.5), 0.5);

    return vec4f(uvw * ball, ball);
}
`,
    glsl: `vec4 mainVolume(vec3 uvw, ivec3 voxel) {
    // uvw goes from 0 to 1, voxel counts from 0 to VOLUME_SIZE - 1
    float ball = step(length(uvw - 0.5), 0.5);

    return vec4(uvw * ball, ball);
}
`
};

const COMPUTE: Sources = {
    wgsl: `// Runs for every pixel. Row 0 is the bottom of the picture
fn mainCompute(id : vec3u) {
    let size = textureDimensions(screen);
    if (id.x >= size.x || id.y >= size.y) { return; }

    let uv    = (vec2f(id.xy) + 0.5) / vec2f(size);
    let color = 0.5 + 0.5 * cos(iTime + uv.xyx + vec3f(0.0, 2.0, 4.0));

    textureStore(screen, id.xy, vec4f(color, 1.0));
}
`,
    // WebGL has no compute: this is only here to have both languages
    glsl: ''
};

const PARTICLES: Sources = {
    wgsl: `struct Particle {
    position : vec2f,
    velocity : vec2f,
}

const COUNT = 32768;

// Memory that stays from one frame to the next
#storage particles array<Particle, COUNT>

fn random(seed : u32) -> f32 {
    var n = seed * 747796405u + 2891336453u;
    n = ((n >> ((n >> 28u) + 4u)) ^ n) * 277803737u;
    return f32((n >> 22u) ^ n) / 4294967295.0;
}

// Only in the first frame: 512 groups of 64 particles
#dispatch_once start
#workgroup_count start 512 1 1
@compute @workgroup_size(64)
fn start(@builtin(global_invocation_id) id : vec3u) {
    let place = vec2f(random(id.x * 2u), random(id.x * 2u + 1u));
    particles[id.x] = Particle(place * vec2f(iResolution.x / iResolution.y, 1.0), vec2f(0.0));
}

#workgroup_count update 512 1 1
@compute @workgroup_size(64)
fn update(@builtin(global_invocation_id) id : vec3u) {
    let area = vec2f(iResolution.x / iResolution.y, 1.0);
    let step = min(iTimeDelta, 0.03);
    var p = particles[id.x];

    // A wind that turns, and the mouse, which pulls while you press
    let wind = vec2f(sin(p.position.y * 9.0 + iTime * 0.6) + sin(p.position.x * 4.0), cos(p.position.x * 8.0 - iTime * 0.5));
    let pull = iMouse.pos / iResolution.y - p.position;
    var force = wind * 0.35;
    if (iMouse.press >= 0.0) { force += normalize(pull + 1e-4) * 0.9 / (0.25 + length(pull)); }

    p.velocity = (p.velocity + force * step) * exp(-1.4 * step);
    p.position = fract((p.position + p.velocity * step) / area) * area;
    particles[id.x] = p;

    // Fast ones are warmer
    let speed = saturate(length(p.velocity) * 3.0);
    let color = mix(vec3f(0.1, 0.35, 1.0), vec3f(1.0, 0.5, 0.15), speed);
    textureStore(screen, vec2u(p.position * iResolution.y), vec4f(color, 1.0));
}
`,
    glsl: ''
};

const GLOW: Sources = {
    wgsl: `fn mainImage(fragUV : vec2f, fragCoord : vec2f) -> vec4f {
    // iChannel0 has the particles, and iChannel1 is this same pass, one frame ago
    let dots  = textureSample(iChannel0, bilinearSampler, fragUV).rgb;
    let trail = textureSample(iChannel1, bilinearSampler, fragUV).rgb;
    return vec4f(max(dots, trail * exp(-5.0 * iTimeDelta)), 1.0);
}
`,
    glsl: ''
};

const SPECTRUM: Sources = {
    wgsl: `fn mainImage(fragUV : vec2f, fragCoord : vec2f) -> vec4f {
    let p     = (fragCoord - 0.5 * iResolution) / iResolution.y;
    let angle = abs(atan2(p.x, -p.y)) / 3.14159;

    // iChannel0 is the sound: its spectrum in the first row, and its wave in the second one
    let level = textureLoad(iChannel0, vec2i(i32(angle * 200.0), 0), 0).x;
    let bass  = textureLoad(iChannel0, vec2i(4, 0), 0).x;
    let wave  = textureLoad(iChannel0, vec2i(i32(fragUV.x * 511.0), 1), 0).x - 0.5;

    let radius = 0.16 + 0.05 * bass;
    let bars   = smoothstep(0.35, 0.3, abs(fract(angle * 40.0) - 0.5));
    let ring   = step(radius, length(p)) * step(length(p), radius + 0.01 + level * level * 0.28);
    let line   = smoothstep(0.006, 0.0, abs(p.y + 0.4 - wave * 0.2));

    let hue   = 0.5 + 0.5 * cos(6.283 * angle + iTime * 0.5 + vec3f(0.0, 2.0, 4.0));
    let color = hue * ring * bars + vec3f(line) * 0.7 + hue * bass * 0.12 * (1.0 - length(p));
    return vec4f(color, 1.0);
}
`,
    glsl: `vec4 mainImage(vec2 fragUV, vec2 fragCoord) {
    vec2  p     = (fragCoord - 0.5 * iResolution) / iResolution.y;
    float angle = abs(atan(p.x, -p.y)) / 3.14159;

    // iChannel0 is the sound: its spectrum in the first row, and its wave in the second one
    float level = texelFetch(iChannel0, ivec2(int(angle * 200.0), 0), 0).x;
    float bass  = texelFetch(iChannel0, ivec2(4, 0), 0).x;
    float wave  = texelFetch(iChannel0, ivec2(int(fragUV.x * 511.0), 1), 0).x - 0.5;

    float radius = 0.16 + 0.05 * bass;
    float bars   = smoothstep(0.35, 0.3, abs(fract(angle * 40.0) - 0.5));
    float ring   = step(radius, length(p)) * step(length(p), radius + 0.01 + level * level * 0.28);
    float line   = smoothstep(0.006, 0.0, abs(p.y + 0.4 - wave * 0.2));

    vec3 hue   = 0.5 + 0.5 * cos(6.283 * angle + iTime * 0.5 + vec3(0.0, 2.0, 4.0));
    vec3 color = hue * ring * bars + vec3(line) * 0.7 + hue * bass * 0.12 * (1.0 - length(p));
    return vec4(color, 1.0);
}
`
};

const MOVE: Sources = {
    wgsl: `// Keeps where the ball is, and its speed, in every pixel. iChannel0 is this same buffer, and iChannel1 the keyboard
fn axis(less : i32, more : i32) -> f32 { return keyDown(iChannel1, more) - keyDown(iChannel1, less); }

fn mainImage(fragUV : vec2f, fragCoord : vec2f) -> vec4f {
    if (iFrame == 0) { return vec4f(0.0); }
    let state = textureLoad(iChannel0, vec2i(0), 0);

    // The arrows, or A, D, S and W
    let wanted = clamp(vec2f(axis(37, 39) + axis(65, 68), axis(40, 38) + axis(83, 87)), vec2f(-1.0), vec2f(1.0));
    let speed  = mix(state.zw, wanted * 1.1, 1.0 - exp(-9.0 * iTimeDelta));

    let limit = 0.5 * vec2f(iResolution.x / iResolution.y, 1.0) - 0.06;
    return vec4f(clamp(state.xy + speed * iTimeDelta, -limit, limit), speed);
}
`,
    glsl: `// Keeps where the ball is, and its speed, in every pixel. iChannel0 is this same buffer, and iChannel1 the keyboard
float axis(int less, int more) { return keyDown(iChannel1, more) - keyDown(iChannel1, less); }

vec4 mainImage(vec2 fragUV, vec2 fragCoord) {
    if (iFrame == 0) return vec4(0.0);
    vec4 state = texelFetch(iChannel0, ivec2(0), 0);

    // The arrows, or A, D, S and W
    vec2 wanted = clamp(vec2(axis(37, 39) + axis(65, 68), axis(40, 38) + axis(83, 87)), vec2(-1.0), vec2(1.0));
    vec2 speed  = mix(state.zw, wanted * 1.1, 1.0 - exp(-9.0 * iTimeDelta));

    vec2 limit = 0.5 * vec2(iResolution.x / iResolution.y, 1.0) - 0.06;
    return vec4(clamp(state.xy + speed * iTimeDelta, -limit, limit), speed);
}
`
};

const BALL: Sources = {
    wgsl: `fn mainImage(fragUV : vec2f, fragCoord : vec2f) -> vec4f {
    let state = textureLoad(iChannel0, vec2i(0), 0);
    let p     = (fragCoord - 0.5 * iResolution) / iResolution.y;

    // Stretches with its speed
    let along   = normalize(state.zw + 1e-5);
    let stretch = 1.0 + 0.5 * length(state.zw);
    let away    = p - state.xy;
    let place   = vec2f(dot(away, along) / stretch, dot(away, vec2f(-along.y, along.x)) * stretch);
    let ball    = smoothstep(0.06, 0.056, length(place));

    // Space changes the color, and lights everything up for a moment
    let color = mix(vec3f(1.0, 0.45, 0.12), vec3f(0.3, 0.75, 1.0), keyState(iChannel1, 32));
    let grid  = smoothstep(0.03, 0.0, min(fract(p.x * 10.0), fract(p.y * 10.0)));
    return vec4f(mix(vec3f(0.05, 0.05, 0.08) + grid * 0.06 + keyPressed(iChannel1, 32), color, ball), 1.0);
}
`,
    glsl: `vec4 mainImage(vec2 fragUV, vec2 fragCoord) {
    vec4 state = texelFetch(iChannel0, ivec2(0), 0);
    vec2 p     = (fragCoord - 0.5 * iResolution) / iResolution.y;

    // Stretches with its speed
    vec2  along   = normalize(state.zw + 1e-5);
    float stretch = 1.0 + 0.5 * length(state.zw);
    vec2  away    = p - state.xy;
    vec2  place   = vec2(dot(away, along) / stretch, dot(away, vec2(-along.y, along.x)) * stretch);
    float ball    = smoothstep(0.06, 0.056, length(place));

    // Space changes the color, and lights everything up for a moment
    vec3  color = mix(vec3(1.0, 0.45, 0.12), vec3(0.3, 0.75, 1.0), keyState(iChannel1, 32));
    float grid  = smoothstep(0.03, 0.0, min(fract(p.x * 10.0), fract(p.y * 10.0)));
    return vec4(mix(vec3(0.05, 0.05, 0.08) + grid * 0.06 + keyPressed(iChannel1, 32), color, ball), 1.0);
}
`
};

const MIRROR: Sources = {
    wgsl: `${MESH_VERTEX.wgsl}fn mainFragment(in : Varyings) -> vec4f {
    let normal = normalize(in.normal);
    let view   = normalize(in.worldPos - iScene.cameraPos);

    // iChannel0 is the cubemap: it is read with a direction
    let color   = textureSample(iChannel0, trilinearSampler, reflect(view, normal)).rgb;
    let fresnel = pow(1.0 + dot(view, normal), 4.0);
    return vec4f(color * mix(vec3f(1.0, 0.78, 0.45), vec3f(1.0), fresnel), 1.0);
}
`,
    glsl: `${MESH_VERTEX.glsl}vec4 mainFragment(Varyings i) {
    vec3 normal = normalize(i.normal);
    vec3 view   = normalize(i.worldPos - iScene.cameraPos);

    // iChannel0 is the cubemap: it is read with a direction
    vec3  color   = texture(iChannel0, reflect(view, normal)).rgb;
    float fresnel = pow(1.0 + dot(view, normal), 4.0);
    return vec4(color * mix(vec3(1.0, 0.78, 0.45), vec3(1.0), fresnel), 1.0);
}
`
};

const SKY: Sources = {
    wgsl: `fn mainImage(fragUV : vec2f, fragCoord : vec2f) -> vec4f {
    // iChannel0 is the Mesh pass, and iChannel1 the cubemap
    let mesh = textureSample(iChannel0, bilinearSampler, fragUV);

    // Where the camera looks through this pixel
    let place = fragUV * 2.0 - 1.0;
    let ray   = vec4f(place.x / iScene.projection[0][0], place.y / iScene.projection[1][1], -1.0, 0.0);
    let sky   = textureSample(iChannel1, trilinearSampler, (transpose(iScene.view) * ray).xyz).rgb;

    return vec4f(mix(sky, mesh.rgb, mesh.a), 1.0);
}
`,
    glsl: `vec4 mainImage(vec2 fragUV, vec2 fragCoord) {
    // iChannel0 is the Mesh pass, and iChannel1 the cubemap
    vec4 mesh = texture(iChannel0, fragUV);

    // Where the camera looks through this pixel
    vec2 place = fragUV * 2.0 - 1.0;
    vec4 ray   = vec4(place.x / iScene.projection[0][0], place.y / iScene.projection[1][1], -1.0, 0.0);
    vec3 sky   = texture(iChannel1, (transpose(iScene.view) * ray).xyz).rgb;

    return vec4(mix(sky, mesh.rgb, mesh.a), 1.0);
}
`
};

/** Grows from its middle, one layer at a time. */
const CRYSTAL: Sources = {
    wgsl: `// iChannel0 is this same volume, one frame ago. Each voxel has a color, and in w the turn
// when it was born. It is 0 in the empty ones
fn born(voxel : vec3i) -> i32 {
    if (any(voxel < vec3i(0)) || any(voxel >= vec3i(VOLUME_SIZE))) { return 0; }
    return i32(textureLoad(iChannel0, voxel, 0).w);
}

fn mainVolume(uvw : vec3f, voxel : vec3i) -> vec4f {
    // It grows until it touches the sides, waits, and goes back
    const GROWN = VOLUME_SIZE / 2;
    let turn = i32(iTime * 10.0) % (GROWN * 3);
    let old  = textureLoad(iChannel0, voxel, 0);
    if (turn == 0) { return select(vec4f(0.0), vec4f(1.0), all(voxel == vec3i(GROWN))); }
    if (old.w > f32(GROWN * 3 - turn)) { return vec4f(0.0); }
    if (old.w > 0.0 || turn >= GROWN) { return old; }

    // An empty voxel fills up when it touches only one of the others
    var sides  = array(vec3i(1, 0, 0), vec3i(0, 1, 0), vec3i(0, 0, 1));
    var touching = 0;
    for (var i = 0; i < 3; i++) {
        for (var side = -1; side <= 1; side += 2) {
            let other = born(voxel + sides[i] * side);
            if (other > 0 && other <= turn) { touching++; }
        }
    }
    if (touching != 1) { return vec4f(0.0); }

    let color = 0.55 + 0.45 * cos(6.283 * (f32(turn) / f32(GROWN) * 0.8 + vec3f(0.0, 0.2, 0.45)));
    return vec4f(color, f32(turn + 1));
}
`,
    glsl: `// iChannel0 is this same volume, one frame ago. Each voxel has a color, and in w the turn
// when it was born. It is 0 in the empty ones
int born(ivec3 voxel) {
    if (any(lessThan(voxel, ivec3(0))) || any(greaterThanEqual(voxel, ivec3(VOLUME_SIZE)))) return 0;
    return int(texelFetch(iChannel0, voxel, 0).w);
}

vec4 mainVolume(vec3 uvw, ivec3 voxel) {
    // It grows until it touches the sides, waits, and goes back
    const int GROWN = VOLUME_SIZE / 2;
    int  turn = int(iTime * 10.0) % (GROWN * 3);
    vec4 old  = texelFetch(iChannel0, voxel, 0);
    if (turn == 0) return voxel == ivec3(GROWN) ? vec4(1.0) : vec4(0.0);
    if (old.w > float(GROWN * 3 - turn)) return vec4(0.0);
    if (old.w > 0.0 || turn >= GROWN) return old;

    // An empty voxel fills up when it touches only one of the others
    ivec3 sides[3] = ivec3[](ivec3(1, 0, 0), ivec3(0, 1, 0), ivec3(0, 0, 1));
    int touching = 0;
    for (int i = 0; i < 3; i++) {
        for (int side = -1; side <= 1; side += 2) {
            int other = born(voxel + sides[i] * side);
            if (other > 0 && other <= turn) touching++;
        }
    }
    if (touching != 1) return vec4(0.0);

    vec3 color = 0.55 + 0.45 * cos(6.283 * (float(turn) / float(GROWN) * 0.8 + vec3(0.0, 0.2, 0.45)));
    return vec4(color, float(turn + 1));
}
`
};

/** Goes through a volume from voxel to voxel. */
const CUBES: Sources = {
    wgsl: `struct Hit {
    distance : f32, // -1 when there is nothing
    voxel : vec3i,
    normal : vec3f,
}

// iChannel0 is the volume. The w of its voxels is 0 in the empty ones
fn full(voxel : vec3i) -> f32 {
    let size = vec3i(textureDimensions(iChannel0));
    if (any(voxel < vec3i(0)) || any(voxel >= size)) { return 0.0; }
    return step(0.5, textureLoad(iChannel0, voxel, 0).w);
}

// Follows a ray from voxel to voxel, until it finds a full one
fn walk(start : vec3f, ray : vec3f) -> Hit {
    let size = vec3f(textureDimensions(iChannel0));

    // Where it enters the volume, and where it leaves
    let a     = -start / ray;
    let b     = (size - start) / ray;
    let near  = min(a, b);
    let far   = max(a, b);
    let enter = max(max(near.x, max(near.y, near.z)), 0.0);
    let leave = min(far.x, min(far.y, far.z));

    var hit  = Hit(enter, vec3i(floor(start + ray * (enter + 0.001))), -sign(ray) * step(vec3f(enter), near));
    var next = (vec3f(hit.voxel) + step(vec3f(0.0), ray) - start) / ray;
    for (var i = 0; i < 400 && hit.distance < leave; i++) {
        if (full(hit.voxel) > 0.0) { return hit; }
        // The closest side of this voxel
        hit.distance = min(next.x, min(next.y, next.z));
        let side = step(next, vec3f(hit.distance));
        hit.normal = -side * sign(ray);
        hit.voxel -= vec3i(hit.normal);
        next += side / abs(ray);
    }
    hit.distance = -1.0;
    return hit;
}

fn mainImage(fragUV : vec2f, fragCoord : vec2f) -> vec4f {
    // Where the camera looks through this pixel. Drag to turn it
    let place = (fragUV * 2.0 - 1.0) / vec2f(iScene.projection[0][0], iScene.projection[1][1]);
    let ray   = normalize((transpose(iScene.view) * vec4f(place, -1.0, 0.0)).xyz);

    // Counting in voxels, with the volume in the middle of the scene
    let size = f32(textureDimensions(iChannel0).x);
    let start = (iScene.cameraPos / 3.0 + 0.5) * size;
    let sky  = mix(vec3f(0.1, 0.1, 0.17), vec3f(0.2, 0.23, 0.36), fragUV.y);
    let hit  = walk(start, ray);
    if (hit.distance < 0.0) { return vec4f(sky, 1.0); }

    let at     = start + ray * hit.distance;
    let sun    = normalize(vec3f(0.5, 0.9, 0.35));
    let direct = max(dot(hit.normal, sun), 0.0) * step(walk(at + hit.normal * 0.01, sun).distance, 0.0);

    // Corners get less light: the voxels around the face cover them
    let front  = hit.voxel + vec3i(hit.normal);
    let u      = abs(hit.normal.yzx);
    let v      = abs(hit.normal.zxy);
    let inside = at - vec3f(hit.voxel);
    let x      = dot(inside, u);
    let y      = dot(inside, v);
    let covered = max(
        max(full(front + vec3i(u)) * x * x, full(front - vec3i(u)) * (1.0 - x) * (1.0 - x)),
        max(full(front + vec3i(v)) * y * y, full(front - vec3i(v)) * (1.0 - y) * (1.0 - y))
    );
    let around = (0.45 + 0.25 * hit.normal.y) * (1.0 - 0.7 * covered);

    let color = textureLoad(iChannel0, hit.voxel, 0).rgb;
    return vec4f(sqrt(color * color * (direct * vec3f(1.3, 1.2, 1.0) + around * vec3f(0.5, 0.6, 0.9))), 1.0);
}
`,
    glsl: `struct Hit {
    float distance; // -1 when there is nothing
    ivec3 voxel;
    vec3 normal;
};

// iChannel0 is the volume. The w of its voxels is 0 in the empty ones
float full(ivec3 voxel) {
    ivec3 size = textureSize(iChannel0, 0);
    if (any(lessThan(voxel, ivec3(0))) || any(greaterThanEqual(voxel, size))) return 0.0;
    return step(0.5, texelFetch(iChannel0, voxel, 0).w);
}

// Follows a ray from voxel to voxel, until it finds a full one
Hit walk(vec3 start, vec3 ray) {
    vec3 size = vec3(textureSize(iChannel0, 0));

    // Where it enters the volume, and where it leaves
    vec3  a     = -start / ray;
    vec3  b     = (size - start) / ray;
    vec3  near  = min(a, b);
    vec3  far   = max(a, b);
    float enter = max(max(near.x, max(near.y, near.z)), 0.0);
    float leave = min(far.x, min(far.y, far.z));

    Hit  hit  = Hit(enter, ivec3(floor(start + ray * (enter + 0.001))), -sign(ray) * step(vec3(enter), near));
    vec3 next = (vec3(hit.voxel) + step(vec3(0.0), ray) - start) / ray;
    for (int i = 0; i < 400 && hit.distance < leave; i++) {
        if (full(hit.voxel) > 0.0) return hit;
        // The closest side of this voxel
        hit.distance = min(next.x, min(next.y, next.z));
        vec3 side = step(next, vec3(hit.distance));
        hit.normal = -side * sign(ray);
        hit.voxel -= ivec3(hit.normal);
        next += side / abs(ray);
    }
    hit.distance = -1.0;
    return hit;
}

vec4 mainImage(vec2 fragUV, vec2 fragCoord) {
    // Where the camera looks through this pixel. Drag to turn it
    vec2 place = (fragUV * 2.0 - 1.0) / vec2(iScene.projection[0][0], iScene.projection[1][1]);
    vec3 ray   = normalize((transpose(iScene.view) * vec4(place, -1.0, 0.0)).xyz);

    // Counting in voxels, with the volume in the middle of the scene
    float size = float(textureSize(iChannel0, 0).x);
    vec3  start = (iScene.cameraPos / 3.0 + 0.5) * size;
    vec3  sky  = mix(vec3(0.1, 0.1, 0.17), vec3(0.2, 0.23, 0.36), fragUV.y);
    Hit   hit  = walk(start, ray);
    if (hit.distance < 0.0) return vec4(sky, 1.0);

    vec3  at     = start + ray * hit.distance;
    vec3  sun    = normalize(vec3(0.5, 0.9, 0.35));
    float direct = max(dot(hit.normal, sun), 0.0) * step(walk(at + hit.normal * 0.01, sun).distance, 0.0);

    // Corners get less light: the voxels around the face cover them
    ivec3 front  = hit.voxel + ivec3(hit.normal);
    vec3  u      = abs(hit.normal.yzx);
    vec3  v      = abs(hit.normal.zxy);
    vec3  inside = at - vec3(hit.voxel);
    float x      = dot(inside, u);
    float y      = dot(inside, v);
    float covered = max(
        max(full(front + ivec3(u)) * x * x, full(front - ivec3(u)) * (1.0 - x) * (1.0 - x)),
        max(full(front + ivec3(v)) * y * y, full(front - ivec3(v)) * (1.0 - y) * (1.0 - y))
    );
    float around = (0.45 + 0.25 * hit.normal.y) * (1.0 - 0.7 * covered);

    vec3 color = texelFetch(iChannel0, hit.voxel, 0).rgb;
    return vec4(sqrt(color * color * (direct * vec3(1.3, 1.2, 1.0) + around * vec3(0.5, 0.6, 0.9))), 1.0);
}
`
};

/** Noise for clouds, that repeats without edges. */
const PUFFS: Sources = {
    wgsl: `// Nothing here changes with time, so the volume is only filled once

// Three random numbers for each cell. They repeat, so one side of the volume continues in the other
fn random(cell : vec3i, count : i32) -> vec3f {
    var n = vec3u((cell + count) % count) * 1664525u + 1013904223u;
    n.x += n.y * n.z; n.y += n.z * n.x; n.z += n.x * n.y;
    n ^= n >> vec3u(16u);
    n.x += n.y * n.z; n.y += n.z * n.x; n.z += n.x * n.y;
    return vec3f(n >> vec3u(8u)) / 16777216.0;
}

// Round shapes: 1 in a point of each cell, and less as it gets far from all of them
fn puffs(uvw : vec3f, count : i32) -> f32 {
    let p    = uvw * f32(count);
    let cell = vec3i(floor(p));
    var closest = 1.0;
    for (var i = 0; i < 27; i++) {
        let next   = vec3i(i % 3, i / 3 % 3, i / 9) - 1;
        let toward = vec3f(cell + next) + random(cell + next, count) - p;
        closest = min(closest, dot(toward, toward));
    }
    return 1.0 - sqrt(closest);
}

fn mainVolume(uvw : vec3f, voxel : vec3i) -> vec4f {
    let noise = puffs(uvw, 4) * 0.55 + puffs(uvw, 8) * 0.3 + puffs(uvw, 16) * 0.15;
    return vec4f(vec3f(noise), 1.0);
}
`,
    glsl: `// Nothing here changes with time, so the volume is only filled once

// Three random numbers for each cell. They repeat, so one side of the volume continues in the other
vec3 random(ivec3 cell, int count) {
    uvec3 n = uvec3((cell + count) % count) * 1664525u + 1013904223u;
    n.x += n.y * n.z; n.y += n.z * n.x; n.z += n.x * n.y;
    n ^= n >> 16u;
    n.x += n.y * n.z; n.y += n.z * n.x; n.z += n.x * n.y;
    return vec3(n >> 8u) / 16777216.0;
}

// Round shapes: 1 in a point of each cell, and less as it gets far from all of them
float puffs(vec3 uvw, int count) {
    vec3  p    = uvw * float(count);
    ivec3 cell = ivec3(floor(p));
    float closest = 1.0;
    for (int i = 0; i < 27; i++) {
        ivec3 next   = ivec3(i % 3, i / 3 % 3, i / 9) - 1;
        vec3  toward = vec3(cell + next) + random(cell + next, count) - p;
        closest = min(closest, dot(toward, toward));
    }
    return 1.0 - sqrt(closest);
}

vec4 mainVolume(vec3 uvw, ivec3 voxel) {
    float noise = puffs(uvw, 4) * 0.55 + puffs(uvw, 8) * 0.3 + puffs(uvw, 16) * 0.15;
    return vec4(vec3(noise), 1.0);
}
`
};

const CLOUD: Sources = {
    wgsl: `var<uniform> size : f32;  // 0.6, [0.0, 1.0]
var<uniform> wind : f32;  // 0.04, [0.0, 0.2]

// iChannel0 is the noise. How much cloud there is in a place of the scene
fn density(p : vec3f) -> f32 {
    let shape = 1.0 - length(p * vec3f(0.62, select(0.95, 2.4, p.y < 0.0), 0.8));
    if (shape + size < 0.35) { return 0.0; }
    let drift = vec3f(iTime * wind, 0.0, 0.0);
    let big   = textureSampleLevel(iChannel0, bilinearRepeatSampler, p * 0.3 + drift, 0.0).x;
    let small = textureSampleLevel(iChannel0, bilinearRepeatSampler, p * 1.1 + drift * 2.0, 0.0).x;
    return clamp((shape + size + big * 1.6 + small * 0.4 - 2.0) * 4.0, 0.0, 1.0);
}

fn mainImage(fragUV : vec2f, fragCoord : vec2f) -> vec4f {
    // Where the camera looks through this pixel. Drag to turn it, and scroll to go in
    let place = (fragUV * 2.0 - 1.0) / vec2f(iScene.projection[0][0], iScene.projection[1][1]);
    let ray   = normalize((transpose(iScene.view) * vec4f(place, -1.0, 0.0)).xyz);

    let sun  = normalize(vec3f(0.6, 0.5, 0.4));
    let glow = max(dot(ray, sun), 0.0);
    let sky  = mix(vec3f(0.94, 0.62, 0.5), vec3f(0.22, 0.36, 0.64), smoothstep(-0.95, 0.15, ray.y)) + vec3f(1.0, 0.7, 0.4) * pow(glow, 60.0) * 0.6;

    // Each pixel starts in a different place, which hides the steps
    const STEP = 0.07;
    let start = length(iScene.cameraPos) - 2.4;
    var along = max(start, 0.0) + STEP * fract(52.98 * fract(dot(fragCoord, vec2f(0.0671, 0.00584))));
    var light = vec3f(0.0);
    var clear = 1.0; // How much of what is behind can be seen
    for (var i = 0; i < 70 && clear > 0.02; i++) {
        let p     = iScene.cameraPos + ray * along;
        let cloud = density(p);
        if (cloud > 0.0) {
            // How much cloud there is from here to the sun
            var shade = 0.0;
            for (var j = 1; j <= 5; j++) { shade += density(p + sun * 0.12 * f32(j)) * 0.12; }
            let lit  = vec3f(0.78, 0.6, 0.44) * exp(-shade * 7.0) + vec3f(0.38, 0.37, 0.5) * (0.8 + 0.4 * p.y);
            let kept = exp(-cloud * STEP * 9.0);
            light += lit * clear * (1.0 - kept);
            clear *= kept;
        }
        along += STEP;
    }
    return vec4f(light + sky * clear, 1.0);
}
`,
    glsl: `uniform float size;  // 0.6, [0.0, 1.0]
uniform float wind;  // 0.04, [0.0, 0.2]

// iChannel0 is the noise. How much cloud there is in a place of the scene
float density(vec3 p) {
    float shape = 1.0 - length(p * vec3(0.62, p.y < 0.0 ? 2.4 : 0.95, 0.8));
    if (shape + size < 0.35) return 0.0;
    vec3  drift = vec3(iTime * wind, 0.0, 0.0);
    float big   = textureLod(iChannel0, p * 0.3 + drift, 0.0).x;
    float small = textureLod(iChannel0, p * 1.1 + drift * 2.0, 0.0).x;
    return clamp((shape + size + big * 1.6 + small * 0.4 - 2.0) * 4.0, 0.0, 1.0);
}

vec4 mainImage(vec2 fragUV, vec2 fragCoord) {
    // Where the camera looks through this pixel. Drag to turn it, and scroll to go in
    vec2 place = (fragUV * 2.0 - 1.0) / vec2(iScene.projection[0][0], iScene.projection[1][1]);
    vec3 ray   = normalize((transpose(iScene.view) * vec4(place, -1.0, 0.0)).xyz);

    vec3  sun  = normalize(vec3(0.6, 0.5, 0.4));
    float glow = max(dot(ray, sun), 0.0);
    vec3  sky  = mix(vec3(0.94, 0.62, 0.5), vec3(0.22, 0.36, 0.64), smoothstep(-0.95, 0.15, ray.y)) + vec3(1.0, 0.7, 0.4) * pow(glow, 60.0) * 0.6;

    // Each pixel starts in a different place, which hides the steps
    const float STEP = 0.07;
    float start = length(iScene.cameraPos) - 2.4;
    float along = max(start, 0.0) + STEP * fract(52.98 * fract(dot(fragCoord, vec2(0.0671, 0.00584))));
    vec3  light = vec3(0.0);
    float clear = 1.0; // How much of what is behind can be seen
    for (int i = 0; i < 70 && clear > 0.02; i++) {
        vec3  p     = iScene.cameraPos + ray * along;
        float cloud = density(p);
        if (cloud > 0.0) {
            // How much cloud there is from here to the sun
            float shade = 0.0;
            for (int j = 1; j <= 5; j++) shade += density(p + sun * 0.12 * float(j)) * 0.12;
            vec3  lit  = vec3(0.78, 0.6, 0.44) * exp(-shade * 7.0) + vec3(0.38, 0.37, 0.5) * (0.8 + 0.4 * p.y);
            float kept = exp(-cloud * STEP * 9.0);
            light += lit * clear * (1.0 - kept);
            clear *= kept;
        }
        along += STEP;
    }
    return vec4(light + sky * clear, 1.0);
}
`
};

const NEON: Sources = {
    wgsl: `var cam : texture_2d<f32>;    // webcam
var<uniform> strength : f32;  // 1.5, [0.0, 4.0]

// The camera as a mirror, without stretching it
fn look(uv : vec2f) -> vec3f {
    let size   = vec2f(textureDimensions(cam));
    let screen = iResolution.x / iResolution.y;
    let camera = size.x / size.y;
    let p      = (uv - 0.5) * min(vec2f(screen / camera, camera / screen), vec2f(1.0)) + 0.5;
    return textureSample(cam, bilinearSampler, vec2f(1.0 - p.x, p.y)).rgb;
}

fn light(uv : vec2f) -> f32 { return dot(look(uv), vec3f(0.3, 0.59, 0.11)); }

fn mainImage(fragUV : vec2f, fragCoord : vec2f) -> vec4f {
    // An edge is where the light changes from one side to the other
    let d    = 2.0 / iResolution;
    let x    = light(fragUV + vec2f(d.x, 0.0)) - light(fragUV - vec2f(d.x, 0.0));
    let y    = light(fragUV + vec2f(0.0, d.y)) - light(fragUV - vec2f(0.0, d.y));
    let glow = smoothstep(0.02, 0.25, length(vec2f(x, y)) * strength);

    let hue   = fragUV.x + fragUV.y * 0.5 - iTime * 0.2;
    let color = 0.5 + 0.5 * cos(6.283 * (hue + vec3f(0.0, 0.33, 0.67)));
    return vec4f(look(fragUV) * 0.15 + color * glow * 1.6, 1.0);
}
`,
    glsl: `uniform sampler2D cam;   // webcam
uniform float strength;  // 1.5, [0.0, 4.0]

// The camera as a mirror, without stretching it
vec3 look(vec2 uv) {
    vec2  size   = vec2(textureSize(cam, 0));
    float screen = iResolution.x / iResolution.y;
    float camera = size.x / size.y;
    vec2  p      = (uv - 0.5) * min(vec2(screen / camera, camera / screen), vec2(1.0)) + 0.5;
    return texture(cam, vec2(1.0 - p.x, p.y)).rgb;
}

float light(vec2 uv) { return dot(look(uv), vec3(0.3, 0.59, 0.11)); }

vec4 mainImage(vec2 fragUV, vec2 fragCoord) {
    // An edge is where the light changes from one side to the other
    vec2  d    = 2.0 / iResolution;
    float x    = light(fragUV + vec2(d.x, 0.0)) - light(fragUV - vec2(d.x, 0.0));
    float y    = light(fragUV + vec2(0.0, d.y)) - light(fragUV - vec2(0.0, d.y));
    float glow = smoothstep(0.02, 0.25, length(vec2(x, y)) * strength);

    float hue   = fragUV.x + fragUV.y * 0.5 - iTime * 0.2;
    vec3  color = 0.5 + 0.5 * cos(6.283 * (hue + vec3(0.0, 0.33, 0.67)));
    return vec4(look(fragUV) * 0.15 + color * glow * 1.6, 1.0);
}
`
};

const GLASS: Sources = {
    wgsl: `var<uniform> ribs : f32;  // 24, [4.0, 80.0]
var<uniform> bend : f32;  // 4, [0.0, 10.0]

fn mainImage(fragUV : vec2f, fragCoord : vec2f) -> vec4f {
    // iChannel0 is the picture. It covers the canvas without stretching
    let size  = vec2f(textureDimensions(iChannel0));
    let ratio = (iResolution.x / iResolution.y) / (size.x / size.y);
    var uv    = (fragUV - 0.5) * min(vec2f(ratio, 1.0 / ratio), vec2f(1.0)) * 0.86 + 0.5;

    // Every rib is a lens: from -0.5 to 0.5 across it, it looks further to each side
    let across = fract(fragUV.x * ribs) - 0.5;
    let glass  = smoothstep(-0.002, 0.002, sin(iTime * 0.5) * 0.35 + 0.5 - fragUV.x);
    uv.x += across / ribs * bend * glass;

    let color = textureSampleLevel(iChannel0, bilinearSampler, uv, 0.0).rgb;
    let shine = pow(abs(across) * 2.0, 6.0) * 0.18 - across * 0.12;
    return vec4f(color + shine * glass, 1.0);
}
`,
    glsl: `uniform float ribs;  // 24, [4.0, 80.0]
uniform float bend;  // 4, [0.0, 10.0]

vec4 mainImage(vec2 fragUV, vec2 fragCoord) {
    // iChannel0 is the picture. It covers the canvas without stretching
    vec2  size  = vec2(textureSize(iChannel0, 0));
    float ratio = (iResolution.x / iResolution.y) / (size.x / size.y);
    vec2  uv    = (fragUV - 0.5) * min(vec2(ratio, 1.0 / ratio), vec2(1.0)) * 0.86 + 0.5;

    // Every rib is a lens: from -0.5 to 0.5 across it, it looks further to each side
    float across = fract(fragUV.x * ribs) - 0.5;
    float glass  = smoothstep(-0.002, 0.002, sin(iTime * 0.5) * 0.35 + 0.5 - fragUV.x);
    uv.x += across / ribs * bend * glass;

    vec3  color = textureLod(iChannel0, uv, 0.0).rgb;
    float shine = pow(abs(across) * 2.0, 6.0) * 0.18 - across * 0.12;
    return vec4(color + shine * glass, 1.0);
}
`
};

const LETTERS: Sources = {
    wgsl: `// iChannel0 is a font, in the order of ASCII: A is 65, a is 97, 0 is 48, and a space is 32

// The distance to the edge of a letter, negative inside. It is drawn in a square from 0 to 1
fn letter(p : vec2f, code : i32) -> f32 {
    let inside = clamp(p, vec2f(0.01), vec2f(0.99));
    let cell   = vec2f(f32(code % 16), f32(15 - code / 16));
    return textureSampleLevel(iChannel0, bilinearSampler, (cell + inside) / 16.0, 0.0).a - 0.5 + distance(p, inside);
}

fn mainImage(fragUV : vec2f, fragCoord : vec2f) -> vec4f {
    const COUNT = 6;
    var text = array<i32, COUNT>(72, 101, 108, 108, 111, 33); // Hello!

    // Every letter takes half a square, and all of them fit in the canvas
    let size = min(iResolution.x * 1.7 / f32(COUNT), iResolution.y * 0.7);
    let p    = (fragCoord - 0.5 * iResolution) / size + vec2f(f32(COUNT) * 0.25, 0.5);

    var d = 10.0;
    for (var i = 0; i < COUNT; i++) {
        let jump = 0.06 * sin(iTime * 3.0 - f32(i) * 0.7);
        d = min(d, letter(p - vec2f(f32(i) * 0.5 - 0.25, jump), text[i]));
    }

    // Waves of color that leave the letters
    let hue   = 0.5 + 0.5 * cos(d * 14.0 - iTime * 2.0 + vec3f(0.0, 2.0, 4.0));
    let waves = smoothstep(0.3, 0.7, 0.5 + 0.5 * sin(d * 60.0 - iTime * 4.0));
    let color = hue * waves * exp(-4.0 * max(d, 0.0));

    let fill = smoothstep(1.0, -1.0, d * size);
    return vec4f(mix(color, vec3f(1.0, 0.97, 0.9), fill), 1.0);
}
`,
    glsl: `// iChannel0 is a font, in the order of ASCII: A is 65, a is 97, 0 is 48, and a space is 32

// The distance to the edge of a letter, negative inside. It is drawn in a square from 0 to 1
float letter(vec2 p, int code) {
    vec2 inside = clamp(p, vec2(0.01), vec2(0.99));
    vec2 cell   = vec2(float(code % 16), float(15 - code / 16));
    return textureLod(iChannel0, (cell + inside) / 16.0, 0.0).a - 0.5 + distance(p, inside);
}

vec4 mainImage(vec2 fragUV, vec2 fragCoord) {
    const int COUNT = 6;
    int text[COUNT] = int[](72, 101, 108, 108, 111, 33); // Hello!

    // Every letter takes half a square, and all of them fit in the canvas
    float size = min(iResolution.x * 1.7 / float(COUNT), iResolution.y * 0.7);
    vec2  p    = (fragCoord - 0.5 * iResolution) / size + vec2(float(COUNT) * 0.25, 0.5);

    float d = 10.0;
    for (int i = 0; i < COUNT; i++) {
        float jump = 0.06 * sin(iTime * 3.0 - float(i) * 0.7);
        d = min(d, letter(p - vec2(float(i) * 0.5 - 0.25, jump), text[i]));
    }

    // Waves of color that leave the letters
    vec3  hue   = 0.5 + 0.5 * cos(d * 14.0 - iTime * 2.0 + vec3(0.0, 2.0, 4.0));
    float waves = smoothstep(0.3, 0.7, 0.5 + 0.5 * sin(d * 60.0 - iTime * 4.0));
    vec3  color = hue * waves * exp(-4.0 * max(d, 0.0));

    float fill = smoothstep(1.0, -1.0, d * size);
    return vec4(mix(color, vec3(1.0, 0.97, 0.9), fill), 1.0);
}
`
};

const EYES: Sources = {
    wgsl: `fn random(p : vec2f) -> f32 { return fract(sin(dot(p, vec2f(12.99, 78.23))) * 437.58); }

fn mainImage(fragUV : vec2f, fragCoord : vec2f) -> vec4f {
    // A grid of eyes, with more or fewer of them when you scroll
    let rows  = clamp(4.0 - iMouse.scroll * 2.0, 1.0, 20.0);
    let scale = rows / iResolution.y;
    let p     = (fragCoord - 0.5 * iResolution) * scale;
    let id    = floor(p) + 0.5;
    let eye   = p - id;

    // iMouse.pos is in pixels, like fragCoord, and stays where you left it
    let toMouse = (iMouse.pos - 0.5 * iResolution) * scale - id;
    let look    = toMouse * 0.2 / (0.35 + length(toMouse));

    // iMouse.press is -1 when no button is down
    let pupil = select(0.1, 0.15, iMouse.press >= 0.0);

    // Every eye blinks in its own moment
    let blink = smoothstep(0.03, 0.0, abs(fract(iTime * 0.2 + random(id)) - 0.5));
    let lid   = 0.4 * (1.0 - blink) * sqrt(max(1.0 - eye.x * eye.x / 0.16, 0.0));

    let skin = 0.5 + 0.5 * cos(6.283 * random(id + 7.0) * 0.26 + vec3f(0.2, 1.6, 3.4));
    let iris = 0.5 + 0.5 * cos(6.283 * random(id + 3.0) + vec3f(0.0, 2.0, 4.0));

    var ball = mix(vec3f(0.96), iris * 0.8, smoothstep(scale, -scale, length(eye - look) - 0.2));
    ball = mix(ball, vec3f(0.03), smoothstep(scale, -scale, length(eye - look) - pupil));
    ball = mix(ball, vec3f(1.0), smoothstep(scale, -scale, length(eye - look - vec2f(0.06, 0.07)) - 0.035));
    return vec4f(mix(skin, ball, smoothstep(0.0, 2.0 * scale, lid - abs(eye.y))), 1.0);
}
`,
    glsl: `float random(vec2 p) { return fract(sin(dot(p, vec2(12.99, 78.23))) * 437.58); }

vec4 mainImage(vec2 fragUV, vec2 fragCoord) {
    // A grid of eyes, with more or fewer of them when you scroll
    float rows  = clamp(4.0 - iMouse.scroll * 2.0, 1.0, 20.0);
    float scale = rows / iResolution.y;
    vec2  p     = (fragCoord - 0.5 * iResolution) * scale;
    vec2  id    = floor(p) + 0.5;
    vec2  eye   = p - id;

    // iMouse.pos is in pixels, like fragCoord, and stays where you left it
    vec2 toMouse = (iMouse.pos - 0.5 * iResolution) * scale - id;
    vec2 look    = toMouse * 0.2 / (0.35 + length(toMouse));

    // iMouse.press is -1 when no button is down
    float pupil = iMouse.press >= 0.0 ? 0.15 : 0.1;

    // Every eye blinks in its own moment
    float blink = smoothstep(0.03, 0.0, abs(fract(iTime * 0.2 + random(id)) - 0.5));
    float lid   = 0.4 * (1.0 - blink) * sqrt(max(1.0 - eye.x * eye.x / 0.16, 0.0));

    vec3 skin = 0.5 + 0.5 * cos(6.283 * random(id + 7.0) * 0.26 + vec3(0.2, 1.6, 3.4));
    vec3 iris = 0.5 + 0.5 * cos(6.283 * random(id + 3.0) + vec3(0.0, 2.0, 4.0));

    vec3 ball = mix(vec3(0.96), iris * 0.8, smoothstep(scale, -scale, length(eye - look) - 0.2));
    ball = mix(ball, vec3(0.03), smoothstep(scale, -scale, length(eye - look) - pupil));
    ball = mix(ball, vec3(1.0), smoothstep(scale, -scale, length(eye - look - vec2(0.06, 0.07)) - 0.035));
    return vec4(mix(skin, ball, smoothstep(0.0, 2.0 * scale, lid - abs(eye.y))), 1.0);
}
`
};

const STARTERS: Record<PassType, Sources> = { common: COMMON, buffer: BUFFER, volume: VOLUME, compute: COMPUTE, mesh: MESH, image: IMAGE };

export function createPass(type: PassType, name: string, language: Language, options: { code?: Sources; channels?: Channel[]; model?: ModelName; size?: VolumeSize } = {}): Pass {
    const channels = emptyChannels();
    options.channels?.forEach((channel, i) => (channels[i] = channel));
    const pass: Pass = { id: createId(), type, name, code: (options.code ?? STARTERS[type])[language], channels };
    if (type === 'mesh') pass.model = options.model ?? 'torus';
    if (type === 'volume') pass.size = options.size ?? DEFAULT_VOLUME_SIZE;
    return pass;
}

const from = (pass: Pass): Channel => ({ kind: 'pass', passId: pass.id });

/** From the library: Abstract, a font, Electronebulae, and St. Peter's Basilica. */
const PICTURE: Channel = { kind: 'texture', asset: '68c54339000528758a6a', filter: 'linear', wrap: 'clamp' };
const FONT: Channel = { kind: 'texture', asset: '69a016f70033957390db', filter: 'linear', wrap: 'clamp' };
const SONG: Channel = { kind: 'sound', asset: '6967e88c0004dddbf7f1' };
const PLACE: Channel = { kind: 'cubemap', asset: '68e1169e00182203c9b3' };

export interface Template {
    title: string;
    description: string;
    /** The only language that can run it. */
    only?: Language;
    build: (language: Language) => Pass[];
}

export type TemplateId = 'fullscreen' | 'mesh' | 'post' | 'feedback' | 'texture' | 'text' | 'mouse' | 'keyboard' | 'sound' | 'webcam' | 'cubemap' | 'voxels' | 'clouds' | 'compute';

export const TEMPLATES: Record<TemplateId, Template> = {
    fullscreen: {
        title: 'Fullscreen',
        description: 'One Image pass over the whole canvas',
        build: (language) => [createPass('image', 'Image', language)]
    },
    mesh: {
        title: 'Mesh',
        description: 'A model with its own vertex and fragment code',
        build: (language) => [createPass('mesh', 'Mesh', language)]
    },
    post: {
        title: 'Mesh + post-process',
        description: 'A model, then an Image pass on top',
        build: (language) => {
            const mesh = createPass('mesh', 'Mesh', language);
            return [createPass('common', 'Common', language), mesh, createPass('image', 'Image', language, { code: POST, channels: [from(mesh)] })];
        }
    },
    feedback: {
        title: 'Feedback',
        description: 'A Buffer that reads its previous frame',
        build: (language) => {
            const buffer = createPass('buffer', 'Buffer', language, { code: TRAILS });
            buffer.channels[0] = from(buffer);
            return [buffer, createPass('image', 'Image', language, { code: SHOW_BUFFER, channels: [from(buffer)] })];
        }
    },
    texture: {
        title: 'Texture',
        description: 'A picture behind ribbed glass',
        build: (language) => [createPass('image', 'Image', language, { code: GLASS, channels: [PICTURE] })]
    },
    text: {
        title: 'Text',
        description: 'Letters with waves of color around them',
        build: (language) => [createPass('image', 'Image', language, { code: LETTERS, channels: [FONT] })]
    },
    mouse: {
        title: 'Mouse',
        description: 'Eyes that look where you press',
        build: (language) => [createPass('image', 'Image', language, { code: EYES })]
    },
    keyboard: {
        title: 'Keyboard',
        description: 'A ball to move with the arrows',
        build: (language) => {
            const state = createPass('buffer', 'State', language, { code: MOVE });
            state.channels = [from(state), { kind: 'keyboard' }, null, null];
            return [state, createPass('image', 'Image', language, { code: BALL, channels: [from(state), { kind: 'keyboard' }] })];
        }
    },
    sound: {
        title: 'Sound',
        description: 'A picture that moves with a song',
        build: (language) => [createPass('image', 'Image', language, { code: SPECTRUM, channels: [SONG] })]
    },
    webcam: {
        title: 'Webcam',
        description: 'You, drawn with neon lights',
        build: (language) => [createPass('image', 'Image', language, { code: NEON })]
    },
    cubemap: {
        title: 'Cubemap',
        description: 'A place all around, and a model that reflects it',
        build: (language) => {
            const mesh = createPass('mesh', 'Mesh', language, { code: MIRROR, channels: [PLACE] });
            return [mesh, createPass('image', 'Image', language, { code: SKY, channels: [from(mesh), PLACE] })];
        }
    },
    voxels: {
        title: 'Voxels',
        description: 'A crystal of little cubes that grows',
        build: (language) => {
            const crystal = createPass('volume', 'Crystal', language, { code: CRYSTAL });
            crystal.channels[0] = from(crystal);
            return [crystal, createPass('image', 'Image', language, { code: CUBES, channels: [from(crystal)] })];
        }
    },
    clouds: {
        title: 'Clouds',
        description: 'Soft shapes made of noise in 3D',
        build: (language) => {
            const noise = createPass('volume', 'Noise', language, { code: PUFFS });
            return [noise, createPass('image', 'Image', language, { code: CLOUD, channels: [{ kind: 'pass', passId: noise.id, wrap: 'repeat' }] })];
        }
    },
    compute: {
        title: 'Compute',
        description: 'Thousands of particles, with memory of their own',
        only: 'wgsl',
        build: (language) => {
            const particles = createPass('compute', 'Particles', language, { code: PARTICLES });
            const image = createPass('image', 'Image', language, { code: GLOW, channels: [from(particles)] });
            image.channels[1] = from(image);
            return [particles, image];
        }
    }
};

export function createProject(template: TemplateId, language: Language, name = 'Untitled shader'): Project {
    return { version: 2, id: createId(), name, language, passes: TEMPLATES[template].build(language), updatedAt: Date.now() };
}
