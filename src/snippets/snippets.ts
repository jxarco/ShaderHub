/** The cards of the library: what goes together, and a picture of what it does. */

export const CATEGORIES = ['Noise', 'Color', 'Coordinates', 'Math', '2D shapes', '3D shapes', '3D scenes'] as const;
export type Category = (typeof CATEGORIES)[number];

/**
 * How a demo draws its last line. The lines before it can declare values.
 * It is GLSL that also makes sense in WGSL: nothing changes twice, and both sides of max or step have the same size.
 *
 * - value: a number from 0 to 1. It can use p, centered, and fragUV.
 * - color: a vec3.
 * - shape: a distance in 2D from p.
 * - solid: a distance in 3D from p, which turns.
 * - curve: a number for each x from 0 to 1.
 */
export interface Demo {
    show: 'value' | 'color' | 'shape' | 'solid' | 'curve';
    code: string;
}

export interface Snippet {
    id: string;
    name: string;
    category: Category;
    description: string;
    /** The names in code/, in both languages. What they need comes along. */
    functions: string[];
    demo: Demo;
    credit?: { name: string; url: string };
    /** Other words that people look for. */
    keywords?: string;
}

const QUILEZ_2D = { name: 'Inigo Quilez', url: 'https://iquilezles.org/articles/distfunctions2d/' };
const QUILEZ_3D = { name: 'Inigo Quilez', url: 'https://iquilezles.org/articles/distfunctions/' };

export const SNIPPETS: Snippet[] = [
    {
        id: 'random',
        name: 'Random',
        category: 'Noise',
        description: 'A random number, always the same for the same point.',
        functions: ['random2', 'random1', 'random3', 'randomVec2', 'randomVec3'],
        demo: { show: 'value', code: 'random2(floor(p * 24.0) + floor(iTime * 4.0))' },
        keywords: 'hash white noise rand'
    },
    {
        id: 'value-noise',
        name: 'Value noise',
        category: 'Noise',
        description: 'Random values on a grid, with smooth steps between them.',
        functions: ['valueNoise2', 'valueNoise3'],
        demo: { show: 'value', code: 'valueNoise3(vec3(p * 9.0, iTime * 0.6))' }
    },
    {
        id: 'gradient-noise',
        name: 'Gradient noise',
        category: 'Noise',
        description: 'Rounder than value noise. The one that everybody calls Perlin noise.',
        functions: ['gradientNoise2', 'gradientNoise3'],
        demo: { show: 'value', code: '0.5 + 0.7 * gradientNoise3(vec3(p * 8.0, iTime * 0.4))' },
        keywords: 'perlin'
    },
    {
        id: 'simplex-noise',
        name: 'Simplex noise',
        category: 'Noise',
        description: 'Like gradient noise, on triangles instead of a grid.',
        functions: ['simplexNoise2', 'simplexNoise3'],
        demo: { show: 'value', code: '0.5 + 0.5 * simplexNoise3(vec3(p * 4.0, iTime * 0.3))' },
        credit: { name: 'Ashima Arts and Stefan Gustavson', url: 'https://github.com/stegu/webgl-noise' }
    },
    {
        id: 'fbm',
        name: 'Fractal noise',
        category: 'Noise',
        description: 'Layers of noise, each one smaller: clouds, mountains, dirt.',
        functions: ['fbm2', 'fbm3'],
        demo: { show: 'value', code: 'smoothstep(0.25, 0.75, fbm3(vec3(p * 5.0 + iTime * 0.2, iTime * 0.1), 6))' },
        keywords: 'fbm fractal brownian motion clouds octaves'
    },
    {
        id: 'warped-noise',
        name: 'Warped noise',
        category: 'Noise',
        description: 'Noise bent by more noise, like marble or smoke.',
        functions: ['warpedNoise2'],
        demo: { show: 'value', code: 'smoothstep(0.25, 0.75, warpedNoise2(p * 5.0, 5.0 + sin(iTime * 0.5)))' },
        credit: { name: 'Inigo Quilez, for the idea', url: 'https://iquilezles.org/articles/warp/' },
        keywords: 'domain warping marble smoke'
    },
    {
        id: 'voronoi',
        name: 'Voronoi cells',
        category: 'Noise',
        description: 'The distance to the closest random point, the second one, and the cell.',
        functions: ['voronoi2', 'voronoi3', 'voronoiBorder2'],
        demo: { show: 'color', code: 'vec3 cell = voronoi2(p * 6.0 + iTime * 0.3);\nfloat line = smoothstep(0.03, 0.07, voronoiBorder2(p * 6.0 + iTime * 0.3));\nline * (0.55 + 0.45 * cos(cell.z * 4.0 + vec3(3.6, 4.4, 5.2))) * (1.1 - 0.6 * cell.x)' },
        credit: { name: 'Inigo Quilez, for the borders', url: 'https://iquilezles.org/articles/voronoilines/' },
        keywords: 'worley cellular cells stones'
    },
    {
        id: 'turbulence',
        name: 'Turbulence',
        category: 'Noise',
        description: 'Moves the points as a fluid would, with nothing but sines.',
        functions: ['turbulence2', 'turbulence3'],
        demo: { show: 'color', code: 'vec2 q = turbulence2(p * 5.0, iTime);\n0.5 + 0.45 * cos(q.x * 0.9 + q.y * 0.4 + vec3(0.2, 1.1, 2.0))' },
        credit: { name: 'Xor, for the idea', url: 'https://mini.gmshaders.com/p/turbulence' },
        keywords: 'fluid fire water'
    },
    {
        id: 'gyroid',
        name: 'Gyroid',
        category: 'Noise',
        description: 'A surface that folds forever, and soft 3D noise for very little work.',
        functions: ['gyroidNoise3', 'gyroid'],
        demo: { show: 'value', code: 'smoothstep(0.2, 0.8, gyroidNoise3(vec3(p * 7.0, iTime * 0.5), 5))' },
        keywords: 'cheap dot noise'
    },
    {
        id: 'curl-noise',
        name: 'Curl noise',
        category: 'Noise',
        description: 'Which way things float. For particles, smoke and hair.',
        functions: ['curlNoise2'],
        demo: { show: 'color', code: 'vec2 flow = curlNoise2(p * 4.0 + iTime * 0.2);\nvec3 tint = 0.5 + 0.5 * cos(atan(flow.y, flow.x) + vec3(0.0, 1.2, 2.4));\ntint * (0.25 + 0.6 * length(flow))' },
        keywords: 'flow field particles vector'
    },

    {
        id: 'palette',
        name: 'Cosine palette',
        category: 'Color',
        description: 'Endless gradients from four colors.',
        functions: ['palette'],
        demo: { show: 'color', code: 'palette(length(p) * 1.4 - iTime * 0.2, vec3(0.5), vec3(0.5), vec3(1.0), vec3(0.0, 0.1, 0.2))' },
        credit: { name: 'Inigo Quilez', url: 'https://iquilezles.org/articles/palettes/' },
        keywords: 'gradient rainbow'
    },
    {
        id: 'hsv',
        name: 'HSV',
        category: 'Color',
        description: 'Hue, saturation and value, and back.',
        functions: ['hsvToRgb', 'rgbToHsv'],
        demo: { show: 'color', code: 'hsvToRgb(vec3(fragUV.x + iTime * 0.1, fragUV.y, 1.0))' },
        keywords: 'hue rainbow hsb'
    },
    {
        id: 'oklab',
        name: 'Oklab',
        category: 'Color',
        description: 'Colors where equal steps look equal. Gradients without a dirty middle.',
        functions: ['mixOklab', 'rgbToOklab', 'oklabToRgb', 'oklabToOklch', 'oklchToOklab'],
        demo: { show: 'color', code: 'vec3 blue = vec3(0.05, 0.2, 1.0);\nvec3 yellow = vec3(1.0, 0.85, 0.1);\nfloat plain = step(fragUV.y, 0.5);\nmix(mixOklab(blue, yellow, fragUV.x), mix(blue, yellow, fragUV.x), plain)' },
        credit: { name: 'Björn Ottosson', url: 'https://bottosson.github.io/posts/oklab/' },
        keywords: 'oklch perceptual gradient lch'
    },
    {
        id: 'srgb',
        name: 'Linear light and sRGB',
        category: 'Color',
        description: 'Turns colors of the screen into light, to add them properly, and back.',
        functions: ['srgbToLinear', 'linearToSrgb'],
        demo: { show: 'color', code: 'vec3 red = vec3(1.0, 0.2, 0.1) * smoothstep(0.42, 0.1, distance(p, vec2(-0.2, 0.0)));\nvec3 blue = vec3(0.1, 0.5, 1.0) * smoothstep(0.42, 0.1, distance(p, vec2(0.2, 0.0)));\nlinearToSrgb(srgbToLinear(red) + srgbToLinear(blue))' },
        keywords: 'gamma'
    },
    {
        id: 'tonemapping',
        name: 'Tone mapping',
        category: 'Color',
        description: 'Fits light of any brightness in the screen, instead of cutting it.',
        functions: ['tonemapAces', 'tonemapReinhard', 'tonemapWhite'],
        demo: { show: 'color', code: 'vec3 light = vec3(1.0, 0.4, 0.12) * 0.045 / dot(p, p) * (1.0 + 0.5 * sin(iTime));\nmix(clamp(light, vec3(0.0), vec3(1.0)), linearToSrgb(tonemapAces(light)), step(p.x, 0.0))' },
        credit: { name: 'Krzysztof Narkowicz and Erik Reinhard', url: 'https://knarkowicz.wordpress.com/2016/01/06/aces-filmic-tone-mapping-curve/' },
        keywords: 'aces hdr reinhard exposure film'
    },
    {
        id: 'hue',
        name: 'Hue rotation',
        category: 'Color',
        description: 'Turns every color around the wheel.',
        functions: ['hueRotate'],
        demo: { show: 'color', code: 'vec3 color = mix(vec3(1.0, 0.35, 0.2), vec3(1.0, 0.8, 0.3), fragUV.y);\nhueRotate(color, floor(fragUV.x * 7.0) * 0.9 + iTime)' }
    },
    {
        id: 'saturation',
        name: 'Saturation',
        category: 'Color',
        description: 'More or less color, and how bright a color looks.',
        functions: ['saturation', 'luminance'],
        demo: { show: 'color', code: 'vec3 color = 0.5 + 0.4 * cos(p.y * 5.0 + iTime + vec3(0.0, 2.0, 4.0));\nsaturation(color, fragUV.x * 2.0)' },
        keywords: 'gray grey brightness luma'
    },
    {
        id: 'dither',
        name: 'Dithering',
        category: 'Color',
        description: 'Few colors, with a pattern of pixels in between.',
        functions: ['dither', 'bayer4'],
        demo: { show: 'color', code: 'vec2 pixel = floor(fragCoord * 90.0 / iResolution.y);\nvec3 color = mix(vec3(0.1, 0.05, 0.3), vec3(1.0, 0.65, 0.4), 0.5 + 0.5 * sin(fragUV.x * 5.0 + fragUV.y * 3.0 + iTime));\ndither(color, pixel, 3.0)' },
        keywords: 'bayer retro pixel art banding'
    },
    {
        id: 'vignette',
        name: 'Vignette',
        category: 'Color',
        description: 'Darker corners, like an old lens.',
        functions: ['vignette'],
        demo: { show: 'color', code: 'mix(vec3(1.0, 0.72, 0.45), vec3(0.85, 0.35, 0.45), fragUV.y) * vignette(fragUV, 0.6 + 0.3 * sin(iTime))' }
    },

    {
        id: 'uv',
        name: 'Centered coordinates',
        category: 'Coordinates',
        description: 'Puts 0 in the center, and keeps circles round on any screen.',
        functions: ['uvFit', 'uvFill', 'uvFrom', 'uvCover'],
        demo: { show: 'color', code: 'vec2 uv = uvFit(fragCoord, iResolution);\nvec2 lines = smoothstep(vec2(0.47), vec2(0.49), abs(fract(uv * 10.0) - 0.5));\nmix(vec3(uv + 0.5, 0.45), vec3(1.0), 0.6 * max(lines.x, lines.y))' },
        keywords: 'uv aspect ratio normalize screen'
    },
    {
        id: 'rotate',
        name: 'Rotation',
        category: 'Coordinates',
        description: 'Turns points in 2D, or around any axis in 3D.',
        functions: ['rotate2', 'rotateAxis', 'rotateEuler'],
        demo: { show: 'shape', code: 'vec2 q = rotate2(iTime * 0.7) * p;\nsdBox2(q, vec2(0.28, 0.12))' },
        keywords: 'matrix euler angle spin'
    },
    {
        id: 'quaternion',
        name: 'Quaternions',
        category: 'Coordinates',
        description: 'Turns in 3D that can be joined and mixed.',
        functions: ['quatFromAxis', 'quatRotate', 'quatMultiply', 'quatSlerp', 'quatToMatrix'],
        demo: { show: 'solid', code: 'vec4 turn = quatSlerp(quatFromAxis(vec3(1.0, 0.0, 0.0), 0.0), quatFromAxis(vec3(0.0, 0.0, 1.0), 1.6), 0.5 + 0.5 * sin(iTime));\nsdRoundBox3(quatRotate(turn, p), vec3(0.75, 0.3, 0.45), 0.06)' },
        keywords: 'slerp orientation'
    },
    {
        id: 'polar',
        name: 'Polar coordinates',
        category: 'Coordinates',
        description: 'A distance and an angle instead of x and y, and back.',
        functions: ['toPolar', 'fromPolar', 'toSpherical', 'fromSpherical'],
        demo: { show: 'value', code: 'vec2 polar = toPolar(p);\nsmoothstep(-0.2, 0.2, sin(polar.y * 6.0 + polar.x * 14.0 - iTime * 2.0))' },
        keywords: 'spherical angle radius spiral'
    },
    {
        id: 'repeat',
        name: 'Repeat',
        category: 'Coordinates',
        description: 'Tiles that repeat forever, or that reflect the next one.',
        functions: ['repeat2', 'mirror2'],
        demo: { show: 'shape', code: 'vec2 q = repeat2(p + iTime * 0.05, vec2(0.3));\nsdStar(q, 0.09, 0.5)' },
        keywords: 'tile mirror pattern modulo'
    },
    {
        id: 'kaleidoscope',
        name: 'Kaleidoscope',
        category: 'Coordinates',
        description: 'Repeats a slice around the center.',
        functions: ['kaleidoscope', 'repeatAngle'],
        demo: { show: 'color', code: 'vec2 q = kaleidoscope(p, 8.0) + vec2(iTime * 0.08, 0.0);\n0.5 + 0.5 * cos(vec3(0.0, 0.9, 1.8) + 18.0 * sin(q.x * 7.0) * sin(q.y * 9.0 + iTime * 0.3))' },
        keywords: 'angular radial mandala mirror'
    },
    {
        id: 'hexagon-grid',
        name: 'Hexagon grid',
        category: 'Coordinates',
        description: 'Tiles of hexagons, each one with its center.',
        functions: ['hexagonGrid'],
        demo: { show: 'color', code: 'vec4 tile = hexagonGrid(p * 7.0);\nfloat glow = 0.5 + 0.5 * sin(random2(tile.zw) * 6.3 + iTime * 1.5);\nmix(vec3(0.1, 0.09, 0.22), vec3(1.0, 0.62, 0.36), glow) * smoothstep(0.0, 0.03, -sdHexagon(tile.yx, 0.47))' },
        keywords: 'honeycomb tiles hex'
    },

    {
        id: 'easing',
        name: 'Easing',
        category: 'Math',
        description: 'Moves from 0 to 1 with character.',
        functions: [
            ...['Quad', 'Cubic', 'Quart', 'Quint', 'Expo', 'Sine', 'Circ', 'Back'].flatMap((name) => [`easeIn${name}`, `easeOut${name}`, `easeInOut${name}`]),
            'easeOutElastic',
            'easeOutBounce'
        ],
        demo: { show: 'curve', code: 'easeOutBounce(x)' },
        keywords: 'animation tween bounce elastic spring ease'
    },
    {
        id: 'smooth-min',
        name: 'Smooth minimum',
        category: 'Math',
        description: 'The smaller of two values, melted where they meet.',
        functions: ['smoothMin', 'smoothMax'],
        demo: { show: 'shape', code: 'float a = sdCircle(p - vec2(0.24 * sin(iTime), 0.0), 0.16);\nfloat b = sdCircle(p + vec2(0.24 * sin(iTime), 0.0), 0.12);\nsmoothMin(a, b, 0.2)' },
        credit: { name: 'Inigo Quilez', url: 'https://iquilezles.org/articles/smin/' },
        keywords: 'smin blend metaballs maximum'
    },
    {
        id: 'remap',
        name: 'Remap',
        category: 'Math',
        description: 'Moves a value from one range to another.',
        functions: ['remap', 'unlerp'],
        demo: { show: 'curve', code: 'remap(sin(x * 12.0 + iTime), -1.0, 1.0, 0.2, 0.8)' },
        keywords: 'map range inverse lerp fit'
    },
    {
        id: 'smootherstep',
        name: 'Smootherstep',
        category: 'Math',
        description: 'Like smoothstep, with softer ends.',
        functions: ['smootherstep'],
        demo: { show: 'curve', code: 'smootherstep(0.2, 0.8, x)' },
        credit: { name: 'Ken Perlin', url: 'https://mrl.cs.nyu.edu/~perlin/paper445.pdf' }
    },
    {
        id: 'waves',
        name: 'Waves and bumps',
        category: 'Math',
        description: 'Up and down in straight lines, or once with soft sides.',
        functions: ['triangleWave', 'bump'],
        demo: { show: 'curve', code: 'triangleWave(x * 3.0 + iTime * 0.3) * bump(0.5, 0.5, x)' },
        keywords: 'pulse triangle zigzag'
    },
    {
        id: 'antialias',
        name: 'Antialiasing',
        category: 'Math',
        description: 'Clean edges, one pixel wide at any size.',
        functions: ['antialias', 'antialiasLine'],
        demo: { show: 'color', code: 'float d = sdStar(rotate2(iTime * 0.2) * p, 0.38, 0.45);\nmix(vec3(0.09, 0.08, 0.16), vec3(1.0, 0.75, 0.45), antialias(d)) + vec3(0.4, 0.4, 0.9) * antialiasLine(d - 0.05, 2.0)' },
        keywords: 'aa smooth edge fwidth line stroke'
    },
    {
        id: 'complex',
        name: 'Complex numbers',
        category: 'Math',
        description: 'For fractals, and to bend space.',
        functions: ['complexMultiply', 'complexDivide', 'complexPower', 'complexExp', 'complexLog', 'complexSin', 'complexCos'],
        demo: { show: 'color', code: 'vec2 z = p * 3.0;\nvec2 w = complexDivide(complexPower(z, 3.0) - vec2(1.0, 0.0), z + 0.6 * vec2(cos(iTime), sin(iTime)));\nhsvToRgb(vec3(atan(w.y, w.x) / 6.28318531, 0.65, 0.6 + 0.4 * fract(log(length(w)))))' },
        keywords: 'fractal mandelbrot julia'
    },

    { id: 'circle', name: 'Circle', category: '2D shapes', description: 'Distance to a circle.', functions: ['sdCircle'], demo: { show: 'shape', code: 'sdCircle(p, 0.26)' }, credit: QUILEZ_2D },
    { id: 'box-2d', name: 'Rectangle', category: '2D shapes', description: 'Distance to a rectangle, with sharp or round corners.', functions: ['sdRoundBox2', 'sdBox2'], demo: { show: 'shape', code: 'sdRoundBox2(p, vec2(0.42, 0.22), 0.11 + 0.1 * sin(iTime))' }, credit: QUILEZ_2D, keywords: 'box square rounded' },
    { id: 'segment', name: 'Line and capsule', category: '2D shapes', description: 'Distance to a line between two points, thin or thick.', functions: ['sdSegment2', 'sdCapsule2'], demo: { show: 'shape', code: 'vec2 end = 0.3 * vec2(cos(iTime), sin(iTime));\nsdCapsule2(p, -end, end, 0.08)' }, credit: QUILEZ_2D, keywords: 'segment pill stroke' },
    { id: 'triangle', name: 'Triangle', category: '2D shapes', description: 'Distance to a triangle with equal sides.', functions: ['sdTriangle'], demo: { show: 'shape', code: 'sdTriangle(p + vec2(0.0, 0.06), 0.32)' }, credit: QUILEZ_2D },
    { id: 'pentagon', name: 'Pentagon', category: '2D shapes', description: 'Distance to a shape of five sides.', functions: ['sdPentagon'], demo: { show: 'shape', code: 'sdPentagon(p, 0.26)' }, credit: QUILEZ_2D },
    { id: 'hexagon', name: 'Hexagon', category: '2D shapes', description: 'Distance to a shape of six sides.', functions: ['sdHexagon'], demo: { show: 'shape', code: 'sdHexagon(p, 0.26)' }, credit: QUILEZ_2D },
    { id: 'star', name: 'Star', category: '2D shapes', description: 'Distance to a star with five points.', functions: ['sdStar'], demo: { show: 'shape', code: 'sdStar(p, 0.36, 0.55 + 0.15 * sin(iTime))' }, credit: QUILEZ_2D, keywords: 'pentagram' },
    { id: 'ring', name: 'Ring and arc', category: '2D shapes', description: 'Distance to a ring, whole or open.', functions: ['sdArc', 'sdRing'], demo: { show: 'shape', code: 'sdArc(p, 1.9 + 0.9 * sin(iTime), 0.27, 0.12)' }, credit: QUILEZ_2D, keywords: 'annulus progress' },
    { id: 'ellipse', name: 'Ellipse', category: '2D shapes', description: 'Distance to an ellipse, good enough to draw it.', functions: ['sdEllipse'], demo: { show: 'shape', code: 'sdEllipse(p, vec2(0.45, 0.25 + 0.08 * sin(iTime)))' }, credit: { name: 'Inigo Quilez', url: 'https://iquilezles.org/articles/ellipsoids/' }, keywords: 'oval' },
    { id: 'heart', name: 'Heart', category: '2D shapes', description: 'Distance to a heart.', functions: ['sdHeart'], demo: { show: 'shape', code: 'float beat = 0.58 + 0.04 * sin(iTime * 4.0);\nsdHeart(p / beat + vec2(0.0, 0.55)) * beat' }, credit: QUILEZ_2D, keywords: 'love' },
    { id: 'moon', name: 'Moon', category: '2D shapes', description: 'Distance to a circle with a bite.', functions: ['sdMoon'], demo: { show: 'shape', code: 'sdMoon(p, 0.32, 0.28, 0.14 + 0.06 * sin(iTime))' }, credit: QUILEZ_2D, keywords: 'crescent' },
    { id: 'vesica', name: 'Eye', category: '2D shapes', description: 'Distance to two circles that cross.', functions: ['sdVesica'], demo: { show: 'shape', code: 'sdVesica(p.yx, 0.5, 0.28)' }, credit: QUILEZ_2D, keywords: 'vesica lens leaf almond' },
    { id: 'cross', name: 'Cross', category: '2D shapes', description: 'Distance to a cross.', functions: ['sdCross'], demo: { show: 'shape', code: 'sdCross(p, 0.33, 0.2)' }, credit: QUILEZ_2D, keywords: 'plus' },

    { id: 'sphere', name: 'Sphere', category: '3D shapes', description: 'Distance to a sphere.', functions: ['sdSphere'], demo: { show: 'solid', code: 'sdSphere(p, 0.8)' }, credit: QUILEZ_3D, keywords: 'ball' },
    { id: 'box-3d', name: 'Box', category: '3D shapes', description: 'Distance to a box, with sharp or round edges.', functions: ['sdBox3', 'sdRoundBox3'], demo: { show: 'solid', code: 'sdRoundBox3(p, vec3(0.6), 0.1)' }, credit: QUILEZ_3D, keywords: 'cube rounded' },
    { id: 'torus', name: 'Torus', category: '3D shapes', description: 'Distance to a torus.', functions: ['sdTorus'], demo: { show: 'solid', code: 'sdTorus(rotateAxis(p, vec3(1.0, 0.0, 0.0), 0.9), 0.68, 0.24)' }, credit: QUILEZ_3D, keywords: 'donut ring' },
    { id: 'capsule', name: 'Capsule', category: '3D shapes', description: 'Distance to a thick line between two points.', functions: ['sdCapsule3'], demo: { show: 'solid', code: 'sdCapsule3(p, vec3(-0.5, -0.4, 0.0), vec3(0.5, 0.4, 0.2), 0.32)' }, credit: QUILEZ_3D, keywords: 'pill line segment' },
    { id: 'cylinder', name: 'Cylinder', category: '3D shapes', description: 'Distance to a vertical cylinder.', functions: ['sdCylinder'], demo: { show: 'solid', code: 'sdCylinder(p, 0.55, 1.2)' }, credit: QUILEZ_3D },
    { id: 'cone', name: 'Cone', category: '3D shapes', description: 'Distance to a cone that points up.', functions: ['sdCone'], demo: { show: 'solid', code: 'sdCone(p, 0.7, 1.4)' }, credit: QUILEZ_3D },
    { id: 'round-cone', name: 'Round cone', category: '3D shapes', description: 'Distance to two spheres and everything between them.', functions: ['sdRoundCone'], demo: { show: 'solid', code: 'sdRoundCone(p + vec3(0.0, 0.4, 0.0), 0.55, 0.25, 0.9)' }, credit: QUILEZ_3D, keywords: 'egg' },
    { id: 'hexagon-prism', name: 'Hexagon prism', category: '3D shapes', description: 'Distance to a prism of six sides.', functions: ['sdHexagonPrism'], demo: { show: 'solid', code: 'sdHexagonPrism(p, 0.65, 0.7) - 0.03' }, credit: QUILEZ_3D, keywords: 'nut' },
    { id: 'octahedron', name: 'Octahedron', category: '3D shapes', description: 'Distance to two pyramids, one on top of the other.', functions: ['sdOctahedron'], demo: { show: 'solid', code: 'sdOctahedron(p, 1.0)' }, credit: QUILEZ_3D, keywords: 'gem diamond crystal' },
    { id: 'plane', name: 'Plane', category: '3D shapes', description: 'Distance to an endless floor.', functions: ['sdPlane'], demo: { show: 'solid', code: 'float ground = sdPlane(p, vec3(0.0, 1.0, 0.0), -0.45 + 0.08 * sin(p.x * 4.0 + iTime * 2.0) * sin(p.z * 4.0));\nmin(max(ground, length(p) - 1.1) * 0.7, sdSphere(p - vec3(0.0, 0.2, 0.0), 0.35))' }, credit: QUILEZ_3D, keywords: 'floor ground' },

    {
        id: 'operations',
        name: 'Combine shapes',
        category: '3D scenes',
        description: 'Joins, cuts and melts shapes, in 2D or in 3D.',
        functions: ['opUnion', 'opIntersect', 'opSubtract', 'opSmoothUnion', 'opSmoothIntersect', 'opSmoothSubtract', 'opShell', 'opExtrude'],
        demo: { show: 'solid', code: 'float body = sdRoundBox3(p, vec3(0.6), 0.08);\nfloat hole = sdSphere(p, 0.68 + 0.08 * sin(iTime));\nopSmoothUnion(opSubtract(body, hole), sdSphere(p, 0.36), 0.12)' },
        credit: QUILEZ_3D,
        keywords: 'union subtract intersection boolean csg smooth extrude onion'
    },
    {
        id: 'ray-marching',
        name: 'Ray marching',
        category: '3D scenes',
        description: 'Draws the scene that you describe in map, with normals, shadows and dark corners.',
        functions: ['rayMarch', 'map', 'mapNormal', 'softShadow', 'ambientOcclusion', 'rayDirection'],
        demo: {
            show: 'solid',
            code: 'float ground = p.y + 0.75;\nfloat ball = sdSphere(p - vec3(0.0, 0.1 + 0.25 * abs(sin(iTime * 2.0)), 0.0), 0.5);\nopSmoothUnion(max(ground, length(p.xz) - 1.2), min(ball, sdTorus(p + vec3(0.0, 0.55, 0.0), 0.85, 0.14)), 0.12)'
        },
        keywords: 'sphere tracing camera shadow ao occlusion sdf normal'
    },
    {
        id: 'ray-shapes',
        name: 'Ray intersections',
        category: '3D scenes',
        description: 'Where a ray hits a sphere, a plane, a box or a triangle, in one step.',
        functions: ['raySphere', 'rayPlane', 'rayBox', 'rayTriangle'],
        demo: {
            show: 'color',
            code: 'vec3 eye = vec3(0.0, 1.0, 3.2);\nvec3 ray = rayDirection(p, eye, vec3(0.0, 0.1, 0.0), 1.2);\nfloat ball = raySphere(eye, ray, vec3(0.0, 0.2, 0.0), 0.7);\nfloat ground = rayPlane(eye, ray, vec3(0.0, 1.0, 0.0), -0.5);\nvec3 at = eye + ray * ground;\nfloat tiles = triangleWave(0.5 * (floor(at.x * 2.0) + floor(at.z * 2.0 - iTime)));\nvec3 floorColor = mix(vec3(0.12, 0.11, 0.24), vec3(0.75, 0.72, 0.95), tiles) * exp(-0.12 * ground) * step(0.0, ground);\nvec3 normal = eye + ray * ball - vec3(0.0, 0.2, 0.0);\nmix(floorColor, vec3(1.0, 0.6, 0.35) * softLight(normalize(normal), normalize(vec3(0.6, 0.8, 0.4))), step(0.0, ball))'
        },
        credit: { name: 'Inigo Quilez', url: 'https://iquilezles.org/articles/intersectors/' },
        keywords: 'raytracing intersect hit aabb'
    },
    {
        id: 'lighting',
        name: 'Light on a surface',
        category: '3D scenes',
        description: 'Soft light, shiny spots and bright edges. Also for Mesh passes.',
        functions: ['softLight', 'specular', 'fresnel'],
        demo: {
            show: 'color',
            code: 'vec2 q = p * 2.3;\nvec3 normal = vec3(q, sqrt(max(1.0 - dot(q, q), 0.0)));\nvec3 view = vec3(0.0, 0.0, 1.0);\nvec3 light = normalize(vec3(cos(iTime), 0.8, 0.7));\nvec3 color = vec3(0.85, 0.3, 0.35) * softLight(normal, light) + 0.8 * specular(normal, view, light, 60.0) + vec3(0.4, 0.5, 1.0) * fresnel(normal, view, 3.0);\nmix(vec3(0.07, 0.07, 0.1), color, step(length(q), 1.0))'
        },
        keywords: 'phong blinn fresnel rim diffuse specular'
    }
];

const text = ({ name, description, category, keywords = '', functions, credit }: Snippet) => [name, description, category, keywords, ...functions, credit?.name].join(' ').toLowerCase();

/** Every word has to be somewhere in the card. */
export function searchSnippets(search: string, category: Category | null): Snippet[] {
    const words = search.toLowerCase().split(/\s+/).filter(Boolean);
    return SNIPPETS.filter((snippet) => (!category || snippet.category === category) && words.every((word) => text(snippet).includes(word)));
}
