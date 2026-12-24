// Scrambles the bits of a number
uint mixBits(uint value) {
    uint x = value + 0x9e3779b9u;
    x = (x ^ (x >> 16u)) * 0x21f0aaadu;
    x = (x ^ (x >> 15u)) * 0xd35a2d97u;
    return x ^ (x >> 15u);
}

// The bits of a number. 0.0 and -0.0 are the same one
uint bitsOf(float value) {
    return value == 0.0 ? 0u : floatBitsToUint(value);
}

// Bits as a number from 0 to 1
float bitsToUnit(uint bits) {
    return float(bits >> 8u) / 16777216.0;
}

// A random number from 0 to 1 for each number
float random1(float p) {
    return bitsToUnit(mixBits(bitsOf(p)));
}

// A random number from 0 to 1 for each 2D point
float random2(vec2 p) {
    return bitsToUnit(mixBits(bitsOf(p.x) ^ mixBits(bitsOf(p.y))));
}

// A random number from 0 to 1 for each 3D point
float random3(vec3 p) {
    return bitsToUnit(mixBits(bitsOf(p.x) ^ mixBits(bitsOf(p.y) ^ mixBits(bitsOf(p.z)))));
}

// Two random numbers from 0 to 1 for each 2D point
vec2 randomVec2(vec2 p) {
    uint x = mixBits(bitsOf(p.x) ^ mixBits(bitsOf(p.y)));
    uint y = mixBits(x);
    return vec2(bitsToUnit(x), bitsToUnit(y));
}

// Three random numbers from 0 to 1 for each 3D point
vec3 randomVec3(vec3 p) {
    uint x = mixBits(bitsOf(p.x) ^ mixBits(bitsOf(p.y) ^ mixBits(bitsOf(p.z))));
    uint y = mixBits(x);
    uint z = mixBits(y);
    return vec3(bitsToUnit(x), bitsToUnit(y), bitsToUnit(z));
}

// Random values on a grid, with smooth steps between them. From 0 to 1
float valueNoise2(vec2 p) {
    vec2 cell = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float bottom = mix(random2(cell), random2(cell + vec2(1.0, 0.0)), u.x);
    float top = mix(random2(cell + vec2(0.0, 1.0)), random2(cell + vec2(1.0, 1.0)), u.x);
    return mix(bottom, top, u.y);
}

// Value noise in 3D. Use the time as z to animate it. From 0 to 1
float valueNoise3(vec3 p) {
    vec3 cell = floor(p);
    vec3 f = fract(p);
    vec3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float a = mix(random3(cell), random3(cell + vec3(1.0, 0.0, 0.0)), u.x);
    float b = mix(random3(cell + vec3(0.0, 1.0, 0.0)), random3(cell + vec3(1.0, 1.0, 0.0)), u.x);
    float c = mix(random3(cell + vec3(0.0, 0.0, 1.0)), random3(cell + vec3(1.0, 0.0, 1.0)), u.x);
    float d = mix(random3(cell + vec3(0.0, 1.0, 1.0)), random3(cell + vec3(1.0, 1.0, 1.0)), u.x);
    return mix(mix(a, b, u.y), mix(c, d, u.y), u.z);
}

// How much a corner of the grid pushes a 2D point
float cornerSlope2(vec2 cell, vec2 offset) {
    float angle = random2(cell) * 6.28318531;
    return dot(vec2(cos(angle), sin(angle)), offset);
}

// Random slopes on a grid: rounder than value noise. From -1 to 1
float gradientNoise2(vec2 p) {
    vec2 cell = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    vec2 x = vec2(1.0, 0.0);
    vec2 y = vec2(0.0, 1.0);
    float bottom = mix(cornerSlope2(cell, f), cornerSlope2(cell + x, f - x), u.x);
    float top = mix(cornerSlope2(cell + y, f - y), cornerSlope2(cell + x + y, f - x - y), u.x);
    return mix(bottom, top, u.y) * 1.414;
}

// How much a corner of the grid pushes a 3D point
float cornerSlope3(vec3 cell, vec3 offset) {
    return dot(normalize(randomVec3(cell) * 2.0 - 0.999), offset);
}

// Gradient noise in 3D. Use the time as z to animate it. From -1 to 1
float gradientNoise3(vec3 p) {
    vec3 cell = floor(p);
    vec3 f = fract(p);
    vec3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    vec3 x = vec3(1.0, 0.0, 0.0);
    vec3 y = vec3(0.0, 1.0, 0.0);
    vec3 z = vec3(0.0, 0.0, 1.0);
    float a = mix(cornerSlope3(cell, f), cornerSlope3(cell + x, f - x), u.x);
    float b = mix(cornerSlope3(cell + y, f - y), cornerSlope3(cell + x + y, f - x - y), u.x);
    float c = mix(cornerSlope3(cell + z, f - z), cornerSlope3(cell + x + z, f - x - z), u.x);
    float d = mix(cornerSlope3(cell + y + z, f - y - z), cornerSlope3(cell + x + y + z, f - x - y - z), u.x);
    return mix(mix(a, b, u.y), mix(c, d, u.y), u.z) * 1.3;
}

// Shuffles three numbers from 0 to 288. From webgl-noise
vec3 permute3(vec3 v) {
    vec3 x = (v * 34.0 + 1.0) * v;
    return x - floor(x / 289.0) * 289.0;
}

// Gradient noise on triangles, with no grid to be seen. From -1 to 1
// webgl-noise, (C) 2011 Ashima Arts and Stefan Gustavson, MIT License
float simplexNoise2(vec2 p) {
    vec2 corner = floor(p + dot(p, vec2(0.366025404)));
    vec2 x0 = p - corner + dot(corner, vec2(0.211324865));
    vec2 middle = x0.x > x0.y ? vec2(1.0, 0.0) : vec2(0.0, 1.0);
    vec2 x1 = x0 - middle + 0.211324865;
    vec2 x2 = x0 - 0.577350269;

    vec2 i = corner - floor(corner / 289.0) * 289.0;
    vec3 hash = permute3(permute3(i.y + vec3(0.0, middle.y, 1.0)) + i.x + vec3(0.0, middle.x, 1.0));
    vec3 gx = 2.0 * fract(hash * 0.024390244) - 1.0;
    vec3 gy = abs(gx) - 0.5;
    vec3 a = gx - floor(gx + 0.5);

    vec3 m = max(0.5 - vec3(dot(x0, x0), dot(x1, x1), dot(x2, x2)), vec3(0.0));
    vec3 weight = m * m * m * m * (1.792842914 - 0.853734721 * (a * a + gy * gy));
    vec3 slope = vec3(a.x * x0.x + gy.x * x0.y, a.y * x1.x + gy.y * x1.y, a.z * x2.x + gy.z * x2.y);
    return 130.0 * dot(weight, slope);
}

// Shuffles four numbers from 0 to 288. From webgl-noise
vec4 permute4(vec4 v) {
    vec4 x = (v * 34.0 + 1.0) * v;
    return x - floor(x / 289.0) * 289.0;
}

// Simplex noise in 3D. Use the time as z to animate it. From -1 to 1
// webgl-noise, (C) 2011 Ashima Arts and Stefan Gustavson, MIT License
float simplexNoise3(vec3 p) {
    vec3 corner = floor(p + dot(p, vec3(0.333333333)));
    vec3 x0 = p - corner + dot(corner, vec3(0.166666667));
    vec3 g = step(x0.yzx, x0.xyz);
    vec3 l = 1.0 - g;
    vec3 i1 = min(g.xyz, l.zxy);
    vec3 i2 = max(g.xyz, l.zxy);
    vec3 x1 = x0 - i1 + 0.166666667;
    vec3 x2 = x0 - i2 + 0.333333333;
    vec3 x3 = x0 - 0.5;

    vec3 i = corner - floor(corner / 289.0) * 289.0;
    vec4 hashZ = permute4(i.z + vec4(0.0, i1.z, i2.z, 1.0));
    vec4 hashY = permute4(hashZ + i.y + vec4(0.0, i1.y, i2.y, 1.0));
    vec4 hash = permute4(hashY + i.x + vec4(0.0, i1.x, i2.x, 1.0));

    // The slopes are points of a 7 by 7 grid, folded over an octahedron
    vec4 j = hash - 49.0 * floor(hash / 49.0);
    vec4 gx = floor(j / 7.0);
    vec4 x = gx * 0.285714286 - 0.928571429;
    vec4 y = (j - 7.0 * gx) * 0.285714286 - 0.928571429;
    vec4 h = 1.0 - abs(x) - abs(y);
    vec4 fold = -step(h, vec4(0.0));
    vec4 ax = x + (floor(x) * 2.0 + 1.0) * fold;
    vec4 ay = y + (floor(y) * 2.0 + 1.0) * fold;
    vec4 scale = 1.792842914 - 0.853734721 * (ax * ax + ay * ay + h * h);

    vec4 m = max(0.5 - vec4(dot(x0, x0), dot(x1, x1), dot(x2, x2), dot(x3, x3)), vec4(0.0));
    vec4 slope = vec4(dot(vec3(ax.x, ay.x, h.x), x0), dot(vec3(ax.y, ay.y, h.y), x1), dot(vec3(ax.z, ay.z, h.z), x2), dot(vec3(ax.w, ay.w, h.w), x3));
    return 105.0 * dot(m * m * m * m, slope * scale);
}

// Layers of noise, each one smaller and weaker. From 0 to 1
float fbm2(vec2 p, int octaves) {
    vec2 q = p;
    float sum = 0.0;
    float total = 0.0;
    float amplitude = 0.5;
    for (int i = 0; i < octaves; i++) {
        sum += amplitude * valueNoise2(q);
        total += amplitude;
        amplitude *= 0.5;
        // Twice as small, and turned so the grids do not line up
        q = vec2(1.6 * q.x - 1.2 * q.y, 1.2 * q.x + 1.6 * q.y) + 17.3;
    }
    return sum / total;
}

// Layers of noise in 3D. Use the time as z to animate it. From 0 to 1
float fbm3(vec3 p, int octaves) {
    vec3 q = p;
    float sum = 0.0;
    float total = 0.0;
    float amplitude = 0.5;
    for (int i = 0; i < octaves; i++) {
        sum += amplitude * valueNoise3(q);
        total += amplitude;
        amplitude *= 0.5;
        q = vec3(1.6 * q.x - 1.2 * q.y, 1.2 * q.x + 1.6 * q.y, 2.0 * q.z) + 17.3;
    }
    return sum / total;
}

// Noise bent by more noise, like marble or smoke. From 0 to 1
float warpedNoise2(vec2 p, float strength) {
    vec2 bend = vec2(fbm2(p, 4), fbm2(p + vec2(5.2, 1.3), 4)) - 0.5;
    return fbm2(p + bend * strength, 5);
}

// Cells around random points: distance to the closest one, to the second one, and a random number for the cell
vec3 voronoi2(vec2 p) {
    vec2 cell = floor(p);
    vec3 result = vec3(8.0, 8.0, 0.0);
    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            vec2 neighbor = cell + vec2(float(x), float(y));
            float d = distance(p, neighbor + randomVec2(neighbor));
            if (d < result.x) {
                result = vec3(d, result.x, random2(neighbor + 0.5));
            } else if (d < result.y) {
                result.y = d;
            }
        }
    }
    return result;
}

// Cells around random points in 3D, with the same three values
vec3 voronoi3(vec3 p) {
    vec3 cell = floor(p);
    vec3 result = vec3(8.0, 8.0, 0.0);
    for (int z = -1; z <= 1; z++) {
        for (int y = -1; y <= 1; y++) {
            for (int x = -1; x <= 1; x++) {
                vec3 neighbor = cell + vec3(float(x), float(y), float(z));
                float d = distance(p, neighbor + randomVec3(neighbor));
                if (d < result.x) {
                    result = vec3(d, result.x, random3(neighbor + 0.5));
                } else if (d < result.y) {
                    result.y = d;
                }
            }
        }
    }
    return result;
}

// Distance to the border between two cells, to draw lines of the same width
float voronoiBorder2(vec2 p) {
    vec2 cell = floor(p);
    vec2 closest = vec2(8.0);
    for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
            vec2 neighbor = cell + vec2(float(x), float(y));
            vec2 to = neighbor + randomVec2(neighbor) - p;
            if (dot(to, to) < dot(closest, closest)) {
                closest = to;
            }
        }
    }
    float border = 8.0;
    vec2 home = floor(p + closest);
    for (int y = -2; y <= 2; y++) {
        for (int x = -2; x <= 2; x++) {
            vec2 neighbor = home + vec2(float(x), float(y));
            vec2 to = neighbor + randomVec2(neighbor) - p;
            vec2 between = to - closest;
            if (dot(between, between) > 0.00001) {
                border = min(border, dot(0.5 * (closest + to), normalize(between)));
            }
        }
    }
    return border;
}

// Moves the points as if they were in a fluid. Use the result to draw anything
vec2 turbulence2(vec2 p, float time) {
    vec2 q = p;
    float frequency = 1.0;
    for (int i = 0; i < 9; i++) {
        // Every wave goes in another direction, and pushes sideways
        float angle = float(i) * 2.39996323;
        vec2 along = vec2(cos(angle), sin(angle));
        float wave = sin(dot(q, along) * frequency + time + angle);
        q += vec2(-along.y, along.x) * wave * 0.7 / frequency;
        frequency *= 1.4;
    }
    return q;
}

// Moves the points in 3D as if they were in a fluid
vec3 turbulence3(vec3 p, float time) {
    vec3 q = p;
    float frequency = 1.0;
    for (int i = 0; i < 9; i++) {
        float angle = float(i) * 2.39996323;
        float height = 1.0 - (float(i) + 0.5) / 4.5;
        float radius = sqrt(1.0 - height * height);
        vec3 along = vec3(cos(angle) * radius, height, sin(angle) * radius);
        float wave = sin(dot(q, along) * frequency + time + angle);
        q += normalize(cross(along, vec3(0.36, 0.48, 0.8))) * wave * 0.7 / frequency;
        frequency *= 1.4;
    }
    return q;
}

// A surface that folds forever. About -1.5 to 1.5
float gyroid(vec3 p) {
    return dot(sin(p), cos(p.yzx));
}

// Layers of gyroids: soft 3D noise for very little work. From 0 to 1
float gyroidNoise3(vec3 p, int octaves) {
    vec3 q = p;
    float sum = 0.0;
    float total = 0.0;
    float amplitude = 0.5;
    for (int i = 0; i < octaves; i++) {
        sum += amplitude * gyroid(q);
        total += amplitude;
        amplitude *= 0.5;
        q = vec3(1.6 * q.x - 1.2 * q.z, 2.0 * q.y, 1.2 * q.x + 1.6 * q.z) + 3.7;
    }
    return clamp(0.5 + sum / total / 3.0, 0.0, 1.0);
}

// Which way things float: around the hills of the noise, never piling up
vec2 curlNoise2(vec2 p) {
    float e = 0.01;
    float x = valueNoise2(p + vec2(e, 0.0)) - valueNoise2(p - vec2(e, 0.0));
    float y = valueNoise2(p + vec2(0.0, e)) - valueNoise2(p - vec2(0.0, e));
    return vec2(y, -x) / (2.0 * e);
}
