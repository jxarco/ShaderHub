// Scrambles the bits of a number
fn mixBits(value : u32) -> u32 {
    var x = value + 0x9e3779b9u;
    x = (x ^ (x >> 16u)) * 0x21f0aaadu;
    x = (x ^ (x >> 15u)) * 0xd35a2d97u;
    return x ^ (x >> 15u);
}

// The bits of a number. 0.0 and -0.0 are the same one
fn bitsOf(value : f32) -> u32 {
    return select(bitcast<u32>(value), 0u, value == 0.0);
}

// Bits as a number from 0 to 1
fn bitsToUnit(bits : u32) -> f32 {
    return f32(bits >> 8u) / 16777216.0;
}

// A random number from 0 to 1 for each number
fn random1(p : f32) -> f32 {
    return bitsToUnit(mixBits(bitsOf(p)));
}

// A random number from 0 to 1 for each 2D point
fn random2(p : vec2f) -> f32 {
    return bitsToUnit(mixBits(bitsOf(p.x) ^ mixBits(bitsOf(p.y))));
}

// A random number from 0 to 1 for each 3D point
fn random3(p : vec3f) -> f32 {
    return bitsToUnit(mixBits(bitsOf(p.x) ^ mixBits(bitsOf(p.y) ^ mixBits(bitsOf(p.z)))));
}

// Two random numbers from 0 to 1 for each 2D point
fn randomVec2(p : vec2f) -> vec2f {
    let x = mixBits(bitsOf(p.x) ^ mixBits(bitsOf(p.y)));
    let y = mixBits(x);
    return vec2f(bitsToUnit(x), bitsToUnit(y));
}

// Three random numbers from 0 to 1 for each 3D point
fn randomVec3(p : vec3f) -> vec3f {
    let x = mixBits(bitsOf(p.x) ^ mixBits(bitsOf(p.y) ^ mixBits(bitsOf(p.z))));
    let y = mixBits(x);
    let z = mixBits(y);
    return vec3f(bitsToUnit(x), bitsToUnit(y), bitsToUnit(z));
}

// Random values on a grid, with smooth steps between them. From 0 to 1
fn valueNoise2(p : vec2f) -> f32 {
    let cell = floor(p);
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let bottom = mix(random2(cell), random2(cell + vec2f(1.0, 0.0)), u.x);
    let top = mix(random2(cell + vec2f(0.0, 1.0)), random2(cell + vec2f(1.0, 1.0)), u.x);
    return mix(bottom, top, u.y);
}

// Value noise in 3D. Use the time as z to animate it. From 0 to 1
fn valueNoise3(p : vec3f) -> f32 {
    let cell = floor(p);
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let a = mix(random3(cell), random3(cell + vec3f(1.0, 0.0, 0.0)), u.x);
    let b = mix(random3(cell + vec3f(0.0, 1.0, 0.0)), random3(cell + vec3f(1.0, 1.0, 0.0)), u.x);
    let c = mix(random3(cell + vec3f(0.0, 0.0, 1.0)), random3(cell + vec3f(1.0, 0.0, 1.0)), u.x);
    let d = mix(random3(cell + vec3f(0.0, 1.0, 1.0)), random3(cell + vec3f(1.0, 1.0, 1.0)), u.x);
    return mix(mix(a, b, u.y), mix(c, d, u.y), u.z);
}

// How much a corner of the grid pushes a 2D point
fn cornerSlope2(cell : vec2f, offset : vec2f) -> f32 {
    let angle = random2(cell) * 6.28318531;
    return dot(vec2f(cos(angle), sin(angle)), offset);
}

// Random slopes on a grid: rounder than value noise. From -1 to 1
fn gradientNoise2(p : vec2f) -> f32 {
    let cell = floor(p);
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let x = vec2f(1.0, 0.0);
    let y = vec2f(0.0, 1.0);
    let bottom = mix(cornerSlope2(cell, f), cornerSlope2(cell + x, f - x), u.x);
    let top = mix(cornerSlope2(cell + y, f - y), cornerSlope2(cell + x + y, f - x - y), u.x);
    return mix(bottom, top, u.y) * 1.414;
}

// How much a corner of the grid pushes a 3D point
fn cornerSlope3(cell : vec3f, offset : vec3f) -> f32 {
    return dot(normalize(randomVec3(cell) * 2.0 - 0.999), offset);
}

// Gradient noise in 3D. Use the time as z to animate it. From -1 to 1
fn gradientNoise3(p : vec3f) -> f32 {
    let cell = floor(p);
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let x = vec3f(1.0, 0.0, 0.0);
    let y = vec3f(0.0, 1.0, 0.0);
    let z = vec3f(0.0, 0.0, 1.0);
    let a = mix(cornerSlope3(cell, f), cornerSlope3(cell + x, f - x), u.x);
    let b = mix(cornerSlope3(cell + y, f - y), cornerSlope3(cell + x + y, f - x - y), u.x);
    let c = mix(cornerSlope3(cell + z, f - z), cornerSlope3(cell + x + z, f - x - z), u.x);
    let d = mix(cornerSlope3(cell + y + z, f - y - z), cornerSlope3(cell + x + y + z, f - x - y - z), u.x);
    return mix(mix(a, b, u.y), mix(c, d, u.y), u.z) * 1.3;
}

// Shuffles three numbers from 0 to 288. From webgl-noise
fn permute3(v : vec3f) -> vec3f {
    let x = (v * 34.0 + 1.0) * v;
    return x - floor(x / 289.0) * 289.0;
}

// Gradient noise on triangles, with no grid to be seen. From -1 to 1
// webgl-noise, (C) 2011 Ashima Arts and Stefan Gustavson, MIT License
fn simplexNoise2(p : vec2f) -> f32 {
    let corner = floor(p + dot(p, vec2f(0.366025404)));
    let x0 = p - corner + dot(corner, vec2f(0.211324865));
    let middle = select(vec2f(0.0, 1.0), vec2f(1.0, 0.0), x0.x > x0.y);
    let x1 = x0 - middle + 0.211324865;
    let x2 = x0 - 0.577350269;

    let i = corner - floor(corner / 289.0) * 289.0;
    let hash = permute3(permute3(i.y + vec3f(0.0, middle.y, 1.0)) + i.x + vec3f(0.0, middle.x, 1.0));
    let gx = 2.0 * fract(hash * 0.024390244) - 1.0;
    let gy = abs(gx) - 0.5;
    let a = gx - floor(gx + 0.5);

    let m = max(0.5 - vec3f(dot(x0, x0), dot(x1, x1), dot(x2, x2)), vec3f(0.0));
    let weight = m * m * m * m * (1.792842914 - 0.853734721 * (a * a + gy * gy));
    let slope = vec3f(a.x * x0.x + gy.x * x0.y, a.y * x1.x + gy.y * x1.y, a.z * x2.x + gy.z * x2.y);
    return 130.0 * dot(weight, slope);
}

// Shuffles four numbers from 0 to 288. From webgl-noise
fn permute4(v : vec4f) -> vec4f {
    let x = (v * 34.0 + 1.0) * v;
    return x - floor(x / 289.0) * 289.0;
}

// Simplex noise in 3D. Use the time as z to animate it. From -1 to 1
// webgl-noise, (C) 2011 Ashima Arts and Stefan Gustavson, MIT License
fn simplexNoise3(p : vec3f) -> f32 {
    let corner = floor(p + dot(p, vec3f(0.333333333)));
    let x0 = p - corner + dot(corner, vec3f(0.166666667));
    let g = step(x0.yzx, x0.xyz);
    let l = 1.0 - g;
    let i1 = min(g.xyz, l.zxy);
    let i2 = max(g.xyz, l.zxy);
    let x1 = x0 - i1 + 0.166666667;
    let x2 = x0 - i2 + 0.333333333;
    let x3 = x0 - 0.5;

    let i = corner - floor(corner / 289.0) * 289.0;
    let hashZ = permute4(i.z + vec4f(0.0, i1.z, i2.z, 1.0));
    let hashY = permute4(hashZ + i.y + vec4f(0.0, i1.y, i2.y, 1.0));
    let hash = permute4(hashY + i.x + vec4f(0.0, i1.x, i2.x, 1.0));

    // The slopes are points of a 7 by 7 grid, folded over an octahedron
    let j = hash - 49.0 * floor(hash / 49.0);
    let gx = floor(j / 7.0);
    let x = gx * 0.285714286 - 0.928571429;
    let y = (j - 7.0 * gx) * 0.285714286 - 0.928571429;
    let h = 1.0 - abs(x) - abs(y);
    let fold = -step(h, vec4f(0.0));
    let ax = x + (floor(x) * 2.0 + 1.0) * fold;
    let ay = y + (floor(y) * 2.0 + 1.0) * fold;
    let scale = 1.792842914 - 0.853734721 * (ax * ax + ay * ay + h * h);

    let m = max(0.5 - vec4f(dot(x0, x0), dot(x1, x1), dot(x2, x2), dot(x3, x3)), vec4f(0.0));
    let slope = vec4f(dot(vec3f(ax.x, ay.x, h.x), x0), dot(vec3f(ax.y, ay.y, h.y), x1), dot(vec3f(ax.z, ay.z, h.z), x2), dot(vec3f(ax.w, ay.w, h.w), x3));
    return 105.0 * dot(m * m * m * m, slope * scale);
}

// Layers of noise, each one smaller and weaker. From 0 to 1
fn fbm2(p : vec2f, octaves : i32) -> f32 {
    var q = p;
    var sum = 0.0;
    var total = 0.0;
    var amplitude = 0.5;
    for (var i = 0; i < octaves; i++) {
        sum += amplitude * valueNoise2(q);
        total += amplitude;
        amplitude *= 0.5;
        // Twice as small, and turned so the grids do not line up
        q = vec2f(1.6 * q.x - 1.2 * q.y, 1.2 * q.x + 1.6 * q.y) + 17.3;
    }
    return sum / total;
}

// Layers of noise in 3D. Use the time as z to animate it. From 0 to 1
fn fbm3(p : vec3f, octaves : i32) -> f32 {
    var q = p;
    var sum = 0.0;
    var total = 0.0;
    var amplitude = 0.5;
    for (var i = 0; i < octaves; i++) {
        sum += amplitude * valueNoise3(q);
        total += amplitude;
        amplitude *= 0.5;
        q = vec3f(1.6 * q.x - 1.2 * q.y, 1.2 * q.x + 1.6 * q.y, 2.0 * q.z) + 17.3;
    }
    return sum / total;
}

// Noise bent by more noise, like marble or smoke. From 0 to 1
fn warpedNoise2(p : vec2f, strength : f32) -> f32 {
    let bend = vec2f(fbm2(p, 4), fbm2(p + vec2f(5.2, 1.3), 4)) - 0.5;
    return fbm2(p + bend * strength, 5);
}

// Cells around random points: distance to the closest one, to the second one, and a random number for the cell
fn voronoi2(p : vec2f) -> vec3f {
    let cell = floor(p);
    var result = vec3f(8.0, 8.0, 0.0);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let neighbor = cell + vec2f(f32(x), f32(y));
            let d = distance(p, neighbor + randomVec2(neighbor));
            if (d < result.x) {
                result = vec3f(d, result.x, random2(neighbor + 0.5));
            } else if (d < result.y) {
                result.y = d;
            }
        }
    }
    return result;
}

// Cells around random points in 3D, with the same three values
fn voronoi3(p : vec3f) -> vec3f {
    let cell = floor(p);
    var result = vec3f(8.0, 8.0, 0.0);
    for (var z = -1; z <= 1; z++) {
        for (var y = -1; y <= 1; y++) {
            for (var x = -1; x <= 1; x++) {
                let neighbor = cell + vec3f(f32(x), f32(y), f32(z));
                let d = distance(p, neighbor + randomVec3(neighbor));
                if (d < result.x) {
                    result = vec3f(d, result.x, random3(neighbor + 0.5));
                } else if (d < result.y) {
                    result.y = d;
                }
            }
        }
    }
    return result;
}

// Distance to the border between two cells, to draw lines of the same width
fn voronoiBorder2(p : vec2f) -> f32 {
    let cell = floor(p);
    var closest = vec2f(8.0);
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let neighbor = cell + vec2f(f32(x), f32(y));
            let to = neighbor + randomVec2(neighbor) - p;
            if (dot(to, to) < dot(closest, closest)) {
                closest = to;
            }
        }
    }
    var border = 8.0;
    let home = floor(p + closest);
    for (var y = -2; y <= 2; y++) {
        for (var x = -2; x <= 2; x++) {
            let neighbor = home + vec2f(f32(x), f32(y));
            let to = neighbor + randomVec2(neighbor) - p;
            let between = to - closest;
            if (dot(between, between) > 0.00001) {
                border = min(border, dot(0.5 * (closest + to), normalize(between)));
            }
        }
    }
    return border;
}

// Moves the points as if they were in a fluid. Use the result to draw anything
fn turbulence2(p : vec2f, time : f32) -> vec2f {
    var q = p;
    var frequency = 1.0;
    for (var i = 0; i < 9; i++) {
        // Every wave goes in another direction, and pushes sideways
        let angle = f32(i) * 2.39996323;
        let along = vec2f(cos(angle), sin(angle));
        let wave = sin(dot(q, along) * frequency + time + angle);
        q += vec2f(-along.y, along.x) * wave * 0.7 / frequency;
        frequency *= 1.4;
    }
    return q;
}

// Moves the points in 3D as if they were in a fluid
fn turbulence3(p : vec3f, time : f32) -> vec3f {
    var q = p;
    var frequency = 1.0;
    for (var i = 0; i < 9; i++) {
        let angle = f32(i) * 2.39996323;
        let height = 1.0 - (f32(i) + 0.5) / 4.5;
        let radius = sqrt(1.0 - height * height);
        let along = vec3f(cos(angle) * radius, height, sin(angle) * radius);
        let wave = sin(dot(q, along) * frequency + time + angle);
        q += normalize(cross(along, vec3f(0.36, 0.48, 0.8))) * wave * 0.7 / frequency;
        frequency *= 1.4;
    }
    return q;
}

// A surface that folds forever. About -1.5 to 1.5
fn gyroid(p : vec3f) -> f32 {
    return dot(sin(p), cos(p.yzx));
}

// Layers of gyroids: soft 3D noise for very little work. From 0 to 1
fn gyroidNoise3(p : vec3f, octaves : i32) -> f32 {
    var q = p;
    var sum = 0.0;
    var total = 0.0;
    var amplitude = 0.5;
    for (var i = 0; i < octaves; i++) {
        sum += amplitude * gyroid(q);
        total += amplitude;
        amplitude *= 0.5;
        q = vec3f(1.6 * q.x - 1.2 * q.z, 2.0 * q.y, 1.2 * q.x + 1.6 * q.z) + 3.7;
    }
    return clamp(0.5 + sum / total / 3.0, 0.0, 1.0);
}

// Which way things float: around the hills of the noise, never piling up
fn curlNoise2(p : vec2f) -> vec2f {
    let e = 0.01;
    let x = valueNoise2(p + vec2f(e, 0.0)) - valueNoise2(p - vec2f(e, 0.0));
    let y = valueNoise2(p + vec2f(0.0, e)) - valueNoise2(p - vec2f(0.0, e));
    return vec2f(y, -x) / (2.0 * e);
}
