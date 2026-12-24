// Centers the coordinates: the short side of the canvas goes from -0.5 to 0.5
fn uvFit(fragCoord : vec2f, resolution : vec2f) -> vec2f {
    return (fragCoord - 0.5 * resolution) / min(resolution.x, resolution.y);
}

// Centers the coordinates: the long side of the canvas goes from -0.5 to 0.5
fn uvFill(fragCoord : vec2f, resolution : vec2f) -> vec2f {
    return (fragCoord - 0.5 * resolution) / max(resolution.x, resolution.y);
}

// Like uvFit, with the origin anywhere: (0.5, 0.0) is the middle of the bottom
fn uvFrom(fragCoord : vec2f, resolution : vec2f, origin : vec2f) -> vec2f {
    return (fragCoord - origin * resolution) / min(resolution.x, resolution.y);
}

// From 0 to 1 over a picture that covers the canvas without stretching. The ratio is its width by its height
fn uvCover(fragUV : vec2f, resolution : vec2f, ratio : f32) -> vec2f {
    let canvas = resolution.x / resolution.y;
    let scale = select(vec2f(canvas / ratio, 1.0), vec2f(1.0, ratio / canvas), canvas > ratio);
    return (fragUV - 0.5) * scale + 0.5;
}

// Turns a 2D point by an angle: rotate2(angle) * p
fn rotate2(angle : f32) -> mat2x2f {
    let c = cos(angle);
    let s = sin(angle);
    return mat2x2f(c, s, -s, c);
}

// Turns a 3D point around an axis with a length of 1
fn rotateAxis(p : vec3f, axis : vec3f, angle : f32) -> vec3f {
    return mix(axis * dot(axis, p), p, cos(angle)) + cross(axis, p) * sin(angle);
}

// Turns a 3D point around x, then y, then z
fn rotateEuler(p : vec3f, angles : vec3f) -> vec3f {
    let a = rotateAxis(p, vec3f(1.0, 0.0, 0.0), angles.x);
    let b = rotateAxis(a, vec3f(0.0, 1.0, 0.0), angles.y);
    return rotateAxis(b, vec3f(0.0, 0.0, 1.0), angles.z);
}

// A quaternion that turns around an axis with a length of 1
fn quatFromAxis(axis : vec3f, angle : f32) -> vec4f {
    return vec4f(axis * sin(angle * 0.5), cos(angle * 0.5));
}

// The turn b, and then the turn a
fn quatMultiply(a : vec4f, b : vec4f) -> vec4f {
    return vec4f(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

// Turns a 3D point by a quaternion
fn quatRotate(q : vec4f, p : vec3f) -> vec3f {
    return p + 2.0 * cross(q.xyz, cross(q.xyz, p) + q.w * p);
}

// From one turn to another, at a steady speed
fn quatSlerp(a : vec4f, b : vec4f, t : f32) -> vec4f {
    let cosine = dot(a, b);
    // The short way around
    let end = select(b, -b, cosine < 0.0);
    let angle = acos(min(abs(cosine), 1.0));
    if (angle < 0.001) {
        return normalize(mix(a, end, t));
    }
    return (a * sin(angle * (1.0 - t)) + end * sin(angle * t)) / sin(angle);
}

// A quaternion as a matrix
fn quatToMatrix(q : vec4f) -> mat3x3f {
    return mat3x3f(quatRotate(q, vec3f(1.0, 0.0, 0.0)), quatRotate(q, vec3f(0.0, 1.0, 0.0)), quatRotate(q, vec3f(0.0, 0.0, 1.0)));
}

// A point as its distance to the center and its angle
fn toPolar(p : vec2f) -> vec2f {
    return vec2f(length(p), atan2(p.y, p.x));
}

// A distance and an angle back to a point
fn fromPolar(polar : vec2f) -> vec2f {
    return polar.x * vec2f(cos(polar.y), sin(polar.y));
}

// A 3D point as its distance to the center, its angle around y, and its angle from the top
fn toSpherical(p : vec3f) -> vec3f {
    let radius = length(p);
    return vec3f(radius, atan2(p.z, p.x), acos(clamp(p.y / max(radius, 0.00001), -1.0, 1.0)));
}

// A distance and two angles back to a 3D point
fn fromSpherical(spherical : vec3f) -> vec3f {
    let side = sin(spherical.z);
    return spherical.x * vec3f(side * cos(spherical.y), cos(spherical.z), side * sin(spherical.y));
}

// Repeats space in tiles, with the center of each one at 0
fn repeat2(p : vec2f, size : vec2f) -> vec2f {
    return p - size * round(p / size);
}

// Repeats space in tiles, and every other one is a reflection
fn mirror2(p : vec2f, size : vec2f) -> vec2f {
    let tile = round(p / size);
    let odd = abs(tile - 2.0 * floor(tile * 0.5));
    return (p - size * tile) * (1.0 - 2.0 * odd);
}

// Repeats a slice around the center, which points to the right
fn repeatAngle(p : vec2f, count : f32) -> vec2f {
    let slice = 6.28318531 / count;
    let angle = atan2(p.y, p.x);
    let turn = angle - slice * round(angle / slice);
    return length(p) * vec2f(cos(turn), sin(turn));
}

// Like repeatAngle, but each slice reflects the next one
fn kaleidoscope(p : vec2f, count : f32) -> vec2f {
    let q = repeatAngle(p, count);
    return vec2f(q.x, abs(q.y));
}

// Tiles of hexagons: the point from the center of its tile in xy, and the center in zw
fn hexagonGrid(p : vec2f) -> vec4f {
    let size = vec2f(1.0, 1.73205081);
    let a = size * round(p / size);
    let b = size * (round(p / size - 0.5) + 0.5);
    let center = select(b, a, distance(p, a) < distance(p, b));
    return vec4f(p - center, center);
}
