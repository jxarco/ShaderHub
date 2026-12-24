// Centers the coordinates: the short side of the canvas goes from -0.5 to 0.5
vec2 uvFit(vec2 fragCoord, vec2 resolution) {
    return (fragCoord - 0.5 * resolution) / min(resolution.x, resolution.y);
}

// Centers the coordinates: the long side of the canvas goes from -0.5 to 0.5
vec2 uvFill(vec2 fragCoord, vec2 resolution) {
    return (fragCoord - 0.5 * resolution) / max(resolution.x, resolution.y);
}

// Like uvFit, with the origin anywhere: (0.5, 0.0) is the middle of the bottom
vec2 uvFrom(vec2 fragCoord, vec2 resolution, vec2 origin) {
    return (fragCoord - origin * resolution) / min(resolution.x, resolution.y);
}

// From 0 to 1 over a picture that covers the canvas without stretching. The ratio is its width by its height
vec2 uvCover(vec2 fragUV, vec2 resolution, float ratio) {
    float canvas = resolution.x / resolution.y;
    vec2 scale = canvas > ratio ? vec2(1.0, ratio / canvas) : vec2(canvas / ratio, 1.0);
    return (fragUV - 0.5) * scale + 0.5;
}

// Turns a 2D point by an angle: rotate2(angle) * p
mat2 rotate2(float angle) {
    float c = cos(angle);
    float s = sin(angle);
    return mat2(c, s, -s, c);
}

// Turns a 3D point around an axis with a length of 1
vec3 rotateAxis(vec3 p, vec3 axis, float angle) {
    return mix(axis * dot(axis, p), p, cos(angle)) + cross(axis, p) * sin(angle);
}

// Turns a 3D point around x, then y, then z
vec3 rotateEuler(vec3 p, vec3 angles) {
    vec3 a = rotateAxis(p, vec3(1.0, 0.0, 0.0), angles.x);
    vec3 b = rotateAxis(a, vec3(0.0, 1.0, 0.0), angles.y);
    return rotateAxis(b, vec3(0.0, 0.0, 1.0), angles.z);
}

// A quaternion that turns around an axis with a length of 1
vec4 quatFromAxis(vec3 axis, float angle) {
    return vec4(axis * sin(angle * 0.5), cos(angle * 0.5));
}

// The turn b, and then the turn a
vec4 quatMultiply(vec4 a, vec4 b) {
    return vec4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

// Turns a 3D point by a quaternion
vec3 quatRotate(vec4 q, vec3 p) {
    return p + 2.0 * cross(q.xyz, cross(q.xyz, p) + q.w * p);
}

// From one turn to another, at a steady speed
vec4 quatSlerp(vec4 a, vec4 b, float t) {
    float cosine = dot(a, b);
    // The short way around
    vec4 end = cosine < 0.0 ? -b : b;
    float angle = acos(min(abs(cosine), 1.0));
    if (angle < 0.001) {
        return normalize(mix(a, end, t));
    }
    return (a * sin(angle * (1.0 - t)) + end * sin(angle * t)) / sin(angle);
}

// A quaternion as a matrix
mat3 quatToMatrix(vec4 q) {
    return mat3(quatRotate(q, vec3(1.0, 0.0, 0.0)), quatRotate(q, vec3(0.0, 1.0, 0.0)), quatRotate(q, vec3(0.0, 0.0, 1.0)));
}

// A point as its distance to the center and its angle
vec2 toPolar(vec2 p) {
    return vec2(length(p), atan(p.y, p.x));
}

// A distance and an angle back to a point
vec2 fromPolar(vec2 polar) {
    return polar.x * vec2(cos(polar.y), sin(polar.y));
}

// A 3D point as its distance to the center, its angle around y, and its angle from the top
vec3 toSpherical(vec3 p) {
    float radius = length(p);
    return vec3(radius, atan(p.z, p.x), acos(clamp(p.y / max(radius, 0.00001), -1.0, 1.0)));
}

// A distance and two angles back to a 3D point
vec3 fromSpherical(vec3 spherical) {
    float side = sin(spherical.z);
    return spherical.x * vec3(side * cos(spherical.y), cos(spherical.z), side * sin(spherical.y));
}

// Repeats space in tiles, with the center of each one at 0
vec2 repeat2(vec2 p, vec2 size) {
    return p - size * round(p / size);
}

// Repeats space in tiles, and every other one is a reflection
vec2 mirror2(vec2 p, vec2 size) {
    vec2 tile = round(p / size);
    vec2 odd = abs(tile - 2.0 * floor(tile * 0.5));
    return (p - size * tile) * (1.0 - 2.0 * odd);
}

// Repeats a slice around the center, which points to the right
vec2 repeatAngle(vec2 p, float count) {
    float slice = 6.28318531 / count;
    float angle = atan(p.y, p.x);
    float turn = angle - slice * round(angle / slice);
    return length(p) * vec2(cos(turn), sin(turn));
}

// Like repeatAngle, but each slice reflects the next one
vec2 kaleidoscope(vec2 p, float count) {
    vec2 q = repeatAngle(p, count);
    return vec2(q.x, abs(q.y));
}

// Tiles of hexagons: the point from the center of its tile in xy, and the center in zw
vec4 hexagonGrid(vec2 p) {
    vec2 size = vec2(1.0, 1.73205081);
    vec2 a = size * round(p / size);
    vec2 b = size * (round(p / size - 0.5) + 0.5);
    vec2 center = distance(p, a) < distance(p, b) ? a : b;
    return vec4(p - center, center);
}
