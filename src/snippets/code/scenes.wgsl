// Where a ray goes through the canvas. The coordinates come from uvFit, and zoom 1 is a wide view
fn rayDirection(uv : vec2f, eye : vec3f, lookAt : vec3f, zoom : f32) -> vec3f {
    let forward = normalize(lookAt - eye);
    let right = normalize(cross(forward, vec3f(0.0, 1.0, 0.0)));
    let up = cross(right, forward);
    return normalize(forward * zoom + right * uv.x + up * uv.y);
}

// Your scene: the distance from a point to the closest thing. Change it
fn map(p : vec3f) -> f32 {
    return length(p) - 1.0;
}

// How far a ray goes until it touches the scene in map, or -1 when it never does
fn rayMarch(origin : vec3f, direction : vec3f) -> f32 {
    var t = 0.0;
    for (var i = 0; i < 128; i++) {
        let d = map(origin + direction * t);
        if (d < 0.0005 * t) {
            return t;
        }
        t += d;
        if (t > 60.0) {
            break;
        }
    }
    return -1.0;
}

// Which way the surface of the scene in map is facing
fn mapNormal(p : vec3f) -> vec3f {
    let e = vec2f(0.0005, -0.0005);
    return normalize(e.xyy * map(p + e.xyy) + e.yyx * map(p + e.yyx) + e.yxy * map(p + e.yxy) + e.xxx * map(p + e.xxx));
}

// How much light reaches a point of the scene in map: 0 is shadow. The lower the sharpness, the wider the edges
fn softShadow(p : vec3f, light : vec3f, sharpness : f32) -> f32 {
    var result = 1.0;
    var t = 0.02;
    for (var i = 0; i < 48; i++) {
        let d = map(p + light * t);
        result = min(result, sharpness * d / t);
        t += clamp(d, 0.02, 0.4);
        if (result < 0.004 || t > 12.0) {
            break;
        }
    }
    return clamp(result, 0.0, 1.0);
}

// How open the scene in map is around a point: dark in the corners
fn ambientOcclusion(p : vec3f, normal : vec3f) -> f32 {
    var hidden = 0.0;
    var weight = 1.0;
    for (var i = 1; i <= 5; i++) {
        let height = 0.05 * f32(i);
        hidden += (height - map(p + normal * height)) * weight;
        weight *= 0.8;
    }
    return clamp(1.0 - 1.8 * hidden, 0.0, 1.0);
}

// How far a ray goes until it hits a sphere, or -1
fn raySphere(origin : vec3f, direction : vec3f, center : vec3f, radius : f32) -> f32 {
    let oc = origin - center;
    let b = dot(oc, direction);
    let h = b * b - dot(oc, oc) + radius * radius;
    if (h < 0.0) {
        return -1.0;
    }
    let near = -b - sqrt(h);
    let far = -b + sqrt(h);
    // From inside, the far side is the first one
    return select(max(far, -1.0), near, near > 0.0);
}

// How far a ray goes until it hits an endless plane, or -1
fn rayPlane(origin : vec3f, direction : vec3f, normal : vec3f, height : f32) -> f32 {
    let slope = dot(direction, normal);
    if (abs(slope) < 0.00001) {
        return -1.0;
    }
    let t = (height - dot(origin, normal)) / slope;
    return select(-1.0, t, t > 0.0);
}

// Where a ray enters and leaves a box, or -1 twice. The size goes from its center to its faces
fn rayBox(origin : vec3f, direction : vec3f, center : vec3f, size : vec3f) -> vec2f {
    let a = (center - size - origin) / direction;
    let b = (center + size - origin) / direction;
    let low = min(a, b);
    let high = max(a, b);
    let near = max(low.x, max(low.y, low.z));
    let far = min(high.x, min(high.y, high.z));
    if (near > far || far < 0.0) {
        return vec2f(-1.0);
    }
    return vec2f(max(near, 0.0), far);
}

// How far a ray goes until it hits a triangle, and where in the triangle: the weights of b and c. Or -1
fn rayTriangle(origin : vec3f, direction : vec3f, a : vec3f, b : vec3f, c : vec3f) -> vec3f {
    let ab = b - a;
    let ac = c - a;
    let normal = cross(ab, ac);
    let q = cross(origin - a, direction);
    let area = -dot(direction, normal);
    let u = dot(ac, q) / area;
    let v = -dot(ab, q) / area;
    let t = dot(origin - a, normal) / area;
    if (abs(area) < 0.0000001 || u < 0.0 || v < 0.0 || u + v > 1.0 || t < 0.0) {
        return vec3f(-1.0);
    }
    return vec3f(t, u, v);
}

// Bright where the surface turns away from you. The view goes from the surface to the eye
fn fresnel(normal : vec3f, view : vec3f, power : f32) -> f32 {
    return pow(1.0 - clamp(dot(normal, view), 0.0, 1.0), power);
}

// The bright spot of a light on a shiny surface. By Blinn and Phong
fn specular(normal : vec3f, view : vec3f, light : vec3f, shininess : f32) -> f32 {
    return pow(max(dot(normal, normalize(light + view)), 0.0), shininess) * step(0.0, dot(normal, light));
}

// Light that wraps around the surface, soft like skin or wax
fn softLight(normal : vec3f, light : vec3f) -> f32 {
    let wrapped = dot(normal, light) * 0.5 + 0.5;
    return wrapped * wrapped;
}
