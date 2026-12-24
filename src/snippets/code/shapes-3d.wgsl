// Distance to a sphere
fn sdSphere(p : vec3f, radius : f32) -> f32 {
    return length(p) - radius;
}

// Distance to a box. The size goes from its center to its faces
fn sdBox3(p : vec3f, size : vec3f) -> f32 {
    let d = abs(p) - size;
    return length(max(d, vec3f(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}

// Distance to a box with round edges
fn sdRoundBox3(p : vec3f, size : vec3f, edge : f32) -> f32 {
    return sdBox3(p, size - edge) - edge;
}

// Distance to a torus: the radius of the ring, and the radius of the tube
fn sdTorus(p : vec3f, radius : f32, tube : f32) -> f32 {
    return length(vec2f(length(p.xz) - radius, p.y)) - tube;
}

// Distance to a thick line with round ends
fn sdCapsule3(p : vec3f, a : vec3f, b : vec3f, radius : f32) -> f32 {
    let ab = b - a;
    return length(p - a - ab * clamp(dot(p - a, ab) / dot(ab, ab), 0.0, 1.0)) - radius;
}

// Distance to a vertical cylinder
fn sdCylinder(p : vec3f, radius : f32, height : f32) -> f32 {
    let d = abs(vec2f(length(p.xz), p.y)) - vec2f(radius, height * 0.5);
    return min(max(d.x, d.y), 0.0) + length(max(d, vec2f(0.0)));
}

// Distance to a cone that points up
fn sdCone(p : vec3f, radius : f32, height : f32) -> f32 {
    let q = vec2f(radius, -height);
    let w = vec2f(length(p.xz), p.y - height * 0.5);
    let a = w - q * clamp(dot(w, q) / dot(q, q), 0.0, 1.0);
    let b = w - q * vec2f(clamp(w.x / q.x, 0.0, 1.0), 1.0);
    let d = min(dot(a, a), dot(b, b));
    let side = max(w.y * q.x - w.x * q.y, q.y - w.y);
    return sqrt(d) * sign(side);
}

// Distance to an endless plane. The normal has a length of 1
fn sdPlane(p : vec3f, normal : vec3f, height : f32) -> f32 {
    return dot(p, normal) - height;
}

// Distance to two spheres of different sizes, and everything between them
fn sdRoundCone(p : vec3f, bottom : f32, top : f32, height : f32) -> f32 {
    let b = (bottom - top) / height;
    let a = sqrt(1.0 - b * b);
    let q = vec2f(length(p.xz), p.y);
    let k = dot(q, vec2f(-b, a));
    if (k < 0.0) {
        return length(q) - bottom;
    }
    if (k > a * height) {
        return length(q - vec2f(0.0, height)) - top;
    }
    return dot(q, vec2f(a, b)) - bottom;
}

// Distance to a prism of six sides that lies along z
fn sdHexagonPrism(p : vec3f, radius : f32, depth : f32) -> f32 {
    let k = vec2f(-0.866025404, 0.5);
    var q = abs(p.xy);
    q -= 2.0 * min(dot(k, q), 0.0) * k;
    let side = q - vec2f(clamp(q.x, -0.577350269 * radius, 0.577350269 * radius), radius);
    let d = vec2f(length(side) * sign(q.y - radius), abs(p.z) - depth * 0.5);
    return min(max(d.x, d.y), 0.0) + length(max(d, vec2f(0.0)));
}

// Distance to two pyramids, one on top of the other
fn sdOctahedron(p : vec3f, size : f32) -> f32 {
    let a = abs(p);
    let m = a.x + a.y + a.z - size;
    var q = a;
    if (3.0 * a.x < m) {
        q = a;
    } else if (3.0 * a.y < m) {
        q = a.yzx;
    } else if (3.0 * a.z < m) {
        q = a.zxy;
    } else {
        return m * 0.577350269;
    }
    let k = clamp(0.5 * (q.z - q.y + size), 0.0, size);
    return length(vec3f(q.x, q.y - size + k, q.z - k));
}

// Both shapes
fn opUnion(a : f32, b : f32) -> f32 { return min(a, b); }

// Only where both shapes are
fn opIntersect(a : f32, b : f32) -> f32 { return max(a, b); }

// The first shape without the second one
fn opSubtract(a : f32, b : f32) -> f32 { return max(a, -b); }

// Both shapes, melted together where they touch. By Inigo Quilez
fn opSmoothUnion(a : f32, b : f32, k : f32) -> f32 {
    let h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * k * 0.25;
}

// Only where both shapes are, with a round edge
fn opSmoothIntersect(a : f32, b : f32, k : f32) -> f32 {
    return -opSmoothUnion(-a, -b, k);
}

// The first shape without the second one, with a round edge
fn opSmoothSubtract(a : f32, b : f32, k : f32) -> f32 {
    return -opSmoothUnion(-a, b, k);
}

// Any shape turned into its shell
fn opShell(d : f32, thickness : f32) -> f32 {
    return abs(d) - thickness * 0.5;
}

// A 2D shape with some depth: opExtrude(sdStar(p.xy, 1.0, 0.5), p.z, 0.2)
fn opExtrude(d : f32, z : f32, depth : f32) -> f32 {
    let w = vec2f(d, abs(z) - depth * 0.5);
    return min(max(w.x, w.y), 0.0) + length(max(w, vec2f(0.0)));
}
