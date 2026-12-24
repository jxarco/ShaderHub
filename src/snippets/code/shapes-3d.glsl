// Distance to a sphere
float sdSphere(vec3 p, float radius) {
    return length(p) - radius;
}

// Distance to a box. The size goes from its center to its faces
float sdBox3(vec3 p, vec3 size) {
    vec3 d = abs(p) - size;
    return length(max(d, vec3(0.0))) + min(max(d.x, max(d.y, d.z)), 0.0);
}

// Distance to a box with round edges
float sdRoundBox3(vec3 p, vec3 size, float edge) {
    return sdBox3(p, size - edge) - edge;
}

// Distance to a torus: the radius of the ring, and the radius of the tube
float sdTorus(vec3 p, float radius, float tube) {
    return length(vec2(length(p.xz) - radius, p.y)) - tube;
}

// Distance to a thick line with round ends
float sdCapsule3(vec3 p, vec3 a, vec3 b, float radius) {
    vec3 ab = b - a;
    return length(p - a - ab * clamp(dot(p - a, ab) / dot(ab, ab), 0.0, 1.0)) - radius;
}

// Distance to a vertical cylinder
float sdCylinder(vec3 p, float radius, float height) {
    vec2 d = abs(vec2(length(p.xz), p.y)) - vec2(radius, height * 0.5);
    return min(max(d.x, d.y), 0.0) + length(max(d, vec2(0.0)));
}

// Distance to a cone that points up
float sdCone(vec3 p, float radius, float height) {
    vec2 q = vec2(radius, -height);
    vec2 w = vec2(length(p.xz), p.y - height * 0.5);
    vec2 a = w - q * clamp(dot(w, q) / dot(q, q), 0.0, 1.0);
    vec2 b = w - q * vec2(clamp(w.x / q.x, 0.0, 1.0), 1.0);
    float d = min(dot(a, a), dot(b, b));
    float side = max(w.y * q.x - w.x * q.y, q.y - w.y);
    return sqrt(d) * sign(side);
}

// Distance to an endless plane. The normal has a length of 1
float sdPlane(vec3 p, vec3 normal, float height) {
    return dot(p, normal) - height;
}

// Distance to two spheres of different sizes, and everything between them
float sdRoundCone(vec3 p, float bottom, float top, float height) {
    float b = (bottom - top) / height;
    float a = sqrt(1.0 - b * b);
    vec2 q = vec2(length(p.xz), p.y);
    float k = dot(q, vec2(-b, a));
    if (k < 0.0) {
        return length(q) - bottom;
    }
    if (k > a * height) {
        return length(q - vec2(0.0, height)) - top;
    }
    return dot(q, vec2(a, b)) - bottom;
}

// Distance to a prism of six sides that lies along z
float sdHexagonPrism(vec3 p, float radius, float depth) {
    vec2 k = vec2(-0.866025404, 0.5);
    vec2 q = abs(p.xy);
    q -= 2.0 * min(dot(k, q), 0.0) * k;
    vec2 side = q - vec2(clamp(q.x, -0.577350269 * radius, 0.577350269 * radius), radius);
    vec2 d = vec2(length(side) * sign(q.y - radius), abs(p.z) - depth * 0.5);
    return min(max(d.x, d.y), 0.0) + length(max(d, vec2(0.0)));
}

// Distance to two pyramids, one on top of the other
float sdOctahedron(vec3 p, float size) {
    vec3 a = abs(p);
    float m = a.x + a.y + a.z - size;
    vec3 q = a;
    if (3.0 * a.x < m) {
        q = a;
    } else if (3.0 * a.y < m) {
        q = a.yzx;
    } else if (3.0 * a.z < m) {
        q = a.zxy;
    } else {
        return m * 0.577350269;
    }
    float k = clamp(0.5 * (q.z - q.y + size), 0.0, size);
    return length(vec3(q.x, q.y - size + k, q.z - k));
}

// Both shapes
float opUnion(float a, float b) { return min(a, b); }

// Only where both shapes are
float opIntersect(float a, float b) { return max(a, b); }

// The first shape without the second one
float opSubtract(float a, float b) { return max(a, -b); }

// Both shapes, melted together where they touch. By Inigo Quilez
float opSmoothUnion(float a, float b, float k) {
    float h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * k * 0.25;
}

// Only where both shapes are, with a round edge
float opSmoothIntersect(float a, float b, float k) {
    return -opSmoothUnion(-a, -b, k);
}

// The first shape without the second one, with a round edge
float opSmoothSubtract(float a, float b, float k) {
    return -opSmoothUnion(-a, b, k);
}

// Any shape turned into its shell
float opShell(float d, float thickness) {
    return abs(d) - thickness * 0.5;
}

// A 2D shape with some depth: opExtrude(sdStar(p.xy, 1.0, 0.5), p.z, 0.2)
float opExtrude(float d, float z, float depth) {
    vec2 w = vec2(d, abs(z) - depth * 0.5);
    return min(max(w.x, w.y), 0.0) + length(max(w, vec2(0.0)));
}
