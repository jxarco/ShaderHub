// Where a ray goes through the canvas. The coordinates come from uvFit, and zoom 1 is a wide view
vec3 rayDirection(vec2 uv, vec3 eye, vec3 lookAt, float zoom) {
    vec3 forward = normalize(lookAt - eye);
    vec3 right = normalize(cross(forward, vec3(0.0, 1.0, 0.0)));
    vec3 up = cross(right, forward);
    return normalize(forward * zoom + right * uv.x + up * uv.y);
}

// Your scene: the distance from a point to the closest thing. Change it
float map(vec3 p) {
    return length(p) - 1.0;
}

// How far a ray goes until it touches the scene in map, or -1 when it never does
float rayMarch(vec3 origin, vec3 direction) {
    float t = 0.0;
    for (int i = 0; i < 128; i++) {
        float d = map(origin + direction * t);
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
vec3 mapNormal(vec3 p) {
    vec2 e = vec2(0.0005, -0.0005);
    return normalize(e.xyy * map(p + e.xyy) + e.yyx * map(p + e.yyx) + e.yxy * map(p + e.yxy) + e.xxx * map(p + e.xxx));
}

// How much light reaches a point of the scene in map: 0 is shadow. The lower the sharpness, the wider the edges
float softShadow(vec3 p, vec3 light, float sharpness) {
    float result = 1.0;
    float t = 0.02;
    for (int i = 0; i < 48; i++) {
        float d = map(p + light * t);
        result = min(result, sharpness * d / t);
        t += clamp(d, 0.02, 0.4);
        if (result < 0.004 || t > 12.0) {
            break;
        }
    }
    return clamp(result, 0.0, 1.0);
}

// How open the scene in map is around a point: dark in the corners
float ambientOcclusion(vec3 p, vec3 normal) {
    float hidden = 0.0;
    float weight = 1.0;
    for (int i = 1; i <= 5; i++) {
        float height = 0.05 * float(i);
        hidden += (height - map(p + normal * height)) * weight;
        weight *= 0.8;
    }
    return clamp(1.0 - 1.8 * hidden, 0.0, 1.0);
}

// How far a ray goes until it hits a sphere, or -1
float raySphere(vec3 origin, vec3 direction, vec3 center, float radius) {
    vec3 oc = origin - center;
    float b = dot(oc, direction);
    float h = b * b - dot(oc, oc) + radius * radius;
    if (h < 0.0) {
        return -1.0;
    }
    float near = -b - sqrt(h);
    float far = -b + sqrt(h);
    // From inside, the far side is the first one
    return near > 0.0 ? near : max(far, -1.0);
}

// How far a ray goes until it hits an endless plane, or -1
float rayPlane(vec3 origin, vec3 direction, vec3 normal, float height) {
    float slope = dot(direction, normal);
    if (abs(slope) < 0.00001) {
        return -1.0;
    }
    float t = (height - dot(origin, normal)) / slope;
    return t > 0.0 ? t : -1.0;
}

// Where a ray enters and leaves a box, or -1 twice. The size goes from its center to its faces
vec2 rayBox(vec3 origin, vec3 direction, vec3 center, vec3 size) {
    vec3 a = (center - size - origin) / direction;
    vec3 b = (center + size - origin) / direction;
    vec3 low = min(a, b);
    vec3 high = max(a, b);
    float near = max(low.x, max(low.y, low.z));
    float far = min(high.x, min(high.y, high.z));
    if (near > far || far < 0.0) {
        return vec2(-1.0);
    }
    return vec2(max(near, 0.0), far);
}

// How far a ray goes until it hits a triangle, and where in the triangle: the weights of b and c. Or -1
vec3 rayTriangle(vec3 origin, vec3 direction, vec3 a, vec3 b, vec3 c) {
    vec3 ab = b - a;
    vec3 ac = c - a;
    vec3 normal = cross(ab, ac);
    vec3 q = cross(origin - a, direction);
    float area = -dot(direction, normal);
    float u = dot(ac, q) / area;
    float v = -dot(ab, q) / area;
    float t = dot(origin - a, normal) / area;
    if (abs(area) < 0.0000001 || u < 0.0 || v < 0.0 || u + v > 1.0 || t < 0.0) {
        return vec3(-1.0);
    }
    return vec3(t, u, v);
}

// Bright where the surface turns away from you. The view goes from the surface to the eye
float fresnel(vec3 normal, vec3 view, float power) {
    return pow(1.0 - clamp(dot(normal, view), 0.0, 1.0), power);
}

// The bright spot of a light on a shiny surface. By Blinn and Phong
float specular(vec3 normal, vec3 view, vec3 light, float shininess) {
    return pow(max(dot(normal, normalize(light + view)), 0.0), shininess) * step(0.0, dot(normal, light));
}

// Light that wraps around the surface, soft like skin or wax
float softLight(vec3 normal, vec3 light) {
    float wrapped = dot(normal, light) * 0.5 + 0.5;
    return wrapped * wrapped;
}
