// Distance to a circle
float sdCircle(vec2 p, float radius) {
    return length(p) - radius;
}

// Distance to a rectangle. The size goes from its center to its sides
float sdBox2(vec2 p, vec2 size) {
    vec2 d = abs(p) - size;
    return length(max(d, vec2(0.0))) + min(max(d.x, d.y), 0.0);
}

// Distance to a rectangle with round corners
float sdRoundBox2(vec2 p, vec2 size, float corner) {
    return sdBox2(p, size - corner) - corner;
}

// Distance to a line between two points
float sdSegment2(vec2 p, vec2 a, vec2 b) {
    vec2 ab = b - a;
    return length(p - a - ab * clamp(dot(p - a, ab) / dot(ab, ab), 0.0, 1.0));
}

// Distance to a thick line with round ends
float sdCapsule2(vec2 p, vec2 a, vec2 b, float radius) {
    return sdSegment2(p, a, b) - radius;
}

// Distance to a triangle with equal sides
float sdTriangle(vec2 p, float radius) {
    float k = 1.73205081;
    vec2 q = vec2(abs(p.x) - radius, p.y + radius / k);
    if (q.x + k * q.y > 0.0) {
        q = 0.5 * vec2(q.x - k * q.y, -k * q.x - q.y);
    }
    q.x -= clamp(q.x, -2.0 * radius, 0.0);
    return -length(q) * sign(q.y);
}

// Distance to a ring
float sdRing(vec2 p, float radius, float thickness) {
    return abs(length(p) - radius) - thickness * 0.5;
}

// Distance to two circles that cross, like an eye. The gap goes from the center to each circle
float sdVesica(vec2 p, float radius, float gap) {
    vec2 q = abs(p);
    float b = sqrt(radius * radius - gap * gap);
    if ((q.y - b) * gap > q.x * b) {
        return length(q - vec2(0.0, b));
    }
    return length(q - vec2(-gap, 0.0)) - radius;
}

// Distance to a hexagon
float sdHexagon(vec2 p, float radius) {
    vec2 k = vec2(-0.866025404, 0.5);
    vec2 q = abs(p);
    q -= 2.0 * min(dot(k, q), 0.0) * k;
    q -= vec2(clamp(q.x, -0.577350269 * radius, 0.577350269 * radius), radius);
    return length(q) * sign(q.y);
}

// Distance to a pentagon
float sdPentagon(vec2 p, float radius) {
    vec2 k = vec2(0.809016994, 0.587785252);
    vec2 q = vec2(abs(p.x), -p.y);
    q -= 2.0 * min(dot(vec2(-k.x, k.y), q), 0.0) * vec2(-k.x, k.y);
    q -= 2.0 * min(dot(k, q), 0.0) * k;
    q -= vec2(clamp(q.x, -0.726542528 * radius, 0.726542528 * radius), radius);
    return length(q) * sign(q.y);
}

// Distance to a star with five points. The inner part goes from 0.1, sharp, to 1.0, a pentagon
float sdStar(vec2 p, float radius, float inner) {
    vec2 k = vec2(0.809016994, -0.587785252);
    vec2 q = vec2(abs(p.x), p.y);
    q -= 2.0 * max(dot(k, q), 0.0) * k;
    q -= 2.0 * max(dot(vec2(-k.x, k.y), q), 0.0) * vec2(-k.x, k.y);
    q = vec2(abs(q.x), q.y - radius);
    vec2 side = inner * vec2(-k.y, k.x) - vec2(0.0, 1.0);
    float h = clamp(dot(q, side) / dot(side, side), 0.0, radius);
    return length(q - side * h) * sign(q.y * side.x - q.x * side.y);
}

// Distance to part of a ring, open at the bottom. The angle goes from the top to each end
float sdArc(vec2 p, float angle, float radius, float thickness) {
    vec2 end = vec2(sin(angle), cos(angle));
    vec2 q = vec2(abs(p.x), p.y);
    if (end.y * q.x > end.x * q.y) {
        return length(q - end * radius) - thickness * 0.5;
    }
    return abs(length(q) - radius) - thickness * 0.5;
}

// Distance to an ellipse. Exact at the border, and close enough around it
float sdEllipse(vec2 p, vec2 size) {
    float near = length(p / size);
    float slope = length(p / (size * size));
    return near * (near - 1.0) / max(slope, 0.000001);
}

// Distance to a heart, with its point at the origin and a height of about 1.1
float sdHeart(vec2 p) {
    vec2 q = vec2(abs(p.x), p.y);
    if (q.x + q.y > 1.0) {
        return length(q - vec2(0.25, 0.75)) - 0.353553391;
    }
    float side = max(q.x + q.y, 0.0) * 0.5;
    return min(length(q - vec2(0.0, 1.0)), length(q - side)) * sign(q.x - q.y);
}

// Distance to a circle with a bite from another circle, whose center is at some distance to the right
float sdMoon(vec2 p, float radius, float bite, float gap) {
    vec2 q = vec2(p.x, abs(p.y));
    float a = (radius * radius - bite * bite + gap * gap) / (2.0 * gap);
    float b = sqrt(max(radius * radius - a * a, 0.0));
    if (gap * (q.x * b - q.y * a) > gap * gap * max(b - q.y, 0.0)) {
        return length(q - vec2(a, b));
    }
    return max(length(q) - radius, bite - length(q - vec2(gap, 0.0)));
}

// Distance to a cross
float sdCross(vec2 p, float size, float thickness) {
    vec2 q = abs(p);
    vec2 r = vec2(max(q.x, q.y), min(q.x, q.y));
    return sdBox2(r - vec2(size * 0.5, 0.0), vec2(size * 0.5, thickness * 0.5));
}
