// Distance to a circle
fn sdCircle(p : vec2f, radius : f32) -> f32 {
    return length(p) - radius;
}

// Distance to a rectangle. The size goes from its center to its sides
fn sdBox2(p : vec2f, size : vec2f) -> f32 {
    let d = abs(p) - size;
    return length(max(d, vec2f(0.0))) + min(max(d.x, d.y), 0.0);
}

// Distance to a rectangle with round corners
fn sdRoundBox2(p : vec2f, size : vec2f, corner : f32) -> f32 {
    return sdBox2(p, size - corner) - corner;
}

// Distance to a line between two points
fn sdSegment2(p : vec2f, a : vec2f, b : vec2f) -> f32 {
    let ab = b - a;
    return length(p - a - ab * clamp(dot(p - a, ab) / dot(ab, ab), 0.0, 1.0));
}

// Distance to a thick line with round ends
fn sdCapsule2(p : vec2f, a : vec2f, b : vec2f, radius : f32) -> f32 {
    return sdSegment2(p, a, b) - radius;
}

// Distance to a triangle with equal sides
fn sdTriangle(p : vec2f, radius : f32) -> f32 {
    let k = 1.73205081;
    var q = vec2f(abs(p.x) - radius, p.y + radius / k);
    if (q.x + k * q.y > 0.0) {
        q = 0.5 * vec2f(q.x - k * q.y, -k * q.x - q.y);
    }
    q.x -= clamp(q.x, -2.0 * radius, 0.0);
    return -length(q) * sign(q.y);
}

// Distance to a ring
fn sdRing(p : vec2f, radius : f32, thickness : f32) -> f32 {
    return abs(length(p) - radius) - thickness * 0.5;
}

// Distance to two circles that cross, like an eye. The gap goes from the center to each circle
fn sdVesica(p : vec2f, radius : f32, gap : f32) -> f32 {
    let q = abs(p);
    let b = sqrt(radius * radius - gap * gap);
    if ((q.y - b) * gap > q.x * b) {
        return length(q - vec2f(0.0, b));
    }
    return length(q - vec2f(-gap, 0.0)) - radius;
}

// Distance to a hexagon
fn sdHexagon(p : vec2f, radius : f32) -> f32 {
    let k = vec2f(-0.866025404, 0.5);
    var q = abs(p);
    q -= 2.0 * min(dot(k, q), 0.0) * k;
    q -= vec2f(clamp(q.x, -0.577350269 * radius, 0.577350269 * radius), radius);
    return length(q) * sign(q.y);
}

// Distance to a pentagon
fn sdPentagon(p : vec2f, radius : f32) -> f32 {
    let k = vec2f(0.809016994, 0.587785252);
    var q = vec2f(abs(p.x), -p.y);
    q -= 2.0 * min(dot(vec2f(-k.x, k.y), q), 0.0) * vec2f(-k.x, k.y);
    q -= 2.0 * min(dot(k, q), 0.0) * k;
    q -= vec2f(clamp(q.x, -0.726542528 * radius, 0.726542528 * radius), radius);
    return length(q) * sign(q.y);
}

// Distance to a star with five points. The inner part goes from 0.1, sharp, to 1.0, a pentagon
fn sdStar(p : vec2f, radius : f32, inner : f32) -> f32 {
    let k = vec2f(0.809016994, -0.587785252);
    var q = vec2f(abs(p.x), p.y);
    q -= 2.0 * max(dot(k, q), 0.0) * k;
    q -= 2.0 * max(dot(vec2f(-k.x, k.y), q), 0.0) * vec2f(-k.x, k.y);
    q = vec2f(abs(q.x), q.y - radius);
    let side = inner * vec2f(-k.y, k.x) - vec2f(0.0, 1.0);
    let h = clamp(dot(q, side) / dot(side, side), 0.0, radius);
    return length(q - side * h) * sign(q.y * side.x - q.x * side.y);
}

// Distance to part of a ring, open at the bottom. The angle goes from the top to each end
fn sdArc(p : vec2f, angle : f32, radius : f32, thickness : f32) -> f32 {
    let end = vec2f(sin(angle), cos(angle));
    let q = vec2f(abs(p.x), p.y);
    if (end.y * q.x > end.x * q.y) {
        return length(q - end * radius) - thickness * 0.5;
    }
    return abs(length(q) - radius) - thickness * 0.5;
}

// Distance to an ellipse. Exact at the border, and close enough around it
fn sdEllipse(p : vec2f, size : vec2f) -> f32 {
    let near = length(p / size);
    let slope = length(p / (size * size));
    return near * (near - 1.0) / max(slope, 0.000001);
}

// Distance to a heart, with its point at the origin and a height of about 1.1
fn sdHeart(p : vec2f) -> f32 {
    let q = vec2f(abs(p.x), p.y);
    if (q.x + q.y > 1.0) {
        return length(q - vec2f(0.25, 0.75)) - 0.353553391;
    }
    let side = max(q.x + q.y, 0.0) * 0.5;
    return min(length(q - vec2f(0.0, 1.0)), length(q - side)) * sign(q.x - q.y);
}

// Distance to a circle with a bite from another circle, whose center is at some distance to the right
fn sdMoon(p : vec2f, radius : f32, bite : f32, gap : f32) -> f32 {
    let q = vec2f(p.x, abs(p.y));
    let a = (radius * radius - bite * bite + gap * gap) / (2.0 * gap);
    let b = sqrt(max(radius * radius - a * a, 0.0));
    if (gap * (q.x * b - q.y * a) > gap * gap * max(b - q.y, 0.0)) {
        return length(q - vec2f(a, b));
    }
    return max(length(q) - radius, bite - length(q - vec2f(gap, 0.0)));
}

// Distance to a cross
fn sdCross(p : vec2f, size : f32, thickness : f32) -> f32 {
    let q = abs(p);
    let r = vec2f(max(q.x, q.y), min(q.x, q.y));
    return sdBox2(r - vec2f(size * 0.5, 0.0), vec2f(size * 0.5, thickness * 0.5));
}
