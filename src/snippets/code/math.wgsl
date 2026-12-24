// Moves a value from one range to another
fn remap(value : f32, fromLow : f32, fromHigh : f32, toLow : f32, toHigh : f32) -> f32 {
    return toLow + (value - fromLow) * (toHigh - toLow) / (fromHigh - fromLow);
}

// Where a value is in a range: 0 at the start, 1 at the end
fn unlerp(low : f32, high : f32, value : f32) -> f32 {
    return clamp((value - low) / (high - low), 0.0, 1.0);
}

// The smaller of two values, with a round corner of size k. By Inigo Quilez
fn smoothMin(a : f32, b : f32, k : f32) -> f32 {
    let h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * k * 0.25;
}

// The bigger of two values, with a round corner of size k. By Inigo Quilez
fn smoothMax(a : f32, b : f32, k : f32) -> f32 {
    return -smoothMin(-a, -b, k);
}

// Like smoothstep, with softer ends
fn smootherstep(low : f32, high : f32, value : f32) -> f32 {
    let t = clamp((value - low) / (high - low), 0.0, 1.0);
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

// Up and down in a straight line, from 0 to 1 and back every 1
fn triangleWave(t : f32) -> f32 {
    return abs(fract(t) * 2.0 - 1.0);
}

// A bump with soft sides around a center
fn bump(center : f32, width : f32, value : f32) -> f32 {
    let t = clamp(abs(value - center) / width, 0.0, 1.0);
    return 1.0 - t * t * (3.0 - 2.0 * t);
}

// Starts slowly
fn easeInQuad(t : f32) -> f32 { return t * t; }

// Ends slowly
fn easeOutQuad(t : f32) -> f32 { return t * (2.0 - t); }

// Starts and ends slowly
fn easeInOutQuad(t : f32) -> f32 { return select(1.0 - 2.0 * (1.0 - t) * (1.0 - t), 2.0 * t * t, t < 0.5); }

// Starts more slowly
fn easeInCubic(t : f32) -> f32 { return t * t * t; }

// Ends more slowly
fn easeOutCubic(t : f32) -> f32 { return 1.0 - easeInCubic(1.0 - t); }

// Starts and ends more slowly
fn easeInOutCubic(t : f32) -> f32 { return select(1.0 - 0.5 * easeInCubic(2.0 - 2.0 * t), 0.5 * easeInCubic(2.0 * t), t < 0.5); }

// Starts very slowly
fn easeInQuart(t : f32) -> f32 { return t * t * t * t; }

// Ends very slowly
fn easeOutQuart(t : f32) -> f32 { return 1.0 - easeInQuart(1.0 - t); }

// Starts and ends very slowly
fn easeInOutQuart(t : f32) -> f32 { return select(1.0 - 0.5 * easeInQuart(2.0 - 2.0 * t), 0.5 * easeInQuart(2.0 * t), t < 0.5); }

// Almost still, and then suddenly there
fn easeInQuint(t : f32) -> f32 { return t * t * t * t * t; }

// Suddenly almost there
fn easeOutQuint(t : f32) -> f32 { return 1.0 - easeInQuint(1.0 - t); }

// Still, a jump in the middle, and still
fn easeInOutQuint(t : f32) -> f32 { return select(1.0 - 0.5 * easeInQuint(2.0 - 2.0 * t), 0.5 * easeInQuint(2.0 * t), t < 0.5); }

// Doubles its speed over and over
fn easeInExpo(t : f32) -> f32 { return select(pow(2.0, 10.0 * t - 10.0), 0.0, t <= 0.0); }

// Halves its speed over and over
fn easeOutExpo(t : f32) -> f32 { return 1.0 - easeInExpo(1.0 - t); }

// Doubles its speed, and then halves it
fn easeInOutExpo(t : f32) -> f32 { return select(1.0 - 0.5 * easeInExpo(2.0 - 2.0 * t), 0.5 * easeInExpo(2.0 * t), t < 0.5); }

// The gentlest start
fn easeInSine(t : f32) -> f32 { return 1.0 - cos(1.57079633 * t); }

// The gentlest end
fn easeOutSine(t : f32) -> f32 { return sin(1.57079633 * t); }

// Like a pendulum
fn easeInOutSine(t : f32) -> f32 { return 0.5 - 0.5 * cos(3.14159265 * t); }

// Follows a quarter of a circle
fn easeInCirc(t : f32) -> f32 { return 1.0 - sqrt(max(1.0 - t * t, 0.0)); }

// Follows a quarter of a circle, the other way
fn easeOutCirc(t : f32) -> f32 { return 1.0 - easeInCirc(1.0 - t); }

// Follows two quarters of a circle
fn easeInOutCirc(t : f32) -> f32 { return select(1.0 - 0.5 * easeInCirc(2.0 - 2.0 * t), 0.5 * easeInCirc(2.0 * t), t < 0.5); }

// Steps back before it starts
fn easeInBack(t : f32) -> f32 { return t * t * (2.70158 * t - 1.70158); }

// Goes too far, and comes back
fn easeOutBack(t : f32) -> f32 { return 1.0 - easeInBack(1.0 - t); }

// Steps back, and goes too far
fn easeInOutBack(t : f32) -> f32 { return select(1.0 - 0.5 * easeInBack(2.0 - 2.0 * t), 0.5 * easeInBack(2.0 * t), t < 0.5); }

// Arrives and shakes, like a spring
fn easeOutElastic(t : f32) -> f32 { return 1.0 - pow(2.0, -10.0 * t) * cos(20.9439510 * t) * (1.0 - t); }

// Falls, and bounces a few times
fn easeOutBounce(t : f32) -> f32 {
    if (t < 0.363636364) {
        return 7.5625 * t * t;
    }
    if (t < 0.727272727) {
        return 7.5625 * (t - 0.545454545) * (t - 0.545454545) + 0.75;
    }
    if (t < 0.909090909) {
        return 7.5625 * (t - 0.818181818) * (t - 0.818181818) + 0.9375;
    }
    return 7.5625 * (t - 0.954545455) * (t - 0.954545455) + 0.984375;
}

// How much of the pixel is inside a shape: 1 inside, 0 outside. For distances and any other value
fn antialias(d : f32) -> f32 {
    return clamp(0.5 - d / max(fwidth(d), 0.000001), 0.0, 1.0);
}

// The same for a line around the border, with its width in pixels
fn antialiasLine(d : f32, pixels : f32) -> f32 {
    return clamp(0.5 + 0.5 * pixels - abs(d) / max(fwidth(d), 0.000001), 0.0, 1.0);
}

// Complex numbers have the real part in x and the imaginary part in y
fn complexMultiply(a : vec2f, b : vec2f) -> vec2f {
    return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// Divides two complex numbers
fn complexDivide(a : vec2f, b : vec2f) -> vec2f {
    return vec2f(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y) / dot(b, b);
}

// e to the power of a complex number
fn complexExp(z : vec2f) -> vec2f {
    return exp(z.x) * vec2f(cos(z.y), sin(z.y));
}

// The natural logarithm of a complex number
fn complexLog(z : vec2f) -> vec2f {
    return vec2f(log(length(z)), atan2(z.y, z.x));
}

// A complex number to a power
fn complexPower(z : vec2f, power : f32) -> vec2f {
    let angle = atan2(z.y, z.x) * power;
    return pow(length(z), power) * vec2f(cos(angle), sin(angle));
}

// The sine of a complex number
fn complexSin(z : vec2f) -> vec2f {
    return vec2f(sin(z.x) * cosh(z.y), cos(z.x) * sinh(z.y));
}

// The cosine of a complex number
fn complexCos(z : vec2f) -> vec2f {
    return vec2f(cos(z.x) * cosh(z.y), -sin(z.x) * sinh(z.y));
}
