// Moves a value from one range to another
float remap(float value, float fromLow, float fromHigh, float toLow, float toHigh) {
    return toLow + (value - fromLow) * (toHigh - toLow) / (fromHigh - fromLow);
}

// Where a value is in a range: 0 at the start, 1 at the end
float unlerp(float low, float high, float value) {
    return clamp((value - low) / (high - low), 0.0, 1.0);
}

// The smaller of two values, with a round corner of size k. By Inigo Quilez
float smoothMin(float a, float b, float k) {
    float h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * k * 0.25;
}

// The bigger of two values, with a round corner of size k. By Inigo Quilez
float smoothMax(float a, float b, float k) {
    return -smoothMin(-a, -b, k);
}

// Like smoothstep, with softer ends
float smootherstep(float low, float high, float value) {
    float t = clamp((value - low) / (high - low), 0.0, 1.0);
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

// Up and down in a straight line, from 0 to 1 and back every 1
float triangleWave(float t) {
    return abs(fract(t) * 2.0 - 1.0);
}

// A bump with soft sides around a center
float bump(float center, float width, float value) {
    float t = clamp(abs(value - center) / width, 0.0, 1.0);
    return 1.0 - t * t * (3.0 - 2.0 * t);
}

// Starts slowly
float easeInQuad(float t) { return t * t; }

// Ends slowly
float easeOutQuad(float t) { return t * (2.0 - t); }

// Starts and ends slowly
float easeInOutQuad(float t) { return t < 0.5 ? 2.0 * t * t : 1.0 - 2.0 * (1.0 - t) * (1.0 - t); }

// Starts more slowly
float easeInCubic(float t) { return t * t * t; }

// Ends more slowly
float easeOutCubic(float t) { return 1.0 - easeInCubic(1.0 - t); }

// Starts and ends more slowly
float easeInOutCubic(float t) { return t < 0.5 ? 0.5 * easeInCubic(2.0 * t) : 1.0 - 0.5 * easeInCubic(2.0 - 2.0 * t); }

// Starts very slowly
float easeInQuart(float t) { return t * t * t * t; }

// Ends very slowly
float easeOutQuart(float t) { return 1.0 - easeInQuart(1.0 - t); }

// Starts and ends very slowly
float easeInOutQuart(float t) { return t < 0.5 ? 0.5 * easeInQuart(2.0 * t) : 1.0 - 0.5 * easeInQuart(2.0 - 2.0 * t); }

// Almost still, and then suddenly there
float easeInQuint(float t) { return t * t * t * t * t; }

// Suddenly almost there
float easeOutQuint(float t) { return 1.0 - easeInQuint(1.0 - t); }

// Still, a jump in the middle, and still
float easeInOutQuint(float t) { return t < 0.5 ? 0.5 * easeInQuint(2.0 * t) : 1.0 - 0.5 * easeInQuint(2.0 - 2.0 * t); }

// Doubles its speed over and over
float easeInExpo(float t) { return t <= 0.0 ? 0.0 : pow(2.0, 10.0 * t - 10.0); }

// Halves its speed over and over
float easeOutExpo(float t) { return 1.0 - easeInExpo(1.0 - t); }

// Doubles its speed, and then halves it
float easeInOutExpo(float t) { return t < 0.5 ? 0.5 * easeInExpo(2.0 * t) : 1.0 - 0.5 * easeInExpo(2.0 - 2.0 * t); }

// The gentlest start
float easeInSine(float t) { return 1.0 - cos(1.57079633 * t); }

// The gentlest end
float easeOutSine(float t) { return sin(1.57079633 * t); }

// Like a pendulum
float easeInOutSine(float t) { return 0.5 - 0.5 * cos(3.14159265 * t); }

// Follows a quarter of a circle
float easeInCirc(float t) { return 1.0 - sqrt(max(1.0 - t * t, 0.0)); }

// Follows a quarter of a circle, the other way
float easeOutCirc(float t) { return 1.0 - easeInCirc(1.0 - t); }

// Follows two quarters of a circle
float easeInOutCirc(float t) { return t < 0.5 ? 0.5 * easeInCirc(2.0 * t) : 1.0 - 0.5 * easeInCirc(2.0 - 2.0 * t); }

// Steps back before it starts
float easeInBack(float t) { return t * t * (2.70158 * t - 1.70158); }

// Goes too far, and comes back
float easeOutBack(float t) { return 1.0 - easeInBack(1.0 - t); }

// Steps back, and goes too far
float easeInOutBack(float t) { return t < 0.5 ? 0.5 * easeInBack(2.0 * t) : 1.0 - 0.5 * easeInBack(2.0 - 2.0 * t); }

// Arrives and shakes, like a spring
float easeOutElastic(float t) { return 1.0 - pow(2.0, -10.0 * t) * cos(20.9439510 * t) * (1.0 - t); }

// Falls, and bounces a few times
float easeOutBounce(float t) {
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
float antialias(float d) {
    return clamp(0.5 - d / max(fwidth(d), 0.000001), 0.0, 1.0);
}

// The same for a line around the border, with its width in pixels
float antialiasLine(float d, float pixels) {
    return clamp(0.5 + 0.5 * pixels - abs(d) / max(fwidth(d), 0.000001), 0.0, 1.0);
}

// Complex numbers have the real part in x and the imaginary part in y
vec2 complexMultiply(vec2 a, vec2 b) {
    return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// Divides two complex numbers
vec2 complexDivide(vec2 a, vec2 b) {
    return vec2(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y) / dot(b, b);
}

// e to the power of a complex number
vec2 complexExp(vec2 z) {
    return exp(z.x) * vec2(cos(z.y), sin(z.y));
}

// The natural logarithm of a complex number
vec2 complexLog(vec2 z) {
    return vec2(log(length(z)), atan(z.y, z.x));
}

// A complex number to a power
vec2 complexPower(vec2 z, float power) {
    float angle = atan(z.y, z.x) * power;
    return pow(length(z), power) * vec2(cos(angle), sin(angle));
}

// The sine of a complex number
vec2 complexSin(vec2 z) {
    return vec2(sin(z.x) * cosh(z.y), cos(z.x) * sinh(z.y));
}

// The cosine of a complex number
vec2 complexCos(vec2 z) {
    return vec2(cos(z.x) * cosh(z.y), -sin(z.x) * sinh(z.y));
}
