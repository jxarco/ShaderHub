// Hue, saturation and value to a color. Everything goes from 0 to 1
vec3 hsvToRgb(vec3 hsv) {
    vec3 ramp = abs(fract(hsv.x + vec3(0.0, 0.666666667, 0.333333333)) * 6.0 - 3.0) - 1.0;
    return hsv.z * mix(vec3(1.0), clamp(ramp, vec3(0.0), vec3(1.0)), hsv.y);
}

// A color to hue, saturation and value. Everything goes from 0 to 1
vec3 rgbToHsv(vec3 color) {
    float high = max(color.r, max(color.g, color.b));
    float range = high - min(color.r, min(color.g, color.b));
    if (range < 0.00001) {
        return vec3(0.0, 0.0, high);
    }
    float hue = 4.0 + (color.r - color.g) / range;
    if (high == color.r) {
        hue = (color.g - color.b) / range;
    } else if (high == color.g) {
        hue = 2.0 + (color.b - color.r) / range;
    }
    return vec3(fract(hue / 6.0), range / high, high);
}

// Endless gradients: base + amplitude * cos(TAU * (frequency * t + phase)). By Inigo Quilez
vec3 palette(float t, vec3 base, vec3 amplitude, vec3 frequency, vec3 phase) {
    return base + amplitude * cos(6.28318531 * (frequency * t + phase));
}

// Light to the color that screens expect
vec3 linearToSrgb(vec3 light) {
    vec3 curve = 1.055 * pow(max(light, vec3(0.0)), vec3(0.416666667)) - 0.055;
    return mix(light * 12.92, curve, step(vec3(0.0031308), light));
}

// A color of the screen to light, to add and multiply it
vec3 srgbToLinear(vec3 color) {
    vec3 curve = pow(max((color + 0.055) / 1.055, vec3(0.0)), vec3(2.4));
    return mix(color / 12.92, curve, step(vec3(0.04045), color));
}

// Bright light to a color, like film. The curve is the one by Krzysztof Narkowicz
vec3 tonemapAces(vec3 light) {
    vec3 curve = (light * (2.51 * light + 0.03)) / (light * (2.43 * light + 0.59) + 0.14);
    return clamp(curve, vec3(0.0), vec3(1.0));
}

// Bright light to a color, without ever reaching white
vec3 tonemapReinhard(vec3 light) {
    return light / (1.0 + light);
}

// Bright light to a color, where white is the amount of light that looks white
vec3 tonemapWhite(vec3 light, float white) {
    return light * (1.0 + light / (white * white)) / (1.0 + light);
}

// Turns the hue by an angle, and keeps the brightness
vec3 hueRotate(vec3 color, float angle) {
    vec3 axis = vec3(0.577350269);
    return color * cos(angle) + cross(axis, color) * sin(angle) + axis * dot(axis, color) * (1.0 - cos(angle));
}

// How bright a color looks
float luminance(vec3 color) {
    return dot(color, vec3(0.2126, 0.7152, 0.0722));
}

// More or less color: 0 is gray, 1 is the same, and more than 1 is vivid
vec3 saturation(vec3 color, float amount) {
    return mix(vec3(luminance(color)), color, amount);
}

// Light to Oklab, where equal steps look equal. By Björn Ottosson
vec3 rgbToOklab(vec3 light) {
    float l = pow(max(dot(light, vec3(0.4122214708, 0.5363325363, 0.0514459929)), 0.0), 0.333333333);
    float m = pow(max(dot(light, vec3(0.2119034982, 0.6806995451, 0.1073969566)), 0.0), 0.333333333);
    float s = pow(max(dot(light, vec3(0.0883024619, 0.2817188376, 0.6299787005)), 0.0), 0.333333333);
    return vec3(
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s
    );
}

// Oklab back to light
vec3 oklabToRgb(vec3 lab) {
    float l = lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z;
    float m = lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z;
    float s = lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z;
    vec3 cone = vec3(l * l * l, m * m * m, s * s * s);
    return vec3(
        dot(cone, vec3(4.0767416621, -3.3077115913, 0.2309699292)),
        dot(cone, vec3(-1.2684380046, 2.6097574011, -0.3413193965)),
        dot(cone, vec3(-0.0041960863, -0.7034186147, 1.7076147010))
    );
}

// Oklab to lightness, chroma and hue, with the hue as an angle
vec3 oklabToOklch(vec3 lab) {
    return vec3(lab.x, length(lab.yz), atan(lab.z, lab.y));
}

// Lightness, chroma and hue to Oklab
vec3 oklchToOklab(vec3 lch) {
    return vec3(lch.x, lch.y * cos(lch.z), lch.y * sin(lch.z));
}

// Mixes two colors without a dirty middle
vec3 mixOklab(vec3 a, vec3 b, float t) {
    vec3 lab = mix(rgbToOklab(srgbToLinear(a)), rgbToOklab(srgbToLinear(b)), t);
    return linearToSrgb(oklabToRgb(lab));
}

// The order in which the 4 by 4 pixels of a pattern turn on. From 0 to 1
float bayer4(vec2 fragCoord) {
    vec2 p = floor(fragCoord);
    vec2 h = floor(fragCoord * 0.5);
    float fine = fract(p.x * 0.5 + p.y * p.y * 0.75);
    float coarse = fract(h.x * 0.5 + h.y * h.y * 0.75);
    return coarse * 0.25 + fine + 0.03125;
}

// Fewer colors, with a pattern of pixels in between
vec3 dither(vec3 color, vec2 fragCoord, float levels) {
    float steps = levels - 1.0;
    return clamp(floor(color * steps + bayer4(fragCoord)) / steps, vec3(0.0), vec3(1.0));
}

// Darker corners. Multiply your color by it
float vignette(vec2 fragUV, float strength) {
    vec2 p = fragUV * (1.0 - fragUV);
    return pow(clamp(p.x * p.y * 16.0, 0.0, 1.0), strength);
}
