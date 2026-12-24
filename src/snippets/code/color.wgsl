// Hue, saturation and value to a color. Everything goes from 0 to 1
fn hsvToRgb(hsv : vec3f) -> vec3f {
    let ramp = abs(fract(hsv.x + vec3f(0.0, 0.666666667, 0.333333333)) * 6.0 - 3.0) - 1.0;
    return hsv.z * mix(vec3f(1.0), clamp(ramp, vec3f(0.0), vec3f(1.0)), hsv.y);
}

// A color to hue, saturation and value. Everything goes from 0 to 1
fn rgbToHsv(color : vec3f) -> vec3f {
    let high = max(color.r, max(color.g, color.b));
    let range = high - min(color.r, min(color.g, color.b));
    if (range < 0.00001) {
        return vec3f(0.0, 0.0, high);
    }
    var hue = 4.0 + (color.r - color.g) / range;
    if (high == color.r) {
        hue = (color.g - color.b) / range;
    } else if (high == color.g) {
        hue = 2.0 + (color.b - color.r) / range;
    }
    return vec3f(fract(hue / 6.0), range / high, high);
}

// Endless gradients: base + amplitude * cos(TAU * (frequency * t + phase)). By Inigo Quilez
fn palette(t : f32, base : vec3f, amplitude : vec3f, frequency : vec3f, phase : vec3f) -> vec3f {
    return base + amplitude * cos(6.28318531 * (frequency * t + phase));
}

// Light to the color that screens expect
fn linearToSrgb(light : vec3f) -> vec3f {
    let curve = 1.055 * pow(max(light, vec3f(0.0)), vec3f(0.416666667)) - 0.055;
    return mix(light * 12.92, curve, step(vec3f(0.0031308), light));
}

// A color of the screen to light, to add and multiply it
fn srgbToLinear(color : vec3f) -> vec3f {
    let curve = pow(max((color + 0.055) / 1.055, vec3f(0.0)), vec3f(2.4));
    return mix(color / 12.92, curve, step(vec3f(0.04045), color));
}

// Bright light to a color, like film. The curve is the one by Krzysztof Narkowicz
fn tonemapAces(light : vec3f) -> vec3f {
    let curve = (light * (2.51 * light + 0.03)) / (light * (2.43 * light + 0.59) + 0.14);
    return clamp(curve, vec3f(0.0), vec3f(1.0));
}

// Bright light to a color, without ever reaching white
fn tonemapReinhard(light : vec3f) -> vec3f {
    return light / (1.0 + light);
}

// Bright light to a color, where white is the amount of light that looks white
fn tonemapWhite(light : vec3f, white : f32) -> vec3f {
    return light * (1.0 + light / (white * white)) / (1.0 + light);
}

// Turns the hue by an angle, and keeps the brightness
fn hueRotate(color : vec3f, angle : f32) -> vec3f {
    let axis = vec3f(0.577350269);
    return color * cos(angle) + cross(axis, color) * sin(angle) + axis * dot(axis, color) * (1.0 - cos(angle));
}

// How bright a color looks
fn luminance(color : vec3f) -> f32 {
    return dot(color, vec3f(0.2126, 0.7152, 0.0722));
}

// More or less color: 0 is gray, 1 is the same, and more than 1 is vivid
fn saturation(color : vec3f, amount : f32) -> vec3f {
    return mix(vec3f(luminance(color)), color, amount);
}

// Light to Oklab, where equal steps look equal. By Björn Ottosson
fn rgbToOklab(light : vec3f) -> vec3f {
    let l = pow(max(dot(light, vec3f(0.4122214708, 0.5363325363, 0.0514459929)), 0.0), 0.333333333);
    let m = pow(max(dot(light, vec3f(0.2119034982, 0.6806995451, 0.1073969566)), 0.0), 0.333333333);
    let s = pow(max(dot(light, vec3f(0.0883024619, 0.2817188376, 0.6299787005)), 0.0), 0.333333333);
    return vec3f(
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s
    );
}

// Oklab back to light
fn oklabToRgb(lab : vec3f) -> vec3f {
    let l = lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z;
    let m = lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z;
    let s = lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z;
    let cone = vec3f(l * l * l, m * m * m, s * s * s);
    return vec3f(
        dot(cone, vec3f(4.0767416621, -3.3077115913, 0.2309699292)),
        dot(cone, vec3f(-1.2684380046, 2.6097574011, -0.3413193965)),
        dot(cone, vec3f(-0.0041960863, -0.7034186147, 1.7076147010))
    );
}

// Oklab to lightness, chroma and hue, with the hue as an angle
fn oklabToOklch(lab : vec3f) -> vec3f {
    return vec3f(lab.x, length(lab.yz), atan2(lab.z, lab.y));
}

// Lightness, chroma and hue to Oklab
fn oklchToOklab(lch : vec3f) -> vec3f {
    return vec3f(lch.x, lch.y * cos(lch.z), lch.y * sin(lch.z));
}

// Mixes two colors without a dirty middle
fn mixOklab(a : vec3f, b : vec3f, t : f32) -> vec3f {
    let lab = mix(rgbToOklab(srgbToLinear(a)), rgbToOklab(srgbToLinear(b)), t);
    return linearToSrgb(oklabToRgb(lab));
}

// The order in which the 4 by 4 pixels of a pattern turn on. From 0 to 1
fn bayer4(fragCoord : vec2f) -> f32 {
    let p = floor(fragCoord);
    let h = floor(fragCoord * 0.5);
    let fine = fract(p.x * 0.5 + p.y * p.y * 0.75);
    let coarse = fract(h.x * 0.5 + h.y * h.y * 0.75);
    return coarse * 0.25 + fine + 0.03125;
}

// Fewer colors, with a pattern of pixels in between
fn dither(color : vec3f, fragCoord : vec2f, levels : f32) -> vec3f {
    let steps = levels - 1.0;
    return clamp(floor(color * steps + bayer4(fragCoord)) / steps, vec3f(0.0), vec3f(1.0));
}

// Darker corners. Multiply your color by it
fn vignette(fragUV : vec2f, strength : f32) -> f32 {
    let p = fragUV * (1.0 - fragUV);
    return pow(clamp(p.x * p.y * 16.0, 0.0, 1.0), strength);
}
