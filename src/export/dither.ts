/** The order in which a square of 8 x 8 pixels fills up, from 0 to 63. */
const ORDER = Array.from({ length: 64 }, (_, i) => {
    const [x, y] = [i % 8, i >> 3];
    let value = 0;
    for (let bit = 0; bit < 3; bit++) value |= ((((x ^ y) >> bit) & 1) << (5 - 2 * bit)) | (((y >> bit) & 1) << (4 - 2 * bit));
    return value;
});

/** How far a color can move, of 255. */
const STRENGTH = 8;

/** Breaks the steps that 256 colors leave in a gradient. The pattern does not move, so a still picture stays still. */
export function dither(pixels: Uint8ClampedArray, width: number) {
    for (let i = 0; i < pixels.length; i += 4) {
        const pixel = i >> 2;
        const move = ((ORDER[((Math.floor(pixel / width) & 7) << 3) | (pixel % width & 7)] + 0.5) / 64 - 0.5) * STRENGTH;
        pixels[i] += move;
        pixels[i + 1] += move;
        pixels[i + 2] += move;
    }
}
