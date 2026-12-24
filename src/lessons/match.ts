/** Pixels of a canvas: red, green, blue and alpha, from 0 to 255. */
type Pixels = ArrayLike<number>;

/** Darker than this in every channel is the background. */
const BACKGROUND = 2;

/** Mean difference per pixel, without counting the background. */
function difference(a: Pixels, b: Pixels): number {
    let sum = 0;
    let count = 0;
    for (let i = 0; i < a.length; i += 4) {
        if (Math.max(a[i], a[i + 1], a[i + 2], b[i], b[i + 1], b[i + 2]) <= BACKGROUND) continue;
        sum += Math.abs(a[i] - b[i]) + Math.abs(a[i + 1] - b[i + 1]) + Math.abs(a[i + 2] - b[i + 2]);
        count++;
    }
    return count ? sum / count : 0;
}

/**
 * How much of the way from the starting picture to the target is done, from 0 to 1.
 * The start already looks a lot like the target, so a plain comparison would say 90% before typing anything.
 */
export function matchScore(start: Pixels, target: Pixels, current: Pixels): number {
    const whole = difference(start, target);
    if (!whole) return 0;
    return Math.min(1, Math.max(0, 1 - difference(current, target) / whole));
}
