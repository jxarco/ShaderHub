import { carMesh } from '../car/car';
import { render, type Vec3 } from '../car/raster';
import { VIEW } from '../car/screen';

/** An image to read from, as a GPU has it: its colors from 0 to 1, and its first row at the bottom. */
export interface Picture {
    width: number;
    height: number;
    at: (column: number, row: number) => Vec3;
}

/** The car, on a background where you can tell up from down and left from right. */
export function carPicture(width: number, height: number): Picture {
    const { color, triangle } = render(width, height, carMesh(), { ...VIEW, focal: 2.6 * Math.min(1, (width / height) * 0.72) });
    return {
        width,
        height,
        at: (column, row) => {
            const i = (height - 1 - row) * width + column;
            if (triangle[i] >= 0) return [color[i * 4] / 255, color[i * 4 + 1] / 255, color[i * 4 + 2] / 255];
            const [u, v] = [(column + 0.5) / width, (row + 0.5) / height];
            const square = (Math.floor(u * 8) + Math.floor(v * 6)) % 2 ? 0.05 : 0;
            return v < 0.3 ? [0.33 + square, 0.38 + square, 0.36 + square] : [0.42 + 0.3 * u + square, 0.68 + square, 0.86 - 0.15 * u + square];
        }
    };
}

export type Wrap = 'repeat' | 'clamp' | 'mirror';

const WRAPS: Record<Wrap, (index: number, size: number) => number> = {
    repeat: (index, size) => ((index % size) + size) % size,
    clamp: (index, size) => Math.min(size - 1, Math.max(0, index)),
    mirror: (index, size) => {
        const turn = ((index % (2 * size)) + 2 * size) % (2 * size);
        return turn < size ? turn : 2 * size - 1 - turn;
    }
};

export function nearest({ width, height, at }: Picture, u: number, v: number, wrap: Wrap = 'clamp'): Vec3 {
    return at(WRAPS[wrap](Math.floor(u * width), width), WRAPS[wrap](Math.floor(v * height), height));
}

/** The four texels around a point, and how much each one counts. */
export function around({ width, height }: Picture, u: number, v: number) {
    // The color of a texel is the one of its center
    const [x, y] = [u * width - 0.5, v * height - 0.5];
    const [left, bottom] = [Math.floor(x), Math.floor(y)];
    const [fx, fy] = [x - left, y - bottom];
    return [
        { column: left, row: bottom, weight: (1 - fx) * (1 - fy) },
        { column: left + 1, row: bottom, weight: fx * (1 - fy) },
        { column: left, row: bottom + 1, weight: (1 - fx) * fy },
        { column: left + 1, row: bottom + 1, weight: fx * fy }
    ];
}

export function bilinear(picture: Picture, u: number, v: number, wrap: Wrap = 'clamp'): Vec3 {
    const color: Vec3 = [0, 0, 0];
    for (const { column, row, weight } of around(picture, u, v)) {
        const texel = picture.at(WRAPS[wrap](column, picture.width), WRAPS[wrap](row, picture.height));
        for (let i = 0; i < 3; i++) color[i] += texel[i] * weight;
    }
    return color;
}

/** Each level is half as big as the one before, and each of its texels is the average of four. */
export function mipmaps(picture: Picture): Picture[] {
    const levels = [picture];
    while (levels[levels.length - 1].width > 1) {
        const above = levels[levels.length - 1];
        const size = above.width / 2;
        const colors = Array.from({ length: size * size }, (_, i): Vec3 => {
            const [column, row] = [(i % size) * 2, Math.floor(i / size) * 2];
            const four = [above.at(column, row), above.at(column + 1, row), above.at(column, row + 1), above.at(column + 1, row + 1)];
            return [0, 1, 2].map((channel) => four.reduce((sum, color) => sum + color[channel], 0) / 4) as Vec3;
        });
        levels.push({ width: size, height: size, at: (column, row) => colors[row * size + column] });
    }
    return levels;
}

/** Runs a function for every pixel of a canvas, as a fragment shader does. It gets the place from 0 to 1, from the bottom left. */
export function shadePixels(context: CanvasRenderingContext2D, color: (u: number, v: number) => Vec3) {
    const { width, height } = context.canvas;
    const image = context.createImageData(width, height);
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const [r, g, b] = color((x + 0.5) / width, 1 - (y + 0.5) / height);
            const i = (y * width + x) * 4;
            image.data[i] = r * 255;
            image.data[i + 1] = g * 255;
            image.data[i + 2] = b * 255;
            image.data[i + 3] = 255;
        }
    }
    context.putImageData(image, 0, 0);
}
