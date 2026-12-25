declare module 'gifenc' {
    type Palette = number[][];
    interface Options {
        format?: 'rgb565' | 'rgb444' | 'rgba4444';
    }
    export function quantize(pixels: Uint8Array | Uint8ClampedArray, colors: number, options?: Options): Palette;
    export function applyPalette(pixels: Uint8Array | Uint8ClampedArray, palette: Palette, format?: Options['format']): Uint8Array;
    export function GIFEncoder(): {
        /** The delay is in milliseconds. */
        writeFrame(picture: Uint8Array, width: number, height: number, options: { palette: Palette; delay: number }): void;
        finish(): void;
        bytes(): Uint8Array<ArrayBuffer>;
    };
}
