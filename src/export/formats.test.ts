import { describe, expect, it, vi } from 'vitest';
import { createProject } from '@/format/templates';
import { dither } from './dither';
import { fileName, hasMemory, hasOwnPace, sizeLike, sizeOf, stepsPerFrame } from './formats';

vi.mock('@/data/images', () => ({ imageUrl: (asset: string) => asset }));

describe('sizes', () => {
    it('measures videos by their short side', () => {
        expect(sizeOf('mp4', 1080, 16 / 9)).toEqual({ width: 1920, height: 1080 });
        expect(sizeOf('mp4', 1080, 9 / 16)).toEqual({ width: 1080, height: 1920 });
        expect(sizeOf('png', 2160, 16 / 9)).toEqual({ width: 3840, height: 2160 });
    });
    it('measures GIFs by their long side', () => {
        expect(sizeOf('gif', 480, 16 / 9)).toEqual({ width: 480, height: 270 });
        expect(sizeOf('gif', 480, 9 / 16)).toEqual({ width: 270, height: 480 });
        expect(sizeLike('gif', 320, { width: 1000, height: 500 })).toEqual({ width: 320, height: 160 });
    });
    it('has even sides that a device can encode', () => {
        expect(sizeLike('mp4', 1080, { width: 1249, height: 951 })).toEqual({ width: 1250, height: 952 });
        for (const aspect of [0.1, 0.37, 1, 2.71, 9]) {
            const { width, height } = sizeOf('webm', 2160, aspect);
            expect([width % 2, height % 2]).toEqual([0, 0]);
            expect(Math.max(width, height)).toBeLessThanOrEqual(4096);
        }
    });
});

describe('shaders', () => {
    it('knows which ones need all the frames before', () => {
        expect((['fullscreen', 'mesh', 'post', 'feedback', 'keyboard', 'compute'] as const).filter((id) => hasMemory(createProject(id, 'wgsl')))).toEqual(['feedback', 'keyboard', 'compute']);
    });
    it('knows which ones go at their own pace', () => {
        expect((['fullscreen', 'keyboard', 'cubemap', 'sound', 'webcam'] as const).filter((id) => hasOwnPace(createProject(id, 'glsl')))).toEqual(['sound', 'webcam']);
    });
    it('moves them about 60 times per second at any rate', () => {
        expect([60, 50, 30, 25, 10].map(stepsPerFrame)).toEqual([1, 1, 2, 2, 6]);
    });
    it('names the file after them', () => {
        const project = createProject('mesh', 'wgsl', 'Candy: a/b?');
        expect(fileName(project, 'gif')).toBe('Candy a b.gif');
        expect(fileName({ ...project, name: ' ' }, 'png')).toBe('shader.png');
    });
});

it('dithers around the same color, and leaves the alpha alone', () => {
    const pixels = new Uint8ClampedArray(8 * 8 * 4).fill(100);
    dither(pixels, 8);
    const reds = Array.from({ length: 64 }, (_, i) => pixels[i * 4]);
    expect(new Set(reds).size).toBeGreaterThan(4);
    expect(reds.reduce((sum, red) => sum + red, 0) / 64).toBeCloseTo(100, 0);
    expect(pixels[3]).toBe(100);
});
