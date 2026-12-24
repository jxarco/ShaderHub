import { describe, expect, it } from 'vitest';
import { faceAddresses, layoutOf } from './cubemap';

describe('cubemaps', () => {
    it('knows what an image is by its proportions', () => {
        expect(layoutOf(4096, 2048)).toBe('panorama');
        expect(layoutOf(2048, 1536)).toMatchObject({ columns: 4, rows: 3 });
        expect(layoutOf(1536, 2048)).toMatchObject({ columns: 3, rows: 4 });
        expect(layoutOf(3072, 512)).toMatchObject({ columns: 6, rows: 1 });
        expect(layoutOf(512, 3072)).toMatchObject({ columns: 1, rows: 6 });
        expect(layoutOf(1920, 1080)).toBeNull();
        expect(layoutOf(512, 512)).toBeNull();
    });
    it('finds the addresses of six images', () => {
        expect(faceAddresses('https://a.com/{px,nx,py,ny,pz,nz}.jpg?b')?.at(4)).toBe('https://a.com/pz.jpg?b');
        expect(faceAddresses('https://a.com/{a,b}.jpg')).toBeNull();
        expect(faceAddresses('https://a.com/sky.jpg')).toBeNull();
    });
});
