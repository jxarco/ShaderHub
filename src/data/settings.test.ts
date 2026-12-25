import { beforeAll, describe, expect, it, vi } from 'vitest';
import { closestSamples } from '@/engine/antialiasing';

describe('settings', () => {
    let settings: typeof import('./settings');
    beforeAll(async () => {
        vi.stubGlobal('window', { addEventListener: () => {} });
        settings = await import('./settings');
    });

    it('reads what it wrote', () => {
        const chosen = { antialiasing: 0, resolution: 0.5, previews: false, previewSide: 'right' } as const;
        expect(settings.parseSettings(JSON.stringify(chosen))).toEqual(chosen);
    });
    it('goes back to the default for anything missing or strange', () => {
        for (const text of [null, '', 'null', '[]', '{', '{"antialiasing":3,"resolution":"1","previews":1,"previewSide":"up"}']) expect(settings.parseSettings(text)).toEqual(settings.DEFAULTS);
        expect(settings.parseSettings('{"antialiasing":2}')).toEqual({ ...settings.DEFAULTS, antialiasing: 2 });
    });
});

it('smooths as much as it was asked for, or as close as the device can', () => {
    expect(closestSamples(4, [2, 4, 8])).toBe(4);
    expect(closestSamples(8, [2, 4])).toBe(4);
    expect(closestSamples(2, [4])).toBe(4);
    expect(closestSamples(0, [2, 4])).toBe(0);
    expect(closestSamples(4, [])).toBe(0);
});
