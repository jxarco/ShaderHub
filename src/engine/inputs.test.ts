import { expect, it } from 'vitest';
import { emptyChannels, type Channel } from '@/format/project';
import type { ResolvedPass } from './declared';
import { Inputs } from './inputs';

const pass = (channel: Channel): ResolvedPass => ({ id: 'a', type: 'image', name: 'Image', code: '', channels: [channel, ...emptyChannels().slice(1)] });

it('keeps the state of every key', async () => {
    const inputs = new Inputs((asset) => asset);
    await inputs.load([pass({ kind: 'keyboard' })]);
    /** Held down, pressed and switched, as the next frame sees them. */
    const frame = (code: number) => {
        const [found] = [...inputs.frames()];
        const keys = found?.[1].source as Uint8Array | undefined;
        const seen = keys && [0, 1, 2].map((row) => keys[(row * 256 + code) * 4] / 255);
        inputs.endFrame();
        return seen;
    };
    expect(frame(65)).toEqual([0, 0, 0]);
    // Nothing new, so nothing to upload
    expect(frame(65)).toBeUndefined();
    inputs.press(65);
    inputs.press(65);
    expect(frame(65)).toEqual([1, 1, 1]);
    expect(frame(65)).toEqual([1, 0, 1]);
    inputs.release(65);
    expect(frame(65)).toEqual([0, 0, 1]);
    // Faster than a frame, and still seen
    inputs.press(65);
    inputs.release(65);
    expect(frame(65)).toEqual([1, 1, 0]);
    expect(frame(65)).toEqual([0, 0, 0]);
    inputs.press(300);
    expect(frame(65)).toBeUndefined();
});
