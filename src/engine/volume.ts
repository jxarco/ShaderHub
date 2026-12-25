import type { Pass } from '@/format/project';
import { maskComments } from './inspect';

/** What changes from one frame to the next. The memory of the compute passes does too. */
const CHANGES = /\bi(Time|TimeDelta|Frame|RefreshRate|Resolution|Date|Mouse|Scene)\b|^\s*#\s*storage\b/m;

/** Whether the code of a volume gives the same every frame. Then filling it once is enough, unless it reads some channel. */
export const isStill = (pass: Pass, common?: Pass) => pass.type === 'volume' && ![common, pass].some((each) => each && CHANGES.test(maskComments(each.code)));

/** Channels can be connected without touching the code, so this is another question. */
export const readsChannels = ({ channels }: Pass) => channels.some(Boolean);

/**
 * Where a slice of a volume goes in the canvas: a square in the middle, as big as it can be.
 * The first two numbers scale the canvas around its middle, and the third one is how deep the slice is, from 0 to 1.
 */
export const placeSlice = (width: number, height: number, depth: number): [number, number, number] => {
    const side = Math.min(width, height) || 1;
    return [width / side, height / side, depth];
};

/** What is around the slice, so you can tell where a black one ends. */
export const AROUND_SLICE = '0.07';
