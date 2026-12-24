import { expect, it } from 'vitest';
import { readingChapter } from './contents';

const at = (scroll: number, remaining: number) => readingChapter([0, 600, 1200, 1500].map((top, i) => ({ id: 'abcd'[i], top: 300 + top - scroll })), 800, remaining);

it('follows the scroll', () => {
    expect(at(0, 2000)).toBe('a');
    expect(at(750, 1250)).toBe('a');
    expect(at(761, 1239)).toBe('b');
});

it('reaches the last chapter at the end of the page', () => {
    expect(at(1100, 0)).toBe('d');
});

it('has nothing to say about an empty page', () => {
    expect(readingChapter([], 800, 0)).toBeNull();
});
