import { describe, expect, it } from 'vitest';
import { cleanRichText, editableText, plainText, readRichText, writeRichText } from './rich-text';

describe('readRichText', () => {
    it('reads links, marks and line breaks', () => {
        expect(readRichText('Port of <a href="https://example.com/a?b=1&amp;c=2" target="_blank" class="hub-link">this <b>one</b></a>.<br><b>Bold <i>both</i></b> none<br>')).toEqual([
            { kind: 'text', text: 'Port of ' },
            { kind: 'link', text: 'this one', href: 'https://example.com/a?b=1&c=2' },
            { kind: 'text', text: '.\n' },
            { kind: 'text', text: 'Bold ', bold: true },
            { kind: 'text', text: 'both', bold: true, italic: true },
            { kind: 'text', text: ' none' }
        ]);
    });

    it('finds mentions, but not in the middle of a word', () => {
        expect(readRichText('@ana_cg, hi<br>@stefan-tb. me@example.com')).toEqual([
            { kind: 'mention', text: '@ana_cg', handle: 'ana_cg' },
            { kind: 'text', text: ', hi\n' },
            { kind: 'mention', text: '@stefan-tb', handle: 'stefan-tb' },
            { kind: 'text', text: '. me@example.com' }
        ]);
    });

    it('leaves any other tag as text, and any other address out', () => {
        const text = '<script>alert(1)</script><img src=x onerror=alert(1)>';
        expect(readRichText(text)).toEqual([{ kind: 'text', text }]);
        expect(readRichText('<a href="javascript:alert(1)">x</a>').every(({ kind }) => kind === 'text')).toBe(true);
    });

    it('decodes each character once', () => {
        expect(plainText('Pink &amp; lilac, a &lt; b, &amp;lt;')).toBe('Pink & lilac, a < b, &lt;');
    });

    it('has nothing in an empty text', () => {
        expect(readRichText('<br>')).toEqual([]);
    });
});

describe('writeRichText', () => {
    it('saves links and marks, and reads them back', () => {
        const written = 'Based on [this paper](https://example.com/a?b=1&c=2) and https://example.com/x.\n**Bold** and *italic*, by @ana_cg';
        const source = writeRichText(written);
        expect(source).toBe('Based on <a href="https://example.com/a?b=1&amp;c=2">this paper</a> and <a href="https://example.com/x">https://example.com/x</a>.<br><b>Bold</b> and <i>italic</i>, by @ana_cg');
        expect(editableText(source)).toBe(written);
    });

    it('does not let anyone write tags', () => {
        const text = '<b>a</b> & <a href="https://example.com">b</a>';
        expect(plainText(writeRichText(text))).toBe(text);
        expect(writeRichText(text)).not.toMatch(/<b>/);
        expect(readRichText(writeRichText('[x](javascript:alert(1))'))).toEqual([{ kind: 'text', text: '[x](javascript:alert(1))' }]);
    });
});

it('cleans rich text without changing how it reads', () => {
    const source = '<b>Bold <i>both</i></b><br><u>under</u> <a href="https://example.com/?a=1&amp;b=2" onclick="x()">a &lt;link&gt;</a> @ana <img src=x onerror=x>';
    const clean = cleanRichText(source);
    expect(clean).not.toMatch(/<img|onclick/);
    expect(plainText(clean)).toBe(plainText(source));
    expect(readRichText(clean).filter(({ kind }) => kind === 'link')).toEqual(readRichText(source).filter(({ kind }) => kind === 'link'));
    expect(cleanRichText(clean)).toBe(clean);
});
