import { describe, expect, it } from 'vitest';
import { plainText, readRichText } from './rich-text';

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
