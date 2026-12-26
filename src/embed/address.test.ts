import { describe, expect, it } from 'vitest';
import { embedCode, embedPath, readEmbedded } from './address';

describe('the address of an embedded shader', () => {
    it.each([true, false])('says the same when it is read, with controls: %s', (controls) => {
        const embedded = { id: '6998b3be30a1d8dccb87', controls };
        expect(readEmbedded(new URL(embedPath(embedded), 'https://shaderhub.dev').search)).toEqual(embedded);
    });

    it('is the one of the first version', () => {
        expect(readEmbedded('?shader=abc')).toEqual({ id: 'abc', controls: true });
        expect(readEmbedded('?shader=abc&ui=true')).toEqual({ id: 'abc', controls: true });
        expect(readEmbedded('?shader=abc&ui=false')).toEqual({ id: 'abc', controls: false });
        expect(readEmbedded('')).toEqual({ id: '', controls: true });
    });
});

describe('the code of the iframe', () => {
    const page = { origin: 'https://shaderhub.dev', title: 'Waves by Ana', allow: [] };

    it('leaves room for the bar', () => {
        expect(embedCode({ id: 'abc', controls: true }, page)).toContain('height="405"');
        expect(embedCode({ id: 'abc', controls: false }, page)).toContain('height="360"');
    });

    it('has the shape of the shader, also where there is less room', () => {
        const square = embedCode({ id: 'abc', controls: true }, { ...page, aspect: 'square' });
        expect(square).toContain('width="480" height="525"');
        expect(square).toContain('height: auto; aspect-ratio: 480 / 525');
        expect(embedCode({ id: 'abc', controls: false }, { ...page, aspect: 'tall' })).toContain('width="360" height="640"');
        expect(embedCode({ id: 'abc', controls: true }, page)).not.toContain('aspect-ratio');
    });

    it('cannot be broken by a name', () => {
        const code = embedCode({ id: 'abc', controls: false }, { ...page, title: '"><script>alert(1)</script>' });
        expect(code).toContain('title="&quot;&gt;&lt;script&gt;');
        expect(code).toContain('src="https://shaderhub.dev/embed/?shader=abc&amp;ui=false"');
        expect(code.match(/</g)).toHaveLength(2);
    });

    it('only asks for what the shader uses', () => {
        expect(embedCode({ id: 'abc', controls: true }, page)).not.toContain('allow=');
        expect(embedCode({ id: 'abc', controls: true }, { ...page, allow: ['camera', 'microphone'] })).toContain('allow="camera; microphone"');
    });
});
