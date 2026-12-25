import { describe, expect, it } from 'vitest';
import { handleProblem, initials, profilePath, readProfile } from './profiles';

const row = { user_id: '1', user_name: 'ana_cg', display_name: 'Ana', description: 'I like noise', avatar: 'https://example.com/ana.png', public: true };

describe('readProfile', () => {
    it('reads a public profile', () => {
        expect(readProfile(row)).toEqual({ id: '1', handle: 'ana_cg', name: 'Ana', bio: 'I like noise', avatar: 'https://example.com/ana.png', isPublic: true });
    });

    it('uses the handle without a name, and leaves out the text everyone starts with', () => {
        const profile = readProfile({ ...row, display_name: null, description: '(Edit this and tell us something about yourself!)', avatar: null });
        expect(profile).toMatchObject({ name: 'ana_cg', bio: '', avatar: null });
    });

    it('keeps private what is private', () => {
        expect(readProfile({ ...row, public: false })).toMatchObject({ bio: '', avatar: null, isPublic: false });
        expect(readProfile({ ...row, public: null }).isPublic).toBe(false);
    });

    it('shows a private profile to its owner', () => {
        expect(readProfile({ ...row, public: false }, true)).toMatchObject({ bio: 'I like noise', avatar: 'https://example.com/ana.png', isPublic: false });
    });

    it('only accepts pictures from a safe address', () => {
        expect(readProfile({ ...row, avatar: 'javascript:alert(1)' }).avatar).toBeNull();
    });
});

it('makes initials', () => {
    expect(['Aida Martínez', 'jxarco', 'stefan-tb', 'x', ''].map(initials)).toEqual(['AM', 'JX', 'ST', 'X', '?']);
});

it('escapes the handle in the address', () => {
    expect(profilePath('a/b c')).toBe('/user/a%2Fb%20c');
});

it('only takes usernames that a mention can find', () => {
    expect(['ana', 'stefan-tb', 'ana_cg', 'a.b', '_ana_'].map(handleProblem)).toEqual([null, null, null, null, null]);
    for (const handle of ['an', 'a'.repeat(31)]) expect(handleProblem(handle)).toMatch(/from 3 to 30/);
    for (const handle of ['ana cg', 'aná', 'ana/cg', '@ana']) expect(handleProblem(handle)).toMatch(/only has/);
    for (const handle of ['ana.', '-ana']) expect(handleProblem(handle)).toMatch(/starts and ends/);
});
