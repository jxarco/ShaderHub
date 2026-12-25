import { beforeEach, describe, expect, it } from 'vitest';
import { readAvatar } from '../../src/data/profiles';
import { act } from './actions';
import { add, asked, refused, reset, tables, writes } from './fake-appwrite';
import type { SavedProfile } from './profiles';

const as = (userId: string, action: object) => act(action, asked(userId)) as Promise<SavedProfile>;
const CHANGES = { action: 'change-profile', name: ' Ana ', bio: 'I like noise', isPublic: true };

beforeEach(() => {
    reset();
    add('users', 'row of ana', { user_id: 'ana', user_name: 'ana', avatar: 'https://example.com/cat.png', liked_shaders: ['x'] });
});

describe('a new profile', () => {
    it('is public, and nobody can change it directly', async () => {
        const { row } = await as('leo', { action: 'create-profile', handle: 'leo_1', name: ' Leo ' });
        expect(row).toMatchObject({ $id: 'leo', user_id: 'leo', user_name: 'leo_1', display_name: 'Leo', public: true, $permissions: ['read("any")'] });
    });

    it('needs a good name that nobody has', async () => {
        await expect(as('leo', { action: 'create-profile', handle: 'ana', name: '' })).rejects.toMatchObject(refused(409, /taken/));
        for (const handle of ['', 'a', 'with space', '<b>', undefined]) await expect(as('leo', { action: 'create-profile', handle })).rejects.toMatchObject(refused(400));
        await expect(as('', { action: 'create-profile', handle: 'nobody' })).rejects.toMatchObject(refused(401));
        expect(writes).toEqual([]);
    });

    it('is only one for each account', async () => {
        expect((await as('ana', { action: 'create-profile', handle: 'another', name: '' })).row.user_name).toBe('ana');
        expect(tables.users.size).toBe(1);
    });
});

describe('changing a profile', () => {
    it('changes what others see, and keeps the picture', async () => {
        const { row } = await as('ana', { ...CHANGES, user_name: 'leo', user_id: 'leo' });
        expect(row).toMatchObject({ user_id: 'ana', user_name: 'ana', display_name: 'Ana', description: 'I like noise', avatar: 'https://example.com/cat.png', liked_shaders: ['x'] });
        const hidden = await as('ana', { ...CHANGES, name: '', bio: '', isPublic: false });
        expect(hidden.row).toMatchObject({ display_name: null, description: null, public: false, $permissions: ['read("user:ana")'] });
    });

    it('takes a picture from a public shader of the same person, or from GitHub', async () => {
        add('shaders', 'mine', { author_id: 'ana', public: true });
        add('shaders', 'secret', { author_id: 'ana', public: false });
        add('shaders', 'other', { author_id: 'leo', public: true });
        for (const avatar of [{ kind: 'shader', shaderId: 'mine' }, { kind: 'github', name: 'ana-cg' }]) {
            const { row } = await as('ana', { ...CHANGES, avatar });
            expect(readAvatar(row.avatar as string)).toEqual(avatar);
        }
        for (const avatar of [{ kind: 'shader', shaderId: 'secret' }, { kind: 'shader', shaderId: 'other' }, { kind: 'github', name: '../x' }, { kind: 'github' }, { kind: 'address', name: 'https://example.com' }, 'https://example.com', 5])
            await expect(as('ana', { ...CHANGES, avatar })).rejects.toMatchObject(refused(400));
        await expect(as('ana', { ...CHANGES, avatar: { kind: 'shader', shaderId: 'nothing' } })).rejects.toMatchObject(refused(404));
        expect((await as('ana', { ...CHANGES, avatar: null })).row.avatar).toBeNull();
    });

    it('needs a profile, and not too much text', async () => {
        await expect(as('leo', CHANGES)).rejects.toMatchObject(refused(403));
        await expect(as('ana', { ...CHANGES, bio: 'x'.repeat(301) })).rejects.toMatchObject(refused(400, /300/));
    });
});

it('reads the pictures of the first version as any other address', () => {
    expect(readAvatar('https://avatars.githubusercontent.com/u/123?v=4')).toBeNull();
    expect(readAvatar('https://example.com/a.png')).toBeNull();
});
