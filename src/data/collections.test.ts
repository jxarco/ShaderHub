import { expect, it } from 'vitest';
import { countShaders, readCollection, shadersIn } from './collections';
import type { CommunityShader } from './community';

const ROW = { $id: 'c', name: 'Noise', author_id: 'ana', shaders: ['b', 'gone', 'a'], $permissions: ['read("any")'] };

it('knows who can see a collection from its permissions', () => {
    expect(readCollection(ROW)).toEqual({ id: 'c', name: 'Noise', authorId: 'ana', shaderIds: ['b', 'gone', 'a'], isPublic: true });
    // Like the ones of the first version
    expect(readCollection({ ...ROW, shaders: null, $permissions: ['read("user:ana")', 'update("user:ana")'] })).toMatchObject({ shaderIds: [], isPublic: false });
});

it('keeps the order of its shaders, without the ones that cannot be seen', () => {
    const shaders = new Map(['a', 'b', 'c'].map((id) => [id, { id } as CommunityShader]));
    expect(shadersIn(readCollection(ROW), shaders).map(({ id }) => id)).toEqual(['b', 'a']);
    expect([0, 1, 2].map(countShaders)).toEqual(['0 shaders', '1 shader', '2 shaders']);
});
