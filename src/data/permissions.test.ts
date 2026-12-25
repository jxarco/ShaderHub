import { describe, expect, it } from 'vitest';
import { BUCKET_PERMISSIONS, collectionPermissions, interactionPermissions, profilePermissions, shaderPermissions, TABLE_PERMISSIONS } from './permissions';

const canRead = (permissions: string[]) => permissions.filter((permission) => permission.startsWith('read'));
const canChange = (permissions: string[]) => permissions.filter((permission) => !permission.startsWith('read'));

describe('permissions', () => {
    it('shows public shaders to anyone, and private ones only to their author', () => {
        expect(canRead(shaderPermissions('ana', true))).toEqual(['read("any")']);
        expect(canRead(shaderPermissions('ana', false))).toEqual(['read("user:ana")']);
    });

    it('lets only the author change something', () => {
        const own = ['update("user:ana")', 'delete("user:ana")'];
        expect(canChange(shaderPermissions('ana', true))).toEqual(own);
        expect(canChange(shaderPermissions('ana', false))).toEqual(own);
        expect(collectionPermissions('ana')).toEqual(['read("user:ana")', ...own]);
        expect(canChange(profilePermissions('ana', true))).toEqual(['update("user:ana")']);
    });

    it('leaves likes and comments to the function of the community', () => {
        for (const isPublic of [true, false]) expect(canChange(interactionPermissions('ana', { author: 'leo', isPublic }))).toEqual([]);
        expect(TABLE_PERMISSIONS.interactions).toEqual([]);
    });

    it('keeps what people say about a private shader between them and its author', () => {
        expect(canRead(interactionPermissions('ana', { author: 'leo', isPublic: false }))).toEqual(['read("user:ana")', 'read("user:leo")']);
        expect(canRead(interactionPermissions('leo', { author: 'leo', isPublic: false }))).toEqual(['read("user:leo")']);
    });

    it('never gives anything to a missing owner', () => {
        expect(shaderPermissions('', false)).toEqual([]);
        expect(shaderPermissions('', true)).toEqual(['read("any")']);
        expect(profilePermissions('', false)).toEqual([]);
    });

    it('does not open the tables, because that opens every row', () => {
        const { assets, interactions: _, ...tables } = TABLE_PERMISSIONS;
        for (const permissions of [...Object.values(tables), BUCKET_PERMISSIONS]) expect(permissions).toEqual(['create("users")']);
        expect(assets).toEqual(['read("any")']);
    });
});
