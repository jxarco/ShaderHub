import { describe, expect, it } from 'vitest';
import { BUCKET_PERMISSIONS, collectionPermissions, interactionPermissions, profilePermissions, shaderPermissions, TABLE_PERMISSIONS } from './permissions';

const ANYONE = ['read("any")'];
const ANA = ['read("user:ana")'];

describe('permissions', () => {
    it('shows what is public to anyone, and what is private only to its owner', () => {
        for (const permissions of [shaderPermissions, profilePermissions, collectionPermissions]) {
            expect(permissions('ana', true)).toEqual(ANYONE);
            expect(permissions('ana', false)).toEqual(ANA);
        }
    });

    it('keeps what people say about a private shader between them and its author', () => {
        expect(interactionPermissions('ana', { author: 'leo', isPublic: true })).toEqual(ANYONE);
        expect(interactionPermissions('ana', { author: 'leo', isPublic: false })).toEqual(['read("user:ana")', 'read("user:leo")']);
        expect(interactionPermissions('leo', { author: 'leo', isPublic: false })).toEqual(['read("user:leo")']);
    });

    it('never gives anything to a missing owner', () => {
        for (const permissions of [shaderPermissions, profilePermissions, collectionPermissions]) expect(permissions('', false)).toEqual([]);
    });

    it('does not open the tables, because that opens every row, nor lets anyone write', () => {
        const { assets, ...tables } = TABLE_PERMISSIONS;
        for (const permissions of [...Object.values(tables), BUCKET_PERMISSIONS]) expect(permissions).toEqual([]);
        expect(assets).toEqual(ANYONE);
    });
});
