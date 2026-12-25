import type { CommunityShader } from './community';

/** Someone with an account. */
export interface Profile {
    id: string;
    /** Unique, and part of the address of their page. */
    handle: string;
    name: string;
    bio: string;
    /** The address of a picture, or of the shader it is taken from. */
    avatar: string | null;
    /** Private profiles keep their name next to their public shaders, and nothing else. */
    isPublic: boolean;
}

/** What the first version wrote for everyone who signed up. */
const EMPTY_BIO = '(Edit this and tell us something about yourself!)';

const text = (value: unknown) => (typeof value === 'string' ? value.trim() : '');

/** Private profiles only show everything to their own owner. */
export function readProfile(row: Record<string, unknown>, own = false): Profile {
    const handle = text(row.user_name);
    const isPublic = row.public === true;
    const visible = isPublic || own;
    const bio = text(row.description);
    const avatar = text(row.avatar);
    return {
        id: text(row.user_id),
        handle,
        name: text(row.display_name) || handle,
        bio: visible && bio !== EMPTY_BIO ? bio : '',
        avatar: visible && avatar.startsWith('https://') ? avatar : null,
        isPublic
    };
}

/** Where the picture of someone comes from. */
export type AvatarChoice = { kind: 'shader'; shaderId: string } | { kind: 'github'; name: string };

const SHADER_AVATAR = 'https://shaderhub.dev/shader/';
const GITHUB_AVATAR = 'https://avatars.githubusercontent.com/';
const GITHUB_NAME = /^[a-z\d](?:-?[a-z\d]){0,38}$/i;

/** What is saved for each choice, or null when it is not a good one. */
export function avatarAddress(choice: AvatarChoice): string | null {
    if (choice.kind === 'shader') return /^\w+$/.test(choice.shaderId) ? SHADER_AVATAR + choice.shaderId : null;
    return choice.kind === 'github' && typeof choice.name === 'string' && GITHUB_NAME.test(choice.name) ? `${GITHUB_AVATAR}${choice.name}?s=200` : null;
}

/** The way back. Null is an address from the first version, where it could be any. */
export function readAvatar(address: string): AvatarChoice | null {
    if (address.startsWith(SHADER_AVATAR)) return { kind: 'shader', shaderId: address.slice(SHADER_AVATAR.length) };
    const name = address.startsWith(GITHUB_AVATAR) ? address.slice(GITHUB_AVATAR.length).split('?')[0] : '';
    return GITHUB_NAME.test(name) ? { kind: 'github', name } : null;
}

export const NAME_LENGTH = 64;
export const BIO_LENGTH = 300;
export const HANDLE_TAKEN = 'That username is taken. Try another one.';
export const HANDLE_LENGTH = { min: 3, max: 30 };

/** Why a name cannot be the one of a new account, or null. Mentions have to be able to find where it ends. */
export function handleProblem(handle: string): string | null {
    if (handle.length < HANDLE_LENGTH.min || handle.length > HANDLE_LENGTH.max) return `A username has from ${HANDLE_LENGTH.min} to ${HANDLE_LENGTH.max} characters.`;
    if (!/^[\w.-]+$/.test(handle)) return 'A username only has letters without accents, numbers, and . _ -';
    if (!/^\w.*\w$/.test(handle)) return 'A username starts and ends with a letter, a number or _';
    return null;
}

export const profilePath = (handle: string) => `/user/${encodeURIComponent(handle)}`;

/** Up to two letters, for someone without a picture. */
export function initials(name: string): string {
    const words = name.split(/[\s._-]+/).filter(Boolean);
    const letters = words.length > 1 ? [words[0], words[words.length - 1]].map((word) => [...word][0]) : [...(words[0] ?? '?')].slice(0, 2);
    return letters.join('').toUpperCase();
}

/** The count saved in each account also includes private shaders, so this uses the public ones. */
export function profileTotals(shaders: CommunityShader[]) {
    const sum = (key: 'likes' | 'views') => shaders.reduce((total, shader) => total + shader[key], 0);
    return { shaders: shaders.length, likes: sum('likes'), views: sum('views') };
}
