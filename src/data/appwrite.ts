/** Where the data of the community lives. These ids are public: what each one can do depends on its permissions. */

export const ENDPOINT = 'https://cloud.appwrite.io/v1';
export const PROJECT = '68b709f30027f98a667b';
export const DATABASE = '68b70c8f002d2fe08d90';
export const BUCKET = '68b70c6b0004ae91e454';

/** The picture of a shader is a file with its id in the name. */
export const PICTURE_PREFIX = '_preview_';
export const pictureName = (shaderId: string) => `${PICTURE_PREFIX}${shaderId}.png`;

/** The function that does what browsers have no permission for. Its code is in functions/community. */
export const FUNCTION = 'community';
