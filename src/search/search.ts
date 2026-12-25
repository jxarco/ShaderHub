/** Finds things by what someone types. Everything is already in the browser, so there is nothing to wait for. */

export interface Searchable {
    title: string;
    /** Names that are worth as much as a title for who knows them, separated by spaces. */
    keywords?: string;
    /** What it is about. */
    text?: string;
}

/** Without capitals or accents, and with one kind of apostrophe. */
const simplify = (text: string) =>
    text
        .normalize('NFD')
        .replace(/\p{Diacritic}/gu, '')
        .replace(/[’‘]/g, "'")
        .toLowerCase();

const HYPHENS = /(?<=[\p{L}\p{N}])-(?=[\p{L}\p{N}])/gu;
const joined = (text: string) => text.replace(HYPHENS, '');

/** Words with a hyphen are also there without it: z-fighting is found as "z fighting" and as "zfighting". */
function readable(text: string): string {
    const simple = simplify(text);
    const whole = joined(simple);
    return whole === simple ? simple : `${simple} ${whole}`;
}

const readWords = (query: string) => joined(simplify(query)).split(/\s+/).filter((word) => /[\p{L}\p{N}]/u.test(word));

/** A shorter piece of a word is in the middle of too many others. */
const SHORTEST_PIECE = 3;
const IN_LETTER = /[\p{L}\p{N}]/u;

/** 0 when a word starts with it, 1 when it is inside of one, and null when it is not there. */
function find(word: string, text: string): 0 | 1 | null {
    let inside = false;
    for (let at = text.indexOf(word); at >= 0; at = text.indexOf(word, at + 1)) {
        if (!at || !IN_LETTER.test(text[at - 1])) return 0;
        inside = true;
    }
    return inside && word.length >= SHORTEST_PIECE ? 1 : null;
}

/** Lower is better. Null when some word is not there. */
function rank(words: string[], title: string, fields: string[]): number | null {
    let total = 0;
    for (const word of words) {
        const places = fields.map((field, i) => {
            const place = find(word, field);
            return place === null ? Infinity : i * 2 + place;
        });
        total += Math.min(...places);
    }
    if (total === Infinity) return null;
    // The whole title, or its beginning, before the ones that only have the words
    const written = words.join(' ');
    return total / words.length - (title === written ? 2 : title.startsWith(written) ? 1 : 0);
}

export interface Found<T> {
    item: T;
    rank: number;
}

/** Makes a list ready to search in it. The ones that match as well as each other stay in the order of the list. */
export function searchIn<T extends Searchable>(items: T[]): (query: string) => Found<T>[] {
    const ready = items.map((item) => ({ item, title: joined(simplify(item.title)), fields: [item.title, item.keywords ?? '', item.text ?? ''].map(readable) }));
    return (query) => {
        const words = readWords(query);
        if (!words.length) return [];
        return ready
            .flatMap(({ item, title, fields }) => {
                const found = rank(words, title, fields);
                return found === null ? [] : [{ item, rank: found }];
            })
            .sort((a, b) => a.rank - b.rank);
    };
}
