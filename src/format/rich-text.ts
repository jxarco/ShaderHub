/**
 * Descriptions and comments, as the first version saved them: a little HTML made from Markdown.
 * It is read into plain data, never into the page, so nothing in it can run.
 */

export interface Marks {
    bold?: boolean;
    italic?: boolean;
    underline?: boolean;
}

export type Span = ({ kind: 'text'; text: string } | { kind: 'link'; text: string; href: string } | { kind: 'mention'; text: string; handle: string }) & Marks;

const TAG = /<(\/?)([biu])>|<a\s[^>]*?href="(https?:\/\/[^"]+)"[^>]*>(.*?)<\/a>/gi;
const MARKS = { b: 'bold', i: 'italic', u: 'underline' } as const;
const MENTION = /(?<=^|\s)@(\w(?:[\w.-]*\w)?)/g;
const ENTITIES: Record<string, string> = { '&lt;': '<', '&gt;': '>', '&quot;': '"', '&#39;': "'", '&amp;': '&' };

const decode = (text: string) => text.replace(/&(?:lt|gt|quot|#39|amp);/g, (entity) => ENTITIES[entity]);

export function readRichText(source: string): Span[] {
    const spans: Span[] = [];
    const marks: Marks = {};

    const addText = (raw: string) => {
        const text = decode(raw);
        let from = 0;
        for (const match of text.matchAll(MENTION)) {
            if (match.index > from) spans.push({ kind: 'text', text: text.slice(from, match.index), ...marks });
            spans.push({ kind: 'mention', text: match[0], handle: match[1], ...marks });
            from = match.index + match[0].length;
        }
        if (from < text.length) spans.push({ kind: 'text', text: text.slice(from), ...marks });
    };

    // Line breaks first, so an address or a mention can start right after one
    const lines = source.replace(/<br\s*\/?>/gi, '\n').trim();
    let from = 0;
    for (const match of lines.matchAll(TAG)) {
        addText(lines.slice(from, match.index));
        from = match.index + match[0].length;
        const [, closing, mark, href, label] = match;
        if (href) spans.push({ kind: 'link', text: decode(label.replace(/<\/?[biu]>/gi, '')), href: decode(href), ...marks });
        else if (closing) delete marks[MARKS[mark.toLowerCase() as keyof typeof MARKS]];
        else marks[MARKS[mark.toLowerCase() as keyof typeof MARKS]] = true;
    }
    addText(lines.slice(from));
    return spans;
}

export const plainText = (source: string) => readRichText(source).map(({ text }) => text).join('');
