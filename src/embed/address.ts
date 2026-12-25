/** What the address of an embedded shader says. The first version had the same one, so what was embedded with it still works. */
export interface Embedded {
    id: string;
    /** Whether it has a bar below. */
    controls: boolean;
}

export const embedPath = ({ id, controls }: Embedded) => `/embed/?shader=${encodeURIComponent(id)}${controls ? '' : '&ui=false'}`;

export function readEmbedded(search: string): Embedded {
    const params = new URLSearchParams(search);
    return { id: params.get('shader') ?? '', controls: (params.get('ui') || 'true') === 'true' };
}

/** In pixels, with its border. */
export const BAR_HEIGHT = 45;
const WIDTH = 640;
const HEIGHT = 360;

const ESCAPED: Record<string, string> = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' };
const escapeText = (text: string) => text.replace(/[&<>"]/g, (char) => ESCAPED[char]);

interface Page {
    origin: string;
    title: string;
    /** What the page has to allow, such as `microphone`. */
    allow: string[];
}

/** The HTML to put a shader in another page. */
export function embedCode(embedded: Embedded, { origin, title, allow }: Page): string {
    const attributes = [
        `src="${escapeText(origin + embedPath(embedded))}"`,
        `title="${escapeText(title)}"`,
        `width="${WIDTH}"`,
        `height="${HEIGHT + (embedded.controls ? BAR_HEIGHT : 0)}"`,
        'style="border: 0; max-width: 100%"',
        'loading="lazy"',
        ...(allow.length ? [`allow="${allow.join('; ')}"`] : []),
        'allowfullscreen'
    ];
    return `<iframe ${attributes.join(' ')}></iframe>`;
}
