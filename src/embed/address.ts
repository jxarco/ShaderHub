import type { Aspect } from '@/format/project';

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
const SIZES: Record<Aspect, [width: number, height: number]> = { wide: [640, 360], square: [480, 480], tall: [360, 640] };

const ESCAPED: Record<string, string> = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' };
const escapeText = (text: string) => text.replace(/[&<>"]/g, (char) => ESCAPED[char]);

interface Page {
    origin: string;
    title: string;
    /** What the page has to allow, such as `microphone`. */
    allow: string[];
    /** The shape of the shader, when it has one. */
    aspect?: Aspect;
}

/** The HTML to put a shader in another page. */
export function embedCode(embedded: Embedded, { origin, title, allow, aspect }: Page): string {
    const [width, canvasHeight] = SIZES[aspect ?? 'wide'];
    const height = canvasHeight + (embedded.controls ? BAR_HEIGHT : 0);
    const attributes = [
        `src="${escapeText(origin + embedPath(embedded))}"`,
        `title="${escapeText(title)}"`,
        `width="${width}"`,
        `height="${height}"`,
        // With the color scheme of the embed page, what it leaves empty is transparent in dark pages too. Where there is less room, it keeps its shape
        `style="border: 0; color-scheme: light; max-width: 100%${aspect ? `; height: auto; aspect-ratio: ${width} / ${height}` : ''}"`,
        'loading="lazy"',
        ...(allow.length ? [`allow="${allow.join('; ')}"`] : []),
        'allowfullscreen'
    ];
    return `<iframe ${attributes.join(' ')}></iframe>`;
}
