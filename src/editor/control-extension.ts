import { StateField, type EditorState, type Extension } from '@codemirror/state';
import { Decoration, EditorView, WidgetType, type DecorationSet } from '@codemirror/view';
import { imageUrl } from '@/data/images';
import { faceAddresses } from '@/engine/cubemap';
import { editValue, readDeclarations, type ValueDeclaration } from '@/format/declarations';
import type { Channel, Language } from '@/format/project';
import { fromHex, toHex } from '@/lib/color';

/** A control next to each uniform that the code declares, which writes its value in the code. */

const COMPONENTS = ['x', 'y', 'z', 'w'];

function input(type: string, label: string): HTMLInputElement {
    const element = document.createElement('input');
    element.type = type;
    element.setAttribute('aria-label', label);
    return element;
}

class ValueWidget extends WidgetType {
    constructor(
        private readonly declaration: ValueDeclaration,
        private readonly language: Language
    ) {
        super();
    }

    private get key() {
        return JSON.stringify(this.declaration.uniform);
    }

    /** Controls can keep their element while they look the same. */
    private get shape() {
        const { name, type, labels } = this.declaration.uniform;
        return JSON.stringify([name, type, labels]);
    }

    override eq(other: ValueWidget) {
        return other.key === this.key;
    }

    toDOM(view: EditorView): HTMLElement {
        const { name, type, labels, value } = this.declaration.uniform;
        const box = document.createElement('span');
        box.className = 'cm-control';
        box.dataset.shape = this.shape;

        // The code may have changed since this was drawn, so it looks for the declaration again
        const write = (change: (value: number[]) => number[]) => {
            const current = readDeclarations(view.state.doc.toString(), this.language).find((declaration) => declaration.kind === 'value' && declaration.name === name);
            if (current?.kind === 'value') view.dispatch({ changes: editValue(current, change(current.uniform.value), this.language) });
        };

        if (type === 'color') {
            const color = input('color', name);
            color.addEventListener('input', () => write(() => fromHex(color.value)));
            box.append(color);
        } else if (type === 'bool') {
            const check = input('checkbox', name);
            check.addEventListener('input', () => write(() => [Number(check.checked)]));
            box.append(check);
        } else if (labels) {
            const select = document.createElement('select');
            select.setAttribute('aria-label', name);
            select.append(...labels.map((label, i) => new Option(label, String(i))));
            select.addEventListener('input', () => write(() => [Number(select.value)]));
            box.append(select);
        } else {
            value.forEach((_, i) => {
                const slider = input('range', value.length > 1 ? `${name}.${COMPONENTS[i]}` : name);
                slider.addEventListener('input', () => write((old) => old.map((number, j) => (j === i ? Number(slider.value) : number))));
                box.append(slider);
            });
        }
        this.show(box);
        return box;
    }

    override updateDOM(box: HTMLElement) {
        if (box.dataset.shape !== this.shape) return false;
        this.show(box);
        return true;
    }

    private show(box: HTMLElement) {
        const { type, value, min, max, step } = this.declaration.uniform;
        box.querySelectorAll<HTMLInputElement | HTMLSelectElement>('input, select').forEach((element, i) => {
            if (element instanceof HTMLInputElement && element.type === 'range') {
                Object.assign(element, { min: String(min), max: String(max), step: String(step ?? ((max - min) / 1000 || 0.001)) });
            }
            if (element instanceof HTMLInputElement && element.type === 'checkbox') element.checked = value[i] !== 0;
            // Setting what it already has would move the thumb under the pointer
            else {
                const next = type === 'color' ? toHex(value) : String(value[i]);
                if (element.value !== next) element.value = next;
            }
        });
    }
}

class ImageWidget extends WidgetType {
    constructor(private readonly asset: string) {
        super();
    }

    override eq(other: ImageWidget) {
        return other.asset === this.asset;
    }

    toDOM(): HTMLElement {
        const box = document.createElement('span');
        box.className = 'cm-control';
        const image = document.createElement('img');
        image.alt = '';
        image.referrerPolicy = 'no-referrer';
        // The mark of the line already says what is wrong
        const hide = () => void (box.style.display = 'none');
        image.addEventListener('error', hide);
        void Promise.resolve(imageUrl(this.asset)).then((url) => (image.src = url), hide);
        box.append(image);
        return box;
    }
}

/** An image to recognize it by. Of six faces, the front. */
function pictureOf(channel: NonNullable<Channel>): string | null {
    if (channel.kind === 'texture') return channel.asset;
    if (channel.kind !== 'cubemap' || /\.zip([?#]|$)/i.test(channel.asset)) return null;
    return faceAddresses(channel.asset)?.[4] ?? channel.asset;
}

function decorate(state: EditorState, language: Language): DecorationSet {
    return Decoration.set(
        readDeclarations(state.doc.toString(), language).flatMap((declaration) => {
            if (declaration.kind === 'broken') return [];
            const picture = declaration.kind === 'image' ? pictureOf(declaration.channel) : null;
            if (declaration.kind === 'image' && !picture) return [];
            const widget = declaration.kind === 'value' ? new ValueWidget(declaration, language) : new ImageWidget(picture!);
            return [Decoration.widget({ widget, side: 1 }).range(declaration.end)];
        })
    );
}

const theme = EditorView.theme({
    '.cm-control': { display: 'inline-flex', gap: '4px', margin: '0 2px 0 10px', verticalAlign: 'middle' },
    '.cm-control input[type=range]': { width: '84px', height: '14px', margin: '0', accentColor: 'var(--primary)', cursor: 'ew-resize', touchAction: 'none' },
    '.cm-control input[type=range]:not(:only-child)': { width: '48px' },
    '.cm-control input[type=checkbox]': { width: '14px', height: '14px', margin: '0', accentColor: 'var(--primary)' },
    '.cm-control input[type=color]': { width: '28px', height: '16px', padding: '0', border: '1px solid var(--border)', borderRadius: '4px', background: 'none', cursor: 'pointer', overflow: 'hidden' },
    '.cm-control input[type=color]::-webkit-color-swatch-wrapper': { padding: '0' },
    '.cm-control input[type=color]::-webkit-color-swatch': { border: 'none' },
    '.cm-control select': { height: '18px', fontFamily: 'var(--font-sans)', fontSize: '11px', color: 'var(--foreground)', backgroundColor: 'var(--secondary)', border: '1px solid var(--border)', borderRadius: '4px' },
    '.cm-control :focus-visible': { outline: '2px solid var(--ring)', outlineOffset: '1px' },
    '.cm-control img': { width: '28px', height: '18px', objectFit: 'cover', borderRadius: '4px', border: '1px solid var(--border)' }
});

export function controlExtension(language: Language): Extension {
    return [
        StateField.define<DecorationSet>({
            create: (state) => decorate(state, language),
            update: (decorations, { docChanged, state }) => (docChanged ? decorate(state, language) : decorations),
            provide: (field) => EditorView.decorations.from(field)
        }),
        theme
    ];
}
