import { CodeXml, Plus, SlidersHorizontal, X } from 'lucide-react';
import { useRef, useState, type ReactNode } from 'react';
import { toast } from 'sonner';
import { IconButton } from '@/components/icon-button';
import { Button } from '@/components/ui/button';
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from '@/components/ui/dropdown-menu';
import { Input } from '@/components/ui/input';
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { Slider } from '@/components/ui/slider';
import { editRange, editValue, insertDeclaration, readDeclarations, removeDeclaration, writeDeclaration, writeImage, type Declaration, type Edit, type ValueDeclaration } from '@/format/declarations';
import type { Engine } from '@/engine/engine';
import { isUniformName, MAX_UNIFORMS, MICROPHONE, UNIFORM_SIZES, WEBCAM, type Channel, type Language, type Pass, type Uniform, type UniformType } from '@/format/project';
import { fromHex, toHex } from '@/lib/color';
import { MediaControls } from './media-controls';

const TYPES: Record<UniformType, string> = { float: 'Number', int: 'Whole number', bool: 'Switch', color: 'Color', vec2: '2 numbers', vec3: '3 numbers', vec4: '4 numbers' };
const COMPONENTS = ['x', 'y', 'z', 'w'];

/** A name that nothing in the code has. */
function freeName(base: string, code: string): string {
    let name = base;
    for (let i = 2; new RegExp(`\\b${name}\\b`).test(code); i++) name = `${base}${i}`;
    return name;
}

function createUniform(type: UniformType, code: string): Uniform {
    const start = { float: 0.5, int: 1, bool: 1, vec2: 0.5, vec3: 0.5, vec4: 0.5, color: 1 }[type];
    return { name: freeName(type === 'color' ? 'iColor' : 'iValue', code), type, value: Array<number>(UNIFORM_SIZES[type]).fill(start), min: 0, max: type === 'int' ? 10 : 1 };
}

interface Props {
    pass: Pass;
    /** What it declares reaches this pass too. */
    common?: Pass;
    language: Language;
    engine: Engine | null;
    /** For the uniforms that are not in the code. Receives a function, so moving two controls at once does not lose either. */
    onChange: (change: (uniforms: Uniform[]) => Uniform[]) => void;
    /** Changes the code of a pass. */
    onEdit: (passId: string, change: (code: string) => Edit | null) => void;
    /** Goes to a part of the code of a pass. */
    onReveal: (passId: string, from: number, to: number) => void;
}

/** Values of the pass that you can change without touching the code. */
export function Uniforms({ pass, common, language, engine, onChange, onEdit, onReveal }: Props) {
    const { uniforms = [] } = pass;
    const declared = [common, pass].flatMap((owner) => (owner ? readDeclarations(owner.code, language).filter(({ kind }) => kind !== 'broken').map((declaration) => ({ owner, declaration })) : []));
    const names = uniforms.map(({ name }) => name);
    const replace = (name: string, next: Uniform) => onChange((current) => current.map((uniform) => (uniform.name === name ? next : uniform)));

    const remove = (uniform: Uniform) => {
        const index = uniforms.indexOf(uniform);
        onChange((current) => current.filter(({ name }) => name !== uniform.name));
        toast(`${uniform.name} removed`, {
            action: { label: 'Undo', onClick: () => onChange((current) => (current.some(({ name }) => name === uniform.name) ? current : current.toSpliced(index, 0, uniform))) }
        });
    };

    /** The menu takes the focus back when it closes, so going to the code has to wait for that. */
    const afterMenu = useRef<(() => void) | null>(null);
    const declare = (text: string, select?: string) => {
        const edit = insertDeclaration(pass.code, readDeclarations(pass.code, language), text);
        onEdit(pass.id, (code) => insertDeclaration(code, readDeclarations(code, language), text));
        if (!select) return;
        const at = edit.from + edit.insert.indexOf(select);
        afterMenu.current = () => onReveal(pass.id, at, at + select.length);
    };
    const allCode = `${common?.code ?? ''}\n${pass.code}\n${names.join(' ')}`;

    return (
        <section aria-label="Uniforms" className="flex flex-col gap-2 border-t p-4">
            <div className="flex items-center justify-between gap-3">
                <h2 className="text-sm font-medium">
                    Uniforms <span className="font-normal text-muted-foreground">of {pass.name}</span>
                </h2>
                {uniforms.length + declared.length < MAX_UNIFORMS && (
                    <DropdownMenu>
                        <DropdownMenuTrigger asChild>
                            <Button variant="outline" size="sm">
                                <Plus /> Add
                            </Button>
                        </DropdownMenuTrigger>
                        <DropdownMenuContent
                            align="end"
                            className="w-auto"
                            onCloseAutoFocus={(event) => {
                                if (!afterMenu.current) return;
                                event.preventDefault();
                                afterMenu.current();
                                afterMenu.current = null;
                            }}
                        >
                            {(Object.keys(TYPES) as UniformType[]).map((type) => (
                                <DropdownMenuItem key={type} onSelect={() => declare(writeDeclaration(createUniform(type, allCode), language))}>
                                    {TYPES[type]}
                                </DropdownMenuItem>
                            ))}
                            <DropdownMenuItem onSelect={() => declare(writeImage(freeName('iImage', allCode), 'https://', language), 'https://')}>Image from an address</DropdownMenuItem>
                            <DropdownMenuItem onSelect={() => declare(writeImage(freeName('iSky', allCode), 'https://', language, 'cubemap'), 'https://')}>Cubemap from an address</DropdownMenuItem>
                        </DropdownMenuContent>
                    </DropdownMenu>
                )}
            </div>
            {uniforms.length + declared.length ? (
                <ul className="flex flex-col gap-1.5">
                    {declared.map(({ owner, declaration }) => (
                        <DeclaredRow key={`${owner.id} ${declaration.name}`} declaration={declaration} owner={owner} shared={owner === common} language={language} engine={engine} onEdit={onEdit} onReveal={onReveal} />
                    ))}
                    {uniforms.map((uniform) => (
                        <li key={uniform.name} className="flex items-start gap-2">
                            <NameField uniform={uniform} taken={names} onRename={(name) => replace(uniform.name, { ...uniform, name })} />
                            <div className="flex min-w-0 flex-1 flex-col">
                                <ValueControl uniform={uniform} onChange={(value) => replace(uniform.name, { ...uniform, value })} />
                            </div>
                            <div className="flex shrink-0">
                                {uniform.type !== 'color' && <Limits uniform={uniform} onChange={(next) => replace(uniform.name, next)} />}
                                <IconButton
                                    label="Write it in the code"
                                    onClick={() => {
                                        declare(writeDeclaration(uniform, language));
                                        onChange((current) => current.filter(({ name }) => name !== uniform.name));
                                    }}
                                >
                                    <CodeXml />
                                </IconButton>
                                <IconButton label={`Remove ${uniform.name}`} onClick={() => remove(uniform)}>
                                    <X />
                                </IconButton>
                            </div>
                        </li>
                    ))}
                </ul>
            ) : (
                <p className="text-sm text-muted-foreground">Add a value to change it with a control. It is one more line of the code, so you can also write it yourself.</p>
            )}
        </section>
    );
}

interface RowProps extends Pick<Props, 'language' | 'engine' | 'onEdit' | 'onReveal'> {
    declaration: Declaration;
    owner: Pass;
    shared: boolean;
}

/** What a line of the code declares. Its name only changes there, where everything that uses it is. */
function DeclaredRow({ declaration, owner, shared, language, engine, onEdit, onReveal }: RowProps) {
    const { name, kind } = declaration;
    const change = (edit: (current: ValueDeclaration) => Edit) =>
        onEdit(owner.id, (code) => {
            const current = readDeclarations(code, language).find((other) => other.name === name);
            return current?.kind === 'value' ? edit(current) : null;
        });
    const remove = () => {
        const { code } = owner;
        const { from, to } = removeDeclaration(code, declaration);
        const line = code.slice(from, to);
        onEdit(owner.id, (code) => {
            const current = readDeclarations(code, language).find((other) => other.name === name);
            return current ? removeDeclaration(code, current) : null;
        });
        toast(`${name} removed from the code`, { action: { label: 'Undo', onClick: () => onEdit(owner.id, (code) => ({ from: Math.min(from, code.length), to: Math.min(from, code.length), insert: line })) } });
    };

    let control: ReactNode = null;
    if (declaration.kind === 'value') control = <ValueControl uniform={declaration.uniform} onChange={(value) => change((current) => editValue(current, value, language))} />;
    if (declaration.kind === 'image') control = (
        <div className="flex h-8 min-w-0 items-center gap-2 text-xs text-muted-foreground">
            <span className="truncate">{placeOf(declaration.channel)}</span>
            <MediaControls engine={engine} channel={declaration.channel} />
        </div>
    );
    const limits = declaration.kind === 'value' && declaration.uniform.type !== 'color' && declaration.uniform.type !== 'bool' && !declaration.uniform.labels;
    return (
        <li className="flex items-start gap-2">
            <button
                type="button"
                title={`Go to its line${shared ? ', in Common' : ''}`}
                onClick={() => onReveal(owner.id, declaration.from, declaration.end)}
                className="h-8 w-28 shrink-0 truncate rounded-md px-1.5 text-left font-mono text-xs outline-none hover:bg-secondary focus-visible:ring-2 focus-visible:ring-ring/50 sm:w-32"
            >
                {name}
            </button>
            <div className="flex min-w-0 flex-1 flex-col">{control}</div>
            <div className="flex shrink-0">
                {limits && kind === 'value' && <Limits uniform={declaration.uniform} onChange={(next) => change((current) => editRange(current, next, language))} />}
                <IconButton label={`Remove ${name}`} onClick={remove}>
                    <X />
                </IconButton>
            </div>
        </li>
    );
}

/** Where what a channel reads comes from. */
function placeOf(channel: NonNullable<Channel>): string {
    if (channel.kind === 'keyboard') return 'Keyboard';
    const asset = channel.kind === 'pass' ? '' : channel.asset;
    if (asset === MICROPHONE || asset === WEBCAM) return `Your ${asset}`;
    if (asset.startsWith('builtin:')) return 'Basic image';
    if (asset.startsWith('data:')) return 'Inside of the code';
    try {
        return new URL(asset).host;
    } catch {
        return asset;
    }
}

/** The name only changes when you finish writing it: half a name would break the code. */
function NameField({ uniform, taken, onRename }: { uniform: Uniform; taken: string[]; onRename: (name: string) => void }) {
    const [draft, setDraft] = useState<string | null>(null);
    const name = draft?.trim() ?? uniform.name;
    const valid = isUniformName(name) && (name === uniform.name || !taken.includes(name));
    const finish = () => {
        if (draft !== null && valid && name !== uniform.name) onRename(name);
        setDraft(null);
    };
    return (
        <input
            aria-label={`Name of ${uniform.name}`}
            aria-invalid={!valid}
            title={valid ? undefined : 'Use letters and numbers, and a name that is not taken'}
            spellCheck={false}
            autoCapitalize="off"
            value={draft ?? uniform.name}
            onChange={(event) => setDraft(event.target.value)}
            onBlur={finish}
            onKeyDown={(event) => {
                if (event.key === 'Enter') event.currentTarget.blur();
                if (event.key === 'Escape') {
                    event.preventDefault();
                    setDraft(null);
                }
            }}
            className="h-8 w-28 shrink-0 rounded-md px-1.5 font-mono text-xs outline-none hover:bg-secondary focus-visible:bg-secondary focus-visible:ring-2 focus-visible:ring-ring/50 aria-invalid:ring-2 aria-invalid:ring-destructive sm:w-32"
        />
    );
}

function ValueControl({ uniform: { name, type, value, min, max, step, labels }, onChange }: { uniform: Uniform; onChange: (value: number[]) => void }) {
    if (type === 'bool') {
        return (
            <label className="flex h-8 items-center gap-2 text-xs text-muted-foreground">
                <input type="checkbox" aria-label={name} checked={value[0] !== 0} onChange={(event) => onChange([Number(event.target.checked)])} className="size-4 accent-primary" />
                {value[0] ? 'On' : 'Off'}
            </label>
        );
    }
    if (labels) {
        return (
            <Select value={String(value[0])} onValueChange={(next) => onChange([Number(next)])}>
                <SelectTrigger size="sm" aria-label={name} className="w-full">
                    <SelectValue />
                </SelectTrigger>
                <SelectContent>
                    {labels.map((label, i) => (
                        <SelectItem key={i} value={String(i)}>
                            {label}
                        </SelectItem>
                    ))}
                </SelectContent>
            </Select>
        );
    }
    if (type === 'color') {
        return (
            <label className="flex h-8 items-center gap-2.5 font-mono text-xs text-muted-foreground">
                <input type="color" aria-label={name} value={toHex(value)} onChange={(event) => onChange(fromHex(event.target.value))} className="h-6 w-10 cursor-pointer rounded-md border bg-transparent p-0.5" />
                {toHex(value)}
            </label>
        );
    }
    return value.map((number, i) => {
        const label = value.length > 1 ? `${name}.${COMPONENTS[i]}` : name;
        const set = (next: number) => onChange(value.map((old, j) => (j === i ? next : old)));
        return (
            <div key={i} className="flex h-8 items-center gap-3">
                <Slider aria-label={label} min={min} max={Math.max(max, min)} step={step ?? ((max - min) / 1000 || 0.001)} value={[number]} onValueChange={([next]) => set(next)} />
                <NumberField label={`${label}, as a number`} value={number} onChange={set} className="w-18" />
            </div>
        );
    });
}

/** Keeps what you are writing, even when it is not a number yet. */
function NumberField({ label, value, onChange, className }: { label: string; value: number; onChange: (value: number) => void; className?: string }) {
    const [draft, setDraft] = useState<string | null>(null);
    return (
        <Input
            type="text"
            inputMode="decimal"
            aria-label={label}
            value={draft ?? String(Number(value.toFixed(4)))}
            onChange={(event) => {
                setDraft(event.target.value);
                const next = Number(event.target.value.replace(',', '.'));
                if (event.target.value.trim() && Number.isFinite(next)) onChange(next);
            }}
            onBlur={() => setDraft(null)}
            className={`h-7 shrink-0 px-2 font-mono text-xs! tabular-nums ${className ?? ''}`}
        />
    );
}

function Limits({ uniform, onChange }: { uniform: Uniform; onChange: (uniform: Uniform) => void }) {
    return (
        <Popover>
            <PopoverTrigger asChild>
                <Button variant="ghost" size="icon" aria-label={`Limits of ${uniform.name}`}>
                    <SlidersHorizontal />
                </Button>
            </PopoverTrigger>
            <PopoverContent align="end" className="w-56 gap-2 p-3">
                {(['min', 'max', 'step'] as const).map((key) => (
                    <div key={key} className="flex items-center justify-between gap-3">
                        <span className="text-muted-foreground">{{ min: 'Lowest', max: 'Highest', step: 'Step' }[key]}</span>
                        <NumberField
                            label={`${{ min: 'Lowest', max: 'Highest', step: 'Step' }[key]} value of ${uniform.name}`}
                            value={uniform[key] ?? 0}
                            onChange={(value) => onChange({ ...uniform, [key]: key === 'step' && value <= 0 ? undefined : value })}
                            className="w-24"
                        />
                    </div>
                ))}
            </PopoverContent>
        </Popover>
    );
}
