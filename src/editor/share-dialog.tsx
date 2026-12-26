import { Check, Copy, Share2 } from 'lucide-react';
import { useId, useRef, useState } from 'react';
import { toast } from 'sonner';
import { IconButton } from '@/components/icon-button';
import { Button } from '@/components/ui/button';
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { Label } from '@/components/ui/label';
import type { CommunityShader } from '@/data/community';
import { BAR_HEIGHT, embedCode, embedPath } from '@/embed/address';
import { intrusions, type Intrusion } from '@/engine/engine';
import { ASPECTS, type Project } from '@/format/project';

interface Props {
    project: Project;
    /** What the account of its author has, or null when it is not known. */
    shader: CommunityShader | null;
    /** Whether something is not in the account yet. */
    changed: boolean;
}

/** The button, and what it opens: the link of a public shader, and the code to put it in another page. */
export function ShareDialog({ project, shader, changed }: Props) {
    const [open, setOpen] = useState(false);
    return (
        <>
            <IconButton label="Share" onClick={() => setOpen(true)}>
                <Share2 />
            </IconButton>
            <Dialog open={open} onOpenChange={setOpen}>
                <DialogContent className="max-h-[calc(100dvh-2rem)] overflow-y-auto sm:max-w-xl">
                    <DialogHeader>
                        <DialogTitle>Share</DialogTitle>
                        <DialogDescription>{shader?.isPublic ? (changed ? 'People will see the last version that you saved, without your new changes.' : 'Anyone with the link can see it, without an account.') : whyNot(project, shader)}</DialogDescription>
                    </DialogHeader>
                    {shader?.isPublic && <Ways project={project} shader={shader} />}
                </DialogContent>
            </Dialog>
        </>
    );
}

function whyNot({ base }: Project, shader: CommunityShader | null): string {
    if (shader) return 'This shader is private, so only you can see it. To share it, open the menu next to Save, choose Edit details, and make it public.';
    if (base) return 'It is not known if this shader is public. Check your connection, and that you are signed in with the account that saved it.';
    return 'This shader is only in this browser. To share it, save it in your account and make it public.';
}

/** The names that a page uses to allow them to an iframe. */
const POLICIES: Partial<Record<Intrusion, string>> = { microphone: 'microphone', webcam: 'camera' };

function Ways({ project, shader: { id, name, author } }: { project: Project; shader: CommunityShader }) {
    const [controls, setControls] = useState(true);
    const embedded = { id, controls };
    const allow = intrusions(project).flatMap((what) => POLICIES[what] ?? []);
    const title = `${name} by ${author.name}`;
    const ratio = ASPECTS[project.aspect ?? 'wide'];
    return (
        <div className="grid min-w-0 gap-5 pt-1">
            <CopyField label="Link" text={`${location.origin}/shader/${encodeURIComponent(id)}`} />
            <div className="grid min-w-0 gap-3">
                <CopyField label="Put it in another page" long text={embedCode(embedded, { origin: location.origin, title, allow, aspect: project.aspect })} />
                <Label className="justify-self-start font-normal">
                    <input type="checkbox" className="size-4 accent-foreground" checked={controls} onChange={(event) => setControls(event.target.checked)} />
                    Show controls, its name and its author
                </Label>
                {/* The shape in the code, whatever the width is, and the bar below */}
                <div className="relative mx-auto box-content" style={{ aspectRatio: ratio, width: `min(100%, ${ratio * 24}rem)`, paddingBottom: controls ? BAR_HEIGHT : 0 }}>
                    <iframe key={String(controls)} src={embedPath(embedded)} title={`Preview of ${title}`} allow={allow.join('; ')} allowFullScreen className="absolute inset-0 size-full rounded-lg scheme-light ring-1 ring-border" />
                </div>
            </div>
        </div>
    );
}

function CopyField({ label, text, long = false }: { label: string; text: string; long?: boolean }) {
    const id = useId();
    const field = useRef<HTMLTextAreaElement>(null);
    const [copied, setCopied] = useState('');
    const copy = () =>
        navigator.clipboard.writeText(text).then(
            () => {
                setCopied(text);
                setTimeout(() => setCopied(''), 2000);
            },
            () => {
                field.current?.select();
                toast.error('It could not be copied', { description: 'It is selected, so you can copy it with the keyboard.' });
            }
        );
    const done = copied === text;
    return (
        <div className="grid min-w-0 gap-2">
            <Label htmlFor={id}>{label}</Label>
            <div className="flex items-start gap-2">
                <textarea
                    ref={field}
                    id={id}
                    readOnly
                    rows={long ? 5 : 1}
                    value={text}
                    onFocus={(event) => event.target.select()}
                    className={`min-w-0 flex-1 resize-none rounded-lg border border-input bg-transparent px-2.5 py-1.5 font-mono text-xs leading-5 outline-none focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/50 ${long ? 'break-all' : 'overflow-hidden whitespace-nowrap'}`}
                />
                <Button variant="outline" aria-label={done ? 'Copied' : `Copy: ${label}`} onClick={() => void copy()}>
                    {done ? <Check className="text-success" /> : <Copy />} <span className="max-sm:sr-only">{done ? 'Copied' : 'Copy'}</span>
                </Button>
            </div>
        </div>
    );
}
