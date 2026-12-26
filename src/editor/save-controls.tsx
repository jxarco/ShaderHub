import { Ellipsis, ImageOff, PencilLine, RotateCcw, Save, Trash2 } from 'lucide-react';
import { useEffect, useEffectEvent, useRef, useState } from 'react';
import { toast } from 'sonner';
import { DeleteShaderDialog } from '@/components/delete-shader-dialog';
import { DetailsDialog } from '@/components/details-dialog';
import { SignInDialog } from '@/components/sign-in-dialog';
import { Button } from '@/components/ui/button';
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuSeparator, DropdownMenuTrigger } from '@/components/ui/dropdown-menu';
import { accountProblem, type User } from '@/data/account';
import type { CommunityShader } from '@/data/community';
import { localImages } from '@/data/local-projects';
import { NEW_DETAILS, type Details } from '@/data/details';
import { ChangedElsewhere, copyProblem, createShader, detailsOf, updateDetails, updateShader } from '@/data/own-shaders';
import type { Project } from '@/format/project';
import { useSession } from '@/hooks/use-session';

const SHORTCUT = /Mac|iPhone|iPad/.test(navigator.userAgent) ? '⌘S' : 'Ctrl+S';

interface Props {
    project: Project;
    /** Whether something is not in the account yet. */
    changed: boolean;
    /** What the account has, or null before it is there. */
    shader: CommunityShader | null;
    /** The picture of what is on the canvas, or null when there is nothing good to show. */
    takePicture: () => Promise<Blob | null>;
    /** `sent` is what is now in the account. */
    /** Whether its details are being edited, which can start from somewhere else. */
    editing: boolean;
    onEditing: (editing: boolean) => void;
    onSaved: (sent: Project, shader: CommunityShader) => void;
    onDetails: (shader: CommunityShader) => void;
    onDiscard: () => void;
    onDeleted: () => void;
}

/** Saving a shader in the account of its author, and what can be done with it once it is there. */
export function SaveControls({ project, changed, shader, takePicture, editing, onEditing, onSaved, onDetails, onDiscard, onDeleted }: Props) {
    const { user } = useSession();
    const [busy, setBusy] = useState(false);
    /** Saving continues after signing in. */
    const [signingIn, setSigningIn] = useState(false);
    const [first, setFirst] = useState<Details | null>(null);
    const [conflict, setConflict] = useState(false);
    const [deleting, setDeleting] = useState<CommunityShader | null>(null);
    const images = localImages(project).length;

    const askFirst = () => setFirst({ ...(shader ? { ...detailsOf(shader), isPublic: false } : NEW_DETAILS), name: project.name });

    const save = async (user: User, overwrite = false) => {
        if (busy) return;
        setBusy(true);
        try {
            const saved = project.base ? await updateShader(user, project, await takePicture(), overwrite) : null;
            if (saved) {
                onSaved(project, saved);
                toast(`${saved.name} saved`, images ? { description: imagesNotice(images) } : undefined);
            } else {
                // New, deleted from somewhere else, or from another account
                const problem = await copyProblem(user, project);
                if (problem) toast.error('This copy cannot be saved in your account', { description: problem });
                else askFirst();
            }
        } catch (error) {
            if (error instanceof ChangedElsewhere) setConflict(true);
            else toast.error('It could not be saved', { description: `${accountProblem(error, 'save')} Your changes are still in this browser.` });
        }
        setBusy(false);
    };

    const start = () => {
        if (!changed) return;
        if (user) void save(user);
        else setSigningIn(true);
    };

    const onShortcut = useEffectEvent((event: KeyboardEvent) => {
        if (event.key.toLowerCase() !== 's' || !(event.metaKey || event.ctrlKey) || event.shiftKey || event.altKey) return;
        // Even with nothing to save: nobody wants the page as a file
        event.preventDefault();
        if (!event.repeat && !first && !conflict && !editing && !deleting && !signingIn) start();
    });
    useEffect(() => {
        const listen = (event: KeyboardEvent) => onShortcut(event);
        window.addEventListener('keydown', listen);
        return () => window.removeEventListener('keydown', listen);
    }, []);

    const continueSaving = useEffectEvent((user: User) => {
        if (!signingIn) return;
        setSigningIn(false);
        void save(user);
    });
    const known = useRef(user);
    useEffect(() => {
        if (user && !known.current) continueSaving(user);
        known.current = user;
    }, [user]);

    return (
        <>
            <Button size="sm" variant={changed ? 'default' : 'outline'} aria-disabled={busy || !changed} title={changed ? `Save it in your account (${SHORTCUT})` : 'Everything is saved in your account'} onClick={start}>
                <Save className="sm:hidden" />
                <span className="max-sm:sr-only">{busy ? 'Saving' : changed ? 'Save' : 'Saved'}</span>
            </Button>
            {project.base && (
                <DropdownMenu>
                    <DropdownMenuTrigger asChild>
                        <Button variant="ghost" size="icon-sm" aria-label="More about this shader">
                            <Ellipsis />
                        </Button>
                    </DropdownMenuTrigger>
                    <DropdownMenuContent align="end" className="w-52">
                        <DropdownMenuItem disabled={!shader} onSelect={() => onEditing(true)}>
                            <PencilLine /> Edit details
                        </DropdownMenuItem>
                        <DropdownMenuItem disabled={!changed} onSelect={onDiscard}>
                            <RotateCcw /> Discard changes
                        </DropdownMenuItem>
                        <DropdownMenuSeparator />
                        <DropdownMenuItem variant="destructive" disabled={!shader} onSelect={() => setDeleting(shader)}>
                            <Trash2 /> Delete
                        </DropdownMenuItem>
                    </DropdownMenuContent>
                </DropdownMenu>
            )}

            <SignInDialog open={signingIn} onOpenChange={setSigningIn} />
            <DetailsDialog
                title="Save in your account"
                text="You can change all of this later."
                submit="Save"
                working="Saving it"
                details={first}
                onClose={() => setFirst(null)}
                onSubmit={async (details) => {
                    const saved = await createShader(user!, project, details, await takePicture());
                    onSaved(project, saved);
                    toast(`${saved.name} saved`, { description: saved.isPublic ? 'Anyone can see it now.' : 'Only you can see it.' });
                }}
            >
                {images > 0 && (
                    <p className="flex gap-2.5 rounded-lg border px-3 py-2.5 text-muted-foreground">
                        <ImageOff className="mt-0.5 size-4 shrink-0" /> {imagesNotice(images)}
                    </p>
                )}
            </DetailsDialog>
            <DetailsDialog
                title="Edit details"
                text="They change right away, without saving the code."
                submit="Save details"
                working="Saving them"
                details={editing && shader ? detailsOf(shader) : null}
                onClose={() => onEditing(false)}
                onSubmit={async (details) => onDetails(await updateDetails(user!, shader!, details))}
            />
            <DeleteShaderDialog shader={deleting} onDeleted={onDeleted} onClose={() => setDeleting(null)} />
            <Dialog open={conflict} onOpenChange={setConflict}>
                <DialogContent>
                    <DialogHeader>
                        <DialogTitle>It changed somewhere else</DialogTitle>
                        <DialogDescription>Another version was saved after you opened this one, maybe from another device. Saving yours over it deletes that one.</DialogDescription>
                    </DialogHeader>
                    <DialogFooter>
                        <Button
                            variant="outline"
                            size="lg"
                            onClick={() => {
                                setConflict(false);
                                askFirst();
                            }}
                        >
                            Save as a new shader
                        </Button>
                        <Button
                            variant="destructive"
                            size="lg"
                            onClick={() => {
                                setConflict(false);
                                void save(user!, true);
                            }}
                        >
                            Save over it
                        </Button>
                    </DialogFooter>
                </DialogContent>
            </Dialog>
        </>
    );
}

const imagesNotice = (count: number) =>
    `${count === 1 ? 'An image of this shader is' : `${count} images of this shader are`} only in this browser, and ${count === 1 ? 'is' : 'are'} not saved in your account. Without ${count === 1 ? 'it' : 'them'}, other people and other devices see an empty texture.`;
